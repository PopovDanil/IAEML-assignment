"""Record an episode of the robotaxi environment to an .mp4 video.

Runs headlessly (SDL dummy video driver), so it works over SSH as well.

Usage:
    # trained PPO agent (Assignment 2 result)
    python src/record.py --policy ppo --ckpt checkpoints/robotaxi_ppo \
        --out results/assignment_2_ppo.mp4

    # scripted path-following controller, no learning involved (Assignment 1 result)
    python src/record.py --policy path --out results/assignment_1_environment.mp4
"""

import argparse
import json
import os
import random as pyrandom
from pathlib import Path

# Must be set before pygame opens a display; `src/eval.py --render` keeps a
# real window, this script never shows one.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")

import equinox as eqx
import imageio
import heapq

import jax
import jax.numpy as jnp
import numpy as np
import pygame
from jax import random

from algorithms.networks import ActorCritic, greedy_action
from env.base import BaseEnv
from env.robotaxi import RobotaxiEnv
from train import randomize_init_state
from utils.renderer import PygameFrontend

# ---------------------------------------------------------------------------
# Scripted driver (`--policy path`): classical planner + pure-pursuit tracker.
#
# The environment's own planner treats the agent as a point, so its reference
# path runs exactly one unit away from obstacle centres - zero margin for a
# car that has tracking error. This driver therefore plans its own reference
# on an inflated occupancy grid (Dijkstra, 8-connected) and tracks it with
# pure pursuit. Nothing here is learned: it exists to show the stage-1
# environment (dynamics, rays, moving obstacles) being driven around.
# ---------------------------------------------------------------------------
PREFERRED_CLEARANCE = 2.0  # cells at least this far from an obstacle are preferred
SQUEEZE_PENALTY = 6.0  # extra cost of a step taken closer than PREFERRED_CLEARANCE
LOOKAHEAD = 3.0  # pure-pursuit target distance, map units
TRACK_CLEARANCE = 1.05  # a target is only used if the straight line to it is this clear
CRUISE_SPEED = 4.0  # desired speed, map units / s
STEER_GAIN = 1.4  # steering command per radian of heading error
SPEED_GAIN = 0.5  # throttle command per unit of speed error
SLOW_CLEAR = 1.5  # start easing off below this forward ray distance
REPLAN_EVERY = 8  # moving obstacles make the route stale, so re-plan often


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=("ppo", "path"), default="ppo")
    p.add_argument("--ckpt", type=str, default="checkpoints/robotaxi_ppo")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--video-fps", type=int, default=30,
                   help="playback fps; env runs at 60 steps/s so 30 = half speed")
    p.add_argument("--random-init", action="store_true",
                   help="use the randomised initial state from training")
    return p.parse_args()


def wrap_angle(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


def segment_clearance(p0, p1, obstacles) -> float:
    """Closest distance from the segment p0->p1 to any obstacle centre."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    denom = float(d @ d)
    if denom < 1e-9:
        return float(np.linalg.norm(obstacles - p0, axis=1).min())
    t = np.clip((obstacles - p0) @ d / denom, 0.0, 1.0)
    return float(np.linalg.norm(obstacles - (p0 + t[:, None] * d), axis=1).min())


def shortest_path(start, goal, obstacles, height, width,
                   preferred=2.0, squeeze_penalty=6.0):
    """Dijkstra on an 8-connected grid with a clearance-seeking cost map.

    Cells are never forbidden outright: the map has genuine one-unit-wide
    bottlenecks, so instead each step costs `1 + squeeze_penalty * max(0,
    preferred - clearance)^2`. The route therefore stays in open space and
    only squeezes past an obstacle where there is no alternative.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    cells = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float)
    clearance = np.linalg.norm(
        cells[:, None, :] - obstacles[None], axis=2
    ).min(1).reshape(height, width)
    cell_cost = 1.0 + squeeze_penalty * np.maximum(0.0, preferred - clearance) ** 2

    src = (int(np.clip(round(start[1]), 0, height - 1)),
           int(np.clip(round(start[0]), 0, width - 1)))
    dst = (int(goal[1]), int(goal[0]))

    moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    best = {src: 0.0}
    previous = {}
    queue = [(0.0, src)]
    while queue:
        cost, u = heapq.heappop(queue)
        if cost > best.get(u, np.inf) + 1e-9:
            continue
        if u == dst:
            break
        for dy, dx, factor in moves:
            v = (u[0] + dy, u[1] + dx)
            if not (0 <= v[0] < height and 0 <= v[1] < width):
                continue
            new_cost = cost + factor * float(cell_cost[v[0], v[1]])
            if new_cost < best.get(v, np.inf) - 1e-9:
                best[v] = new_cost
                previous[v] = u
                heapq.heappush(queue, (new_cost, v))

    if dst not in previous:
        return None
    route, cur = [], dst
    while cur != src:
        route.append(cur)
        cur = previous[cur]
    route.append(src)
    route.reverse()
    # (row, col) -> world (x, y)
    return np.array([[col, row] for row, col in route], dtype=np.float32)


class ScriptedDriver:
    """Own grid planner + pure-pursuit tracker, used for the stage-1 demo."""

    def __init__(self, env_params):
        self.height, self.width = (int(env_params.map_height_width[0]),
                                   int(env_params.map_height_width[1]))
        self.route = None
        self.index = 0
        self.countdown = 0

    def _replan(self, state) -> None:
        obstacles = np.concatenate(
            [np.asarray(state.static_obstacles), np.asarray(state.kinematic_obstacles)]
        )
        goal = np.asarray(state.goal_pos, float)
        self.route = shortest_path(
            np.asarray(state.agent_pos, float), goal, obstacles,
            self.height, self.width, PREFERRED_CLEARANCE, SQUEEZE_PENALTY,
        )
        self.index = 0
        self.countdown = REPLAN_EVERY

    def act(self, state, env_params) -> jnp.ndarray:
        if self.route is None or self.countdown <= 0:
            self._replan(state)
        self.countdown -= 1
        if self.route is None:  # no route: stand still rather than crash
            return jnp.zeros(2, dtype=jnp.float32)

        pos = np.asarray(state.agent_pos, float)
        goal = np.asarray(state.goal_pos, float)
        obstacles = np.concatenate(
            [np.asarray(state.static_obstacles), np.asarray(state.kinematic_obstacles)]
        )

        # follow our own progress along the route instead of re-scanning it
        while (self.index + 1 < len(self.route)
               and np.linalg.norm(self.route[self.index + 1] - pos)
               < np.linalg.norm(self.route[self.index] - pos)):
            self.index += 1

        if np.linalg.norm(goal - pos) < LOOKAHEAD:
            target = goal
        else:
            # farthest waypoint that is close enough *and* reachable in a straight line
            target = self.route[self.index]
            for waypoint in self.route[self.index:]:
                if np.linalg.norm(waypoint - pos) > LOOKAHEAD:
                    break
                if segment_clearance(pos, waypoint, obstacles) >= TRACK_CLEARANCE:
                    target = waypoint

        heading = np.arctan2(state.agent_forward_dir[1], state.agent_forward_dir[0])
        error = wrap_angle(np.arctan2(target[1] - pos[1], target[0] - pos[0]) - heading)
        steer = float(np.clip(STEER_GAIN * error, -1.0, 1.0))

        # ease off when something is straight ahead
        rays = np.asarray(
            RobotaxiEnv.get_observation(state, env_params).collision_rays
        )
        magnitudes = np.linalg.norm(rays, axis=1)
        angles = np.arctan2(rays[:, 1], rays[:, 0])
        relative = np.array([wrap_angle(a - heading) for a in angles])
        forward = np.abs(relative) < np.deg2rad(25)
        clearance = float(magnitudes[forward].min()) if forward.any() else SLOW_CLEAR
        vmax = CRUISE_SPEED if clearance >= SLOW_CLEAR else CRUISE_SPEED * max(
            clearance / SLOW_CLEAR, 0.2)
        throttle = float(np.clip(SPEED_GAIN * (vmax - state.agent_velocity), 0.0, 1.0))
        return jnp.array([throttle, steer], dtype=jnp.float32)


def load_policy(ckpt_dir: Path):
    config = json.loads((ckpt_dir / "config.json").read_text())
    model = ActorCritic(
        random.PRNGKey(0),
        config["obs_size"],
        config["action_size"],
        hidden_size=config["hidden_size"],
        depth=config["depth"],
    )
    with open(ckpt_dir / "model.eqx", "rb") as f:
        model = eqx.tree_deserialise_leaves(f, model)
    return model, config


def main():
    args = parse_args()
    pyrandom.seed(args.seed)
    np.random.seed(args.seed)

    ckpt_dir, env_cfg, model = None, None, None
    if args.policy == "ppo":
        ckpt_dir = Path(args.ckpt)
        if ckpt_dir.is_file():
            ckpt_dir = ckpt_dir.parent
        model, config = load_policy(ckpt_dir)
        env_cfg = config["env"]
    else:
        env_cfg = {"map_id": 1, "max_steps": 600, "path_length": 100, "fps": 60,
                   "num_ray_sensors": 32, "perception_radius": 5.0}

    out_path = Path(args.out or f"results/assignment_{'2_ppo' if args.policy == 'ppo' else '1_environment'}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env_cfg = {**env_cfg, "max_steps": args.max_steps}

    root_key = random.PRNGKey(args.seed)
    env_params, init_state = RobotaxiEnv.init_params(
        key=root_key,
        map_id=env_cfg["map_id"],
        max_steps=env_cfg["max_steps"],
        path_length=env_cfg["path_length"],
        discretization_scale=1,
        fps=env_cfg["fps"],
        perception_radius=env_cfg["perception_radius"],
        num_ray_sensors=env_cfg["num_ray_sensors"],
    )

    state = randomize_init_state(root_key, init_state) if args.random_init else init_state
    frontend = PygameFrontend(RobotaxiEnv, env_params, state, eval_mode=True)
    driver = ScriptedDriver(env_params) if args.policy == "path" else None

    def act(state):
        if args.policy == "ppo":
            obs = RobotaxiEnv.get_observation(state, env_params)
            return greedy_action(model, obs.policy_vector(env_params))
        return driver.act(state, env_params)

    outcome, length = "timeout", 0
    writer = None
    try:
        for step in range(args.max_steps):
            action = act(frontend.state)
            frontend.obs, frontend.state, _, done, frontend.info = RobotaxiEnv.step(
                root_key, frontend.state, action, env_params
            )
            frontend.draw()
            frame = np.frombuffer(
                pygame.image.tobytes(frontend.screen, "RGB"), dtype=np.uint8
            ).reshape(frontend.screen.get_height(), frontend.screen.get_width(), 3)

            if writer is None:
                writer = imageio.get_writer(
                    out_path.as_posix(), fps=args.video_fps, quality=8,
                    macro_block_size=1,
                )
            writer.append_data(frame)

            length = step + 1
            if bool(done):
                goal = BaseEnv._check_goal(frontend.state.agent_pos, frontend.state.goal_pos)
                obstacles = jnp.concatenate(
                    [frontend.state.static_obstacles, frontend.state.kinematic_obstacles],
                    axis=0,
                )
                collision = BaseEnv._check_collisions(frontend.state.agent_pos, obstacles)
                outcome = "success" if bool(goal) else (
                    "collision" if bool(collision) else "timeout"
                )
                break
    finally:
        if writer is not None:
            writer.close()
        pygame.quit()

    print(f"policy={args.policy} seed={args.seed} outcome={outcome} steps={length}")
    print(f"video saved to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
