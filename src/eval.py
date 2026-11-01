"""Evaluate a trained robotaxi PPO checkpoint.

Usage:
    python src/eval.py --ckpt checkpoints/robotaxi_ppo --episodes 20 --seed 42
    python src/eval.py --ckpt checkpoints/robotaxi_ppo --render
"""

import argparse
import json
import random as pyrandom
from pathlib import Path

# Keep evaluation consistent with training (deterministic kernels, seed 42).
import os

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from algorithms.networks import ActorCritic, greedy_action
from env.base import BaseEnv
from env.robotaxi import RobotaxiEnv
from train import randomize_init_state


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=str, default="checkpoints/robotaxi_ppo")
    p.add_argument("--episodes", type=int, default=20, help="randomised eval episodes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--render", action="store_true", help="watch one episode")
    return p.parse_args()


def load_checkpoint(ckpt_dir: Path):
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


def run_episode(model, env_params, init_state, key, randomise: bool, max_steps: int):
    state = randomize_init_state(key, init_state) if randomise else init_state
    obs, state = RobotaxiEnv.reset(key, env_params, state)
    total_reward = 0.0
    outcome = "timeout"
    length = 0
    for _ in range(max_steps + 2):
        vec = obs.policy_vector(env_params)
        action = greedy_action(model, vec)
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
        total_reward += float(reward)
        length += 1
        if bool(done):
            goal = BaseEnv._check_goal(state.agent_pos, state.goal_pos)
            obstacles = jnp.concatenate(
                [state.static_obstacles, state.kinematic_obstacles], axis=0
            )
            collision = BaseEnv._check_collisions(state.agent_pos, obstacles)
            if bool(goal):
                outcome = "success"
            elif bool(collision):
                outcome = "collision"
            else:
                outcome = "timeout"
            break
    return {
        "outcome": outcome,
        "return": total_reward,
        "length": length,
    }


def summarise(episodes: list[dict]) -> dict:
    n = len(episodes)
    outcomes = [e["outcome"] for e in episodes]
    return {
        "episodes": n,
        "success_rate": outcomes.count("success") / n,
        "collision_rate": outcomes.count("collision") / n,
        "timeout_rate": outcomes.count("timeout") / n,
        "mean_return": float(np.mean([e["return"] for e in episodes])),
        "mean_length": float(np.mean([e["length"] for e in episodes])),
    }


def main():
    args = parse_args()
    pyrandom.seed(args.seed)
    np.random.seed(args.seed)

    ckpt_dir = Path(args.ckpt)
    if ckpt_dir.is_file():
        ckpt_dir = ckpt_dir.parent
    model, config = load_checkpoint(ckpt_dir)
    env_cfg = config["env"]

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
    max_steps = env_cfg["max_steps"]

    # exact environment as shipped in main.py (deterministic start)
    standard = run_episode(model, env_params, init_state, root_key, False, max_steps)
    print(f"standard init: {standard}")

    # episodes with the same initial-state randomisation used during training
    keys = random.split(random.fold_in(root_key, 1), args.episodes)
    episodes = [
        run_episode(model, env_params, init_state, k, True, max_steps) for k in keys
    ]
    stats = summarise(episodes)
    print(
        f"randomised init ({args.episodes} eps): "
        f"success={stats['success_rate']:.2f} "
        f"collision={stats['collision_rate']:.2f} "
        f"timeout={stats['timeout_rate']:.2f} "
        f"return={stats['mean_return']:.1f} "
        f"len={stats['mean_length']:.0f}"
    )

    results = {"seed": args.seed, "standard": standard, "randomised": stats,
               "episodes": episodes}
    out_path = ckpt_dir / "eval_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"saved {out_path}")

    if args.render:
        from utils.autoreset import AutoResetWrapper
        from utils.renderer import PygameFrontend

        env = AutoResetWrapper(RobotaxiEnv, env_params, init_state)

        def agent_fn(state):
            obs = RobotaxiEnv.get_observation(state, env_params)
            return greedy_action(model, obs.policy_vector(env_params))

        frontend = PygameFrontend(
            env, env_params, init_state, eval_mode=True, agent_fn=agent_fn
        )
        frontend.run()


if __name__ == "__main__":
    main()
