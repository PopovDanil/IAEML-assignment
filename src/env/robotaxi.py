from functools import partial
from typing import Any

import chex
import equinox
import jax
import numpy as np
from jax import numpy as jnp
from utils import utils

from env.base import (
    FOV,
    FPS,
    NUM_RAY_SENSORS,
    BaseEnv,
    BaseEnvObservation,
    BaseEnvParams,
    BaseEnvState,
)
from env.tasks import BaseTaskSampler

# Vehicle dynamics constants
WHEELBASE = 1.0  # distance between front and rear axles
MAX_SPEED = 8.0  # max velocity (map units / s)
MAX_ACCEL = 4.0  # max acceleration (map units / s^2)
MAX_STEERING_RATE = 3.0  # actuator rate limit while tracking the commanded angle (rad / s)
MAX_STEERING_ANGLE = jnp.pi / 6  # max steering angle (rad)
FRICTION_COEFF = MAX_ACCEL / MAX_SPEED  # linear drag; full throttle balances at max_speed
REPLAN_HZ = 6  # refresh the static-topology route as the vehicle advances
MAP_SCALE = 3  # one source-map cell spans three simulation units
OBJECT_RADIUS = 1.0  # agent, obstacles and goal are radius-one discs
COLLISION_DISTANCE = 2.0 * OBJECT_RADIUS  # agent radius + obstacle radius

# ---------------------------
# Reward design
# ---------------------------
# Both progress terms are dense shaping terms measured against the route that
# is currently stored in the state (so they do not jump when the planner
# refreshes the route):
#
#   r = w_plan * (progress(t+1) - progress(t))     -> move along the DP route
#     + w_path * (dev(t) - dev(t+1))                -> stay on the planned path
#     + w_vel  * speed(t+1) / max_speed             -> keep driving (no parking)
#                                                      (absolute bonus)
#     + GOAL_BONUS                                  -> reach the goal
#     + COLLISION_PENALTY                           -> hit an obstacle
#     + TIME_PENALTY                                -> prefer short episodes
#     - w_act * ||a||^2                             -> smooth controls
#
# `progress` is the arc length from the start of `path_array` to the closest
# point on that polyline. It is used instead of the Euclidean distance to the
# goal: the straight line to the goal here runs *through* a wall, so Euclidean
# progress rewards driving into the obstacle, whereas route progress only
# increases by going around it. The route itself is refreshed at REPLAN_HZ, so
# the shaping terms are not tied to a single fixed potential and are not
# claimed to be exactly policy-invariant.
#
# The collision penalty is deliberately moderate: a huge penalty makes the
# agent learn to park somewhere safe instead of attempting the task, while a
# small one keeps exploration affordable.
PLAN_WEIGHT = 2.0  # scale of the route-progress shaping term
PATH_WEIGHT = 3.0  # scale of the path-deviation shaping term
VELOCITY_WEIGHT = 0.01  # per-step bonus for driving (counteracts parking)
GOAL_BONUS = 150.0  # given once when the agent reaches the goal
COLLISION_PENALTY = -60.0  # given once when the agent collides
TIME_PENALTY = -0.02  # per-step cost so the agent does not dawdle
ACTION_PENALTY_WEIGHT = 1e-3  # per-step cost of large control magnitudes


class RobotaxiEnvParams(BaseEnvParams):
    wheelbase: float = WHEELBASE
    max_speed: float = MAX_SPEED
    max_accel: float = MAX_ACCEL
    max_steering_rate: float = MAX_STEERING_RATE
    max_steering_angle: float = MAX_STEERING_ANGLE
    friction_coeff: float = FRICTION_COEFF
    map_scale: int = MAP_SCALE
    object_radius: float = OBJECT_RADIUS
    collision_distance: float = COLLISION_DISTANCE


class RobotaxiEnvState(BaseEnvState):
    agent_velocity: chex.Scalar  # scalar speed along forward direction
    steering_angle: chex.Scalar  # current steering angle


class RobotaxiObservation(BaseEnvObservation):
    """Observation of the robotaxi agent.

    Extends the base observation with the partially observable vehicle state
    and the relative goal vector so that the observation is (almost) Markov.
    """

    velocity: chex.Scalar  # speed along the forward direction
    steering_angle: chex.Scalar  # current steering angle
    heading: chex.Array  # (2,) unit forward direction, world frame
    goal_rel: chex.Array  # (2,) goal_pos - agent_pos, world frame

    def as_vector(self) -> chex.Array:
        """Concatenate all components into a single flat vector (world frame)."""
        return jnp.concatenate(
            [
                jnp.atleast_1d(self.distance_to_path),
                self.direction_of_path,
                self.collision_rays.ravel(),
                jnp.atleast_1d(self.velocity),
                jnp.atleast_1d(self.steering_angle),
                self.heading,
                self.goal_rel,
            ],
            axis=-1,
        )

    def policy_vector(self, env_params: "RobotaxiEnvParams") -> chex.Array:
        """Flat observation in the agent frame with physical scales removed.

        Layout (N = number of ray sensors):
            [0]         distance to the planned path / map diagonal
            [1:3]       unit direction of the path in the agent frame
            [3:3+2N]    ray hit vectors in the agent frame / perception radius
            [..]        velocity / max speed
            [..]        steering angle / max steering angle
            [..]        relative goal vector in the agent frame / map diagonal
        """
        # rotation world -> agent frame; heading is a unit vector (cos, sin)
        c, s = self.heading[0], self.heading[1]

        def to_agent_frame(v: chex.Array) -> chex.Array:
            return jnp.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], axis=-1)

        height, width = env_params.map_height_width
        map_scale = float(np.hypot(width - 1, height - 1))

        dist = jnp.atleast_1d(self.distance_to_path) / map_scale
        path_dir = to_agent_frame(self.direction_of_path)
        rays = to_agent_frame(self.collision_rays).ravel() / env_params.perception_radius
        velocity = jnp.atleast_1d(self.velocity) / env_params.max_speed
        steering = jnp.atleast_1d(self.steering_angle) / env_params.max_steering_angle
        goal_rel = to_agent_frame(self.goal_rel) / map_scale

        return jnp.concatenate(
            [dist, path_dir, rays, velocity, steering, goal_rel], axis=-1
        )


class RobotaxiEnv(BaseEnv):

    @staticmethod
    def init_params(
        key: chex.PRNGKey,
        map_id: int,
        max_steps: int,
        path_length: int,
        discretization_scale: int = 1,
        perception_radius: float = 5,
        num_ray_sensors: float = NUM_RAY_SENSORS,
        fov: float = FOV,
        fps: float = FPS,
    ) -> tuple[RobotaxiEnvParams, RobotaxiEnvState]:

        if discretization_scale != 1:
            raise ValueError("RobotaxiEnv supports only discretization_scale=1")
        if path_length < 2:
            raise ValueError("path_length must be at least 2")

        task = BaseTaskSampler(map_id)
        scaled_height = (task.height - 1) * MAP_SCALE + 1
        scaled_width = (task.width - 1) * MAP_SCALE + 1

        env_params = RobotaxiEnvParams(
            max_steps_in_episode=max_steps,
            fps=fps,
            step_size=1 / fps,
            map_height_width=(scaled_height, scaled_width),
            nav_grid_shape_dtype=(
                (scaled_height, scaled_width),
                jnp.float32,
            ),
            path_array_shape_dtype=((path_length, 2), jnp.float32),
            discretization_scale=discretization_scale,
            perception_radius=perception_radius,
            agent_FOV=fov,
            num_ray_sensors=num_ray_sensors,
        )

        convert_source_to_world = partial(
            utils.convert_to_world_view, map_shape=(task.height, task.width)
        )
        convert_to_world_f = lambda p: MAP_SCALE * convert_source_to_world(p)
        convert_to_world_vmap = jax.vmap(convert_to_world_f, in_axes=(0))

        init_state = RobotaxiEnvState(
            time=jnp.asarray(0),
            goal_pos=convert_to_world_f(task.goal_pos).astype(jnp.float32),
            agent_pos=convert_to_world_f(task.agent_pos).astype(jnp.float32),
            agent_forward_dir=task.agent_forward_dir.astype(jnp.float32),
            static_obstacles=convert_to_world_vmap(task.static_obstacles).astype(
                jnp.float32
            ),
            kinematic_obstacles=convert_to_world_vmap(task.kinematic_obstacles).astype(
                jnp.float32
            ),
            # Velocities are physical simulation units per second; scaling the
            # layout does not multiply the speed of traffic.
            kinematic_obst_velocities=task.kinematic_obst_velocities.astype(
                jnp.float32
            ),
            path_array=jnp.zeros(
                shape=env_params.path_array_shape_dtype[0],
                dtype=env_params.path_array_shape_dtype[1],
            ),
            agent_velocity=jnp.asarray(0.0, dtype=jnp.float32),
            steering_angle=jnp.asarray(0.0, dtype=jnp.float32),
        )

        # The global route describes static topology. Moving obstacles are
        # handled reactively through the configuration-space ray observation;
        # treating their instantaneous positions as walls can temporarily
        # disconnect narrow passages.
        obstacles = init_state.static_obstacles
        path_array = RobotaxiEnv._find_path(
            init_state.agent_pos, init_state.goal_pos, obstacles, env_params
        )
        init_state = equinox.tree_at(lambda t: t.path_array, init_state, path_array)

        return env_params, init_state

    @partial(jax.jit, static_argnames=("env_params",))
    def reset(
        key: chex.PRNGKey, env_params: RobotaxiEnvParams, init_state: RobotaxiEnvState | None
    ) -> tuple[chex.Array, RobotaxiEnvState]:
        if init_state is not None:
            state = init_state
        else:
            raise Exception("init_state is None is Not implemented!")
        obs = RobotaxiEnv.get_observation(state, env_params)
        return obs, state

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def _apply_dynamics(
        agent_pos: chex.Array,
        agent_forward_dir: chex.Array,
        agent_velocity: chex.Scalar,
        steering_angle: chex.Scalar,
        action: chex.Array,
        env_params: RobotaxiEnvParams,
    ) -> tuple[chex.Array, chex.Array, chex.Scalar, chex.Scalar]:
        """Apply bicycle dynamics model with friction.

        Args:
            agent_pos: (2,) position
            agent_forward_dir: (2,) heading direction
            agent_velocity: scalar speed
            steering_angle: scalar steering angle
            action: (2,) normalized [acceleration, target steering angle] in [-1, 1]
            env_params: environment parameters

        Returns:
            new_pos, new_forward_dir, new_velocity, new_steering_angle
        """
        throttle = jnp.clip(action[0], -1.0, 1.0)
        steering_angle_cmd = jnp.clip(action[1], -1.0, 1.0)

        # Throttle maps linearly to acceleration. Releasing the throttle
        # (throttle == 0) coasts under linear drag; negative throttle is active
        # braking. There is no special exact-zero case, so the mapping stays
        # continuous and fully reachable by a continuous policy.
        accel = throttle * env_params.max_accel

        # The action selects a steering angle. The physical rack follows that
        # target with a finite rate rather than teleporting the front wheels.
        target_steering = steering_angle_cmd * env_params.max_steering_angle
        max_steering_change = env_params.max_steering_rate * env_params.step_size
        steering_change = jnp.clip(
            target_steering - steering_angle,
            -max_steering_change,
            max_steering_change,
        )
        new_steering_angle = jnp.clip(
            steering_angle + steering_change,
            -env_params.max_steering_angle,
            env_params.max_steering_angle,
        )

        # Linear drag (opposes motion); balances max_accel at max_speed
        drag = env_params.friction_coeff * agent_velocity

        # Velocity update: acceleration - drag
        new_velocity = agent_velocity + (accel - drag) * env_params.step_size
        new_velocity = jnp.clip(new_velocity, 0.0, env_params.max_speed)

        # Bicycle model: heading rate = (v / L) * tan(delta)
        heading_rate = (new_velocity / env_params.wheelbase) * jnp.tan(new_steering_angle)
        new_heading = jnp.arctan2(agent_forward_dir[1], agent_forward_dir[0]) + heading_rate * env_params.step_size

        # New forward direction from updated heading
        new_forward_dir = jnp.array([jnp.cos(new_heading), jnp.sin(new_heading)], dtype=jnp.float32)

        # Position update
        new_pos = agent_pos + new_velocity * new_forward_dir * env_params.step_size

        return new_pos, new_forward_dir, new_velocity, new_steering_angle

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def _move_kinematic_obstacles(
        env_state: RobotaxiEnvState, env_params: RobotaxiEnvParams
    ) -> tuple[chex.Array, chex.Array]:
        """Move dynamic discs and reflect them at the simulation boundary."""
        positions = env_state.kinematic_obstacles
        velocities = env_state.kinematic_obst_velocities
        height, width = env_params.map_height_width
        lower = jnp.full((2,), env_params.object_radius, dtype=positions.dtype)
        upper = jnp.array(
            [width - 1, height - 1], dtype=positions.dtype
        ) - env_params.object_radius

        proposed = positions + velocities * env_params.step_size
        reflect = jnp.logical_or(proposed < lower, proposed > upper)
        new_velocities = jnp.where(reflect, -velocities, velocities)
        new_positions = jnp.clip(
            positions + new_velocities * env_params.step_size, lower, upper
        )
        return new_positions, new_velocities

    @staticmethod
    def _check_collisions(
        agent_pos: chex.Array,
        obstacles: chex.Array,
        env_params: RobotaxiEnvParams,
    ) -> chex.Array:
        """Circle-circle overlap for a radius-one agent and obstacles."""
        distances = jnp.linalg.norm(agent_pos - obstacles, axis=-1)
        return jnp.any(distances < env_params.collision_distance - 1e-4)

    @staticmethod
    def _check_goal(
        agent_pos: chex.Array, goal_pos: chex.Array, env_params: RobotaxiEnvParams
    ) -> chex.Array:
        """The goal is reached when the vehicle centre enters the goal disc."""
        return jnp.linalg.norm(agent_pos - goal_pos) < env_params.object_radius

    @staticmethod
    def _check_swept_collisions(
        agent_start: chex.Array,
        agent_end: chex.Array,
        obstacles_start: chex.Array,
        obstacles_end: chex.Array,
        env_params: RobotaxiEnvParams,
    ) -> chex.Array:
        """Detect overlap anywhere during a step, including moving obstacles."""
        relative_start = agent_start - obstacles_start
        relative_delta = (agent_end - obstacles_end) - relative_start
        denominator = jnp.sum(jnp.square(relative_delta), axis=-1)
        fraction = jnp.clip(
            -jnp.sum(relative_start * relative_delta, axis=-1)
            / jnp.maximum(denominator, 1e-12),
            0.0,
            1.0,
        )
        closest = relative_start + fraction[:, None] * relative_delta
        obstacle_hit = jnp.any(
            jnp.linalg.norm(closest, axis=-1)
            < env_params.collision_distance - 1e-4
        )

        height, width = env_params.map_height_width
        lower = env_params.object_radius
        upper = jnp.array([width - 1, height - 1], dtype=agent_end.dtype) - lower
        boundary_hit = jnp.any(jnp.logical_or(agent_end < lower, agent_end > upper))
        return jnp.logical_or(obstacle_hit, boundary_hit)

    @partial(jax.jit, static_argnames=("env_params",))
    def step(
        key: chex.PRNGKey,
        env_state: RobotaxiEnvState,
        action: chex.Array,
        env_params: RobotaxiEnvParams,
    ) -> tuple[
        chex.Array, RobotaxiEnvState, chex.Scalar, chex.Array, dict[Any, Any]
    ]:
        obstacles = jnp.concatenate(
            [env_state.static_obstacles, env_state.kinematic_obstacles], axis=0
        )

        # Apply bicycle dynamics
        new_agent_pos, new_forward_dir, new_velocity, new_steering_angle = (
            RobotaxiEnv._apply_dynamics(
                env_state.agent_pos,
                env_state.agent_forward_dir,
                env_state.agent_velocity,
                env_state.steering_angle,
                action,
                env_params,
            )
        )

        # Move kinematic obstacles using reflection, which avoids the teleport
        # produced by modulo wrapping and makes swept collision well-defined.
        kinematic_obstacles, kinematic_velocities = (
            RobotaxiEnv._move_kinematic_obstacles(env_state, env_params)
        )

        # Increment time first: the timeout check must use the new time,
        # otherwise an episode executes max_steps + 1 actions.
        new_time = env_state.time + 1

        # Collision / goal / timeout checks. Collision has precedence over
        # success, so each completed episode has exactly one outcome.
        all_obstacles = jnp.concatenate(
            [env_state.static_obstacles, kinematic_obstacles], axis=0
        )
        old_all_obstacles = jnp.concatenate(
            [env_state.static_obstacles, env_state.kinematic_obstacles], axis=0
        )
        collision_done = RobotaxiEnv._check_swept_collisions(
            env_state.agent_pos,
            new_agent_pos,
            old_all_obstacles,
            all_obstacles,
            env_params,
        )
        goal_reached = RobotaxiEnv._check_goal(
            new_agent_pos, env_state.goal_pos, env_params
        )
        goal_done = jnp.logical_and(goal_reached, jnp.logical_not(collision_done))
        terminated = jnp.logical_or(goal_done, collision_done)
        time_done = jnp.logical_and(
            new_time >= env_params.max_steps_in_episode,
            jnp.logical_not(terminated),
        )
        done = jnp.logical_or(terminated, time_done)

        # Shaping is measured against the route stored at the beginning of
        # this step, so refreshing the route cannot create a reward jump.
        old_distance, _, old_progress, _ = RobotaxiEnv._path_features(
            env_state.agent_pos, env_state.path_array
        )
        new_distance, _, new_progress, _ = RobotaxiEnv._path_features(
            new_agent_pos, env_state.path_array
        )

        # Refresh the route at REPLAN_HZ. The full DP planner is the most
        # expensive part of the step, so running it on every frame is not
        # worth it; 6 Hz keeps the route responsive to the moving obstacles.
        replan_every = max(1, int(round(env_params.fps / REPLAN_HZ)))
        replan = jnp.mod(new_time, replan_every) == 0
        path_array = jax.lax.cond(
            replan,
            lambda _: RobotaxiEnv._find_path(
                new_agent_pos, env_state.goal_pos, env_state.static_obstacles, env_params
            ),
            lambda _: env_state.path_array,
            None,
        )

        # Reward function: dense route progress + terminal outcomes.
        plan_reward = PLAN_WEIGHT * (new_progress - old_progress)
        path_reward = PATH_WEIGHT * (old_distance - new_distance)
        goal_reward = jnp.where(goal_done, GOAL_BONUS, 0.0)
        collision_reward = jnp.where(collision_done, COLLISION_PENALTY, 0.0)
        velocity_reward = VELOCITY_WEIGHT * (new_velocity / env_params.max_speed)
        time_reward = TIME_PENALTY
        action_reward = -ACTION_PENALTY_WEIGHT * jnp.sum(jnp.square(action))
        reward = (
            plan_reward
            + path_reward
            + velocity_reward
            + goal_reward
            + collision_reward
            + time_reward
            + action_reward
        )

        new_state = RobotaxiEnvState(
            time=new_time,
            goal_pos=env_state.goal_pos,
            agent_pos=new_agent_pos,
            agent_forward_dir=new_forward_dir,
            static_obstacles=env_state.static_obstacles,
            kinematic_obstacles=kinematic_obstacles,
            kinematic_obst_velocities=kinematic_velocities,
            path_array=path_array,
            agent_velocity=new_velocity,
            steering_angle=new_steering_angle,
        )

        obs = RobotaxiEnv.get_observation(new_state, env_params)
        info = {
            "time": new_time,
            "distance_to_path": obs.distance_to_path,
            "direction_of_path": obs.direction_of_path,
            "velocity": new_velocity,
            "steering_angle": new_steering_angle,
            "goal_reached": goal_done,
            "collision": collision_done,
            "terminated": terminated,
            "truncated": time_done,
        }

        return obs, new_state, reward, done, info

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def _find_path(
        agent_pos: chex.Array,
        goal_pos: chex.Array,
        obstacles: chex.Array,
        env_params: RobotaxiEnvParams,
    ) -> chex.Array:
        """Plan a fixed-size route for the centre of a radius-one vehicle.

        The source map is expanded before this function is called. Planning is
        performed on the expanded unit grid, and cells whose centres would put
        the vehicle in contact with an obstacle are excluded.
        """
        height, width = env_params.map_height_width
        yy, xx = jnp.meshgrid(
            jnp.arange(height, dtype=jnp.float32),
            jnp.arange(width, dtype=jnp.float32),
            indexing="ij",
        )
        grid_points = jnp.stack([xx, yy], axis=-1)
        clearance = jnp.min(
            jnp.linalg.norm(
                grid_points[:, :, None, :] - obstacles[None, None, :, :], axis=-1
            ),
            axis=-1,
        )
        radius = env_params.object_radius
        blocked = clearance < env_params.collision_distance - 1e-4
        blocked = jnp.logical_or(
            blocked,
            jnp.logical_or(
                jnp.logical_or(xx < radius, xx > (width - 1 - radius)),
                jnp.logical_or(yy < radius, yy > (height - 1 - radius)),
            ),
        )

        goal = jnp.round(goal_pos).astype(jnp.int32)
        goal = jnp.clip(goal, jnp.array([1, 1]), jnp.array([width - 2, height - 2]))
        values = jnp.full((height, width), jnp.inf, dtype=jnp.float32)
        values = values.at[goal[1], goal[0]].set(0.0)

        def propagate(_, current):
            padded = jnp.pad(current, 1, constant_values=jnp.inf)
            cardinal = jnp.stack(
                [
                    padded[:-2, 1:-1],
                    padded[2:, 1:-1],
                    padded[1:-1, :-2],
                    padded[1:-1, 2:],
                ],
                axis=-1,
            )
            diagonal = jnp.stack(
                [
                    padded[:-2, :-2],
                    padded[:-2, 2:],
                    padded[2:, :-2],
                    padded[2:, 2:],
                ],
                axis=-1,
            )
            candidate = jnp.minimum(
                jnp.min(cardinal, axis=-1) + 1.0,
                jnp.min(diagonal, axis=-1) + jnp.sqrt(2.0),
            )
            updated = jnp.minimum(current, candidate)
            updated = jnp.where(blocked, jnp.inf, updated)
            return updated.at[goal[1], goal[0]].set(0.0)

        path_length = env_params.path_array_shape_dtype[0][0]
        values = jax.lax.fori_loop(0, path_length, propagate, values)

        start = jnp.round(agent_pos).astype(jnp.int32)
        start = jnp.clip(start, jnp.array([1, 1]), jnp.array([width - 2, height - 2]))
        moves = jnp.array(
            [
                [0, 0],
                [1, 0],
                [-1, 0],
                [0, 1],
                [0, -1],
                [1, 1],
                [1, -1],
                [-1, 1],
                [-1, -1],
            ],
            dtype=jnp.int32,
        )

        def trace(position, _):
            candidates = position + moves
            candidates = jnp.clip(
                candidates,
                jnp.array([0, 0]),
                jnp.array([width - 1, height - 1]),
            )
            scores = values[candidates[:, 1], candidates[:, 0]]
            next_position = candidates[jnp.argmin(scores)]
            return next_position, next_position.astype(jnp.float32)

        _, remainder = jax.lax.scan(trace, start, xs=None, length=path_length - 1)
        return jnp.concatenate([start[None].astype(jnp.float32), remainder], axis=0)

    @staticmethod
    def _path_length(path_array: chex.Array) -> chex.Scalar:
        """Total polyline length of the planned route (in map units)."""
        return jnp.sum(jnp.linalg.norm(jnp.diff(path_array, axis=0), axis=1))

    @staticmethod
    def _path_features(
        pos: chex.Array, path_array: chex.Array
    ) -> tuple[chex.Scalar, chex.Array, chex.Scalar, chex.Scalar]:
        """Project `pos` onto every path segment and take the closest one.

        Returns ``(distance, direction, progress, remaining)`` where:

        * ``distance`` is the true point-to-segment distance (the projection
          parameter is clamped to ``[0, 1]``, so points beyond the endpoints
          are handled correctly);
        * ``direction`` is the unit tangent of the closest segment;
        * ``progress`` is the arc length from the first waypoint to the
          projection;
        * ``remaining`` is the remaining polyline length.
        """
        starts = path_array[:-1]
        segments = path_array[1:] - starts
        lengths_sq = jnp.sum(jnp.square(segments), axis=-1)
        lengths = jnp.sqrt(lengths_sq)

        # Zero-length segments are common at the goal (the DP path pads with
        # repeated waypoints). A safe denominator avoids 0/0 without changing
        # the result for non-degenerate segments.
        safe_lengths_sq = jnp.where(lengths_sq > 1e-12, lengths_sq, 1.0)
        relative = pos - starts
        t = jnp.clip(
            jnp.sum(relative * segments, axis=-1) / safe_lengths_sq, 0.0, 1.0
        )
        projections = starts + t[:, None] * segments
        distances = jnp.linalg.norm(pos - projections, axis=-1)

        closest_idx = jnp.argmin(distances)
        distance = distances[closest_idx]

        segment_length = lengths[closest_idx]
        direction = segments[closest_idx] / (segment_length + 1e-8)
        direction = jnp.where(
            segment_length > 1e-8,
            direction,
            jnp.array([1.0, 0.0], dtype=path_array.dtype),
        )

        cumulative = jnp.concatenate(
            [jnp.zeros((1,), dtype=path_array.dtype), jnp.cumsum(lengths)]
        )
        progress = cumulative[closest_idx] + t[closest_idx] * segment_length
        remaining = jnp.maximum(cumulative[-1] - progress, 0.0)
        return distance, direction, progress, remaining

    @staticmethod
    def _path_deviation(pos: chex.Array, path_array: chex.Array) -> chex.Scalar:
        """Distance from `pos` to the closest segment of the planned path."""
        distance, _, _, _ = RobotaxiEnv._path_features(pos, path_array)
        return distance

    @staticmethod
    def get_observation(
        env_state: RobotaxiEnvState, env_params: RobotaxiEnvParams
    ) -> RobotaxiObservation:
        distance_to_path, path_dir, _, _ = RobotaxiEnv._path_features(
            env_state.agent_pos, env_state.path_array
        )

        obstacles = jnp.concatenate(
            [env_state.static_obstacles, env_state.kinematic_obstacles], axis=0
        )
        rays = BaseEnv._generate_rays(
            env_state.agent_forward_dir,
            n_rays=env_params.num_ray_sensors,
            fov=env_params.agent_FOV,
        )
        # Intersect rays with configuration-space obstacles (radius two): the
        # returned magnitude is how far the vehicle centre can travel before
        # its radius-one body touches a radius-one obstacle.
        ray_perceptions = BaseEnv._ray_circle_intersections(
            env_state.agent_pos,
            rays,
            obstacles,
            circle_radius=env_params.collision_distance,
        )
        ray_perceptions = jnp.minimum(ray_perceptions, env_params.perception_radius)
        rays = rays * ray_perceptions[:, None]

        return RobotaxiObservation(
            distance_to_path=distance_to_path,
            direction_of_path=path_dir,
            collision_rays=rays,
            velocity=env_state.agent_velocity,
            steering_angle=env_state.steering_angle,
            heading=env_state.agent_forward_dir,
            goal_rel=env_state.goal_pos - env_state.agent_pos,
        )
