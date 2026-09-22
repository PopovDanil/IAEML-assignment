from functools import partial
from typing import Any

import chex
import equinox
import jax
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
MAX_STEERING_RATE = 6.0  # max steering angle rate (rad / s)
MAX_STEERING_ANGLE = jnp.pi / 6  # max steering angle (rad)
FRICTION_COEFF = MAX_ACCEL / MAX_SPEED  # linear drag; full throttle balances at max_speed
ROTATIONAL_FRICTION = 10.0  # self-centering of the steering angle
ENGINE_BRAKE = 8.0  # deceleration applied when throttle is released


class RobotaxiEnvParams(BaseEnvParams):
    wheelbase: float = WHEELBASE
    max_speed: float = MAX_SPEED
    max_accel: float = MAX_ACCEL
    max_steering_rate: float = MAX_STEERING_RATE
    max_steering_angle: float = MAX_STEERING_ANGLE
    friction_coeff: float = FRICTION_COEFF
    rotational_friction: float = ROTATIONAL_FRICTION
    engine_brake: float = ENGINE_BRAKE


class RobotaxiEnvState(BaseEnvState):
    agent_velocity: chex.Scalar  # scalar speed along forward direction
    steering_angle: chex.Scalar  # current steering angle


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

        task = BaseTaskSampler(map_id)

        env_params = RobotaxiEnvParams(
            max_steps_in_episode=max_steps,
            fps=fps,
            step_size=1 / fps,
            map_height_width=(task.height, task.width),
            nav_grid_shape_dtype=(
                (task.height * discretization_scale, task.width * discretization_scale),
                jnp.float32,
            ),
            path_array_shape_dtype=((path_length, 2), jnp.float32),
            discretization_scale=discretization_scale,
            perception_radius=perception_radius,
            agent_FOV=fov,
            num_ray_sensors=num_ray_sensors,
        )

        convert_to_world_f = partial(
            utils.convert_to_world_view, map_shape=env_params.map_height_width
        )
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

        obstacles = jnp.concatenate(
            [init_state.static_obstacles, init_state.kinematic_obstacles], axis=0
        )
        path_array = BaseEnv._find_path(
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
            action: (2,) normalized [throttle, steering] in [-1, 1]
            env_params: environment parameters

        Returns:
            new_pos, new_forward_dir, new_velocity, new_steering_angle
        """
        throttle = jnp.clip(action[0], -1.0, 1.0)
        steer_cmd = jnp.clip(action[1], -1.0, 1.0)

        accel = throttle * env_params.max_accel
        accel = jnp.where(throttle == 0.0, -env_params.engine_brake, accel)

        # Steering: rate command with self-centering toward straight
        steering_rate = steer_cmd * env_params.max_steering_rate
        steering_rate = steering_rate - env_params.rotational_friction * steering_angle

        # Integrate steering angle
        new_steering_angle = steering_angle + steering_rate * env_params.step_size
        new_steering_angle = jnp.clip(
            new_steering_angle, -env_params.max_steering_angle, env_params.max_steering_angle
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

        # Move kinematic obstacles
        kinematic_obstacles = BaseEnv._move_kinematic_obstacles(env_state, env_params)

        # Collision check with new position
        all_obstacles = jnp.concatenate(
            [env_state.static_obstacles, kinematic_obstacles], axis=0
        )
        goal_done = BaseEnv._check_goal(new_agent_pos, env_state.goal_pos)
        collision_done = BaseEnv._check_collisions(new_agent_pos, all_obstacles)
        time_done = env_state.time >= env_params.max_steps_in_episode
        done = jnp.logical_or(goal_done, jnp.logical_or(collision_done, time_done))

        # Reward function: dense reward based on progress toward goal
        prev_dist = jnp.linalg.norm(env_state.agent_pos - env_state.goal_pos)
        new_dist = jnp.linalg.norm(new_agent_pos - env_state.goal_pos)
        progress_reward = (prev_dist - new_dist) * 10.0  # reward for moving closer
        collision_penalty = jnp.where(collision_done, -100.0, 0.0)
        goal_reward = jnp.where(goal_done, 200.0, 0.0)
        time_penalty = -0.1  # small per-step penalty to encourage efficiency
        reward = progress_reward + collision_penalty + goal_reward + time_penalty

        # Increment time
        new_time = env_state.time + 1

        # Update path array every second
        pred = jnp.mod(new_time, env_params.fps)
        path_array = jax.lax.cond(
            pred,
            lambda _: BaseEnv._find_path(
                new_agent_pos, env_state.goal_pos, all_obstacles, env_params
            ),
            lambda _: env_state.path_array,
            None,
        )

        new_state = RobotaxiEnvState(
            time=new_time,
            goal_pos=env_state.goal_pos,
            agent_pos=new_agent_pos,
            agent_forward_dir=new_forward_dir,
            static_obstacles=env_state.static_obstacles,
            kinematic_obstacles=kinematic_obstacles,
            kinematic_obst_velocities=env_state.kinematic_obst_velocities,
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
        }

        return obs, new_state, reward, done, info

    def get_observation(
        env_state: RobotaxiEnvState, env_params: RobotaxiEnvParams
    ) -> BaseEnvObservation:
        dists = jnp.linalg.norm(env_state.path_array - env_state.agent_pos, axis=1)
        closest_idx = jnp.argmin(dists)
        path_vec = (
            env_state.path_array.at[closest_idx + 1].get()
            - env_state.path_array.at[closest_idx].get()
        )
        path_dir = path_vec / (jnp.linalg.norm(path_vec) + 1e-8)

        anchor = env_state.path_array.at[closest_idx].get()
        rel_vec = env_state.agent_pos - anchor
        proj_len = jnp.dot(rel_vec, path_dir)
        proj_point = anchor + proj_len * path_dir
        distance_to_path = jnp.linalg.norm(env_state.agent_pos - proj_point)

        obstacles = jnp.concatenate(
            [env_state.static_obstacles, env_state.kinematic_obstacles], axis=0
        )
        rays, ray_perceptions = BaseEnv._collision_ray_intersections(
            env_state.agent_pos, env_state.agent_forward_dir, obstacles, env_params
        )
        rays = rays * ray_perceptions[:, None]

        return BaseEnvObservation(
            distance_to_path=distance_to_path,
            direction_of_path=path_dir,
            collision_rays=rays,
        )
