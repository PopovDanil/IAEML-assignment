"""Regression tests for the robotaxi environment and PPO utilities.

Run with:
    JAX_PLATFORM_NAME=cpu python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np

from algorithms.ppo import compute_gae
from env.base import FPS, NUM_RAY_SENSORS
from env.robotaxi import RobotaxiEnv


def make_env(map_id: int = 1, max_steps: int = 600, num_rays: int = 32):
    return RobotaxiEnv.init_params(
        key=jax.random.PRNGKey(0),
        map_id=map_id,
        max_steps=max_steps,
        path_length=100,
        discretization_scale=1,
        fps=FPS,
        perception_radius=8.0,
        num_ray_sensors=num_rays,
    )


class TestPathGeometry(unittest.TestCase):
    def test_projection_is_clamped_to_segment(self):
        path = jnp.array([[0.0, 0.0], [1.0, 0.0]])

        # Beyond the start: the infinite-line projection would give 0.
        distance, _, progress, remaining = RobotaxiEnv._path_features(
            jnp.array([-10.0, 0.0]), path
        )
        self.assertAlmostEqual(float(distance), 10.0, places=5)
        self.assertAlmostEqual(float(progress), 0.0, places=5)
        self.assertAlmostEqual(float(remaining), 1.0, places=5)

        # Beyond the end: distance to the endpoint, not to the infinite line.
        distance, _, progress, _ = RobotaxiEnv._path_features(
            jnp.array([10.0, 0.0]), path
        )
        self.assertAlmostEqual(float(distance), 9.0, places=5)
        self.assertAlmostEqual(float(progress), 1.0, places=5)

    def test_progress_along_path(self):
        path = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
        distance, direction, progress, remaining = RobotaxiEnv._path_features(
            jnp.array([1.5, 1.0]), path
        )
        self.assertAlmostEqual(float(distance), 0.5, places=5)
        self.assertAlmostEqual(float(progress), 2.0, places=5)
        self.assertAlmostEqual(float(remaining), 1.0, places=5)
        np.testing.assert_allclose(np.asarray(direction), [0.0, 1.0], atol=1e-6)

    def test_last_waypoint_is_safe(self):
        path = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        self.assertAlmostEqual(
            float(RobotaxiEnv._path_deviation(jnp.array([2.0, 0.0]), path)),
            0.0,
            places=5,
        )


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.env_params, _ = make_env(max_steps=10)

    def _step(self, velocity, action, steering=0.0):
        return RobotaxiEnv._apply_dynamics(
            jnp.array([0.0, 0.0]),
            jnp.array([1.0, 0.0]),
            jnp.asarray(velocity, dtype=jnp.float32),
            jnp.asarray(steering, dtype=jnp.float32),
            jnp.asarray(action, dtype=jnp.float32),
            self.env_params,
        )

    def test_zero_throttle_zero_speed_stays_still(self):
        pos, _, velocity, _ = self._step(0.0, [0.0, 0.0])
        self.assertAlmostEqual(float(velocity), 0.0, places=6)
        np.testing.assert_allclose(np.asarray(pos), [0.0, 0.0], atol=1e-6)

    def test_positive_throttle_increases_speed(self):
        _, _, velocity, _ = self._step(0.0, [1.0, 0.0])
        self.assertGreater(float(velocity), 0.0)

    def test_negative_throttle_brakes_harder_than_coasting(self):
        _, _, coast, _ = self._step(4.0, [0.0, 0.0])
        _, _, brake, _ = self._step(4.0, [-1.0, 0.0])
        self.assertLess(float(brake), float(coast))

    def test_zero_throttle_response_is_continuous(self):
        # The old exact-zero engine brake produced a ~0.13 map-unit/s jump
        # between throttle 0 and throttle +/-1e-3. The continuous mapping must
        # not contain that discontinuity.
        _, _, coast, _ = self._step(4.0, [0.0, 0.0])
        _, _, tiny_pos, _ = self._step(4.0, [1e-3, 0.0])
        _, _, tiny_neg, _ = self._step(4.0, [-1e-3, 0.0])
        self.assertLess(abs(float(tiny_pos) - float(coast)), 1e-3)
        self.assertLess(abs(float(tiny_neg) - float(coast)), 1e-3)

    def test_steering_self_centers(self):
        _, _, _, steering = self._step(2.0, [0.0, 0.0], steering=0.3)
        self.assertLess(float(steering), 0.3)
        self.assertGreater(float(steering), 0.0)

    def test_positive_steering_changes_heading(self):
        _, heading, _, _ = self._step(2.0, [0.0, 1.0])
        self.assertGreater(float(heading[1]), 0.0)

    def test_steering_action_is_a_rate_limited_target_angle(self):
        _, _, _, steering = self._step(2.0, [0.0, 1.0], steering=-0.3)
        expected_change = self.env_params.max_steering_rate / self.env_params.fps
        self.assertAlmostEqual(float(steering), -0.3 + expected_change, places=5)


class TestCollisionGeometry(unittest.TestCase):
    def test_radius_one_circles_collide_below_distance_two(self):
        env_params, _ = make_env(max_steps=10)
        obstacles = jnp.array([[1.5, 0.0]], dtype=jnp.float32)
        self.assertTrue(
            bool(RobotaxiEnv._check_collisions(jnp.array([0.0, 0.0]), obstacles, env_params))
        )

    def test_collision_takes_precedence_over_goal(self):
        env_params, state = make_env(max_steps=10)
        obstacle = state.agent_pos[None, :]
        state = eqx.tree_at(lambda s: s.static_obstacles, state, obstacle)
        state = eqx.tree_at(lambda s: s.goal_pos, state, state.agent_pos)
        _, _, _, done, info = RobotaxiEnv.step(
            jax.random.PRNGKey(0), state, jnp.zeros(2), env_params
        )
        self.assertTrue(bool(done))
        self.assertTrue(bool(info["collision"]))
        self.assertFalse(bool(info["goal_reached"]))


class TestEpisode(unittest.TestCase):
    def test_timeout_uses_exactly_max_steps_actions(self):
        env_params, state = make_env(max_steps=5)
        actions = 0
        while True:
            _, state, _, done, _ = RobotaxiEnv.step(
                jax.random.PRNGKey(0), state, jnp.array([0.0, 0.0]), env_params
            )
            actions += 1
            if bool(done):
                break
            self.assertLess(actions, 10)
        self.assertEqual(actions, 5)
        self.assertEqual(int(state.time), 5)


class TestGAE(unittest.TestCase):
    def test_timeout_cuts_recursion_but_bootstraps(self):
        rewards = jnp.array([[0.0], [10.0]])
        values = jnp.zeros_like(rewards)
        values_next = jnp.zeros_like(rewards)

        advantages, _ = compute_gae(
            rewards,
            values,
            values_next,
            bootstrap_masks=jnp.array([[1.0], [0.0]]),
            recursion_masks=jnp.array([[0.0], [0.0]]),
            gamma=0.995,
            lam=0.95,
        )
        self.assertAlmostEqual(float(advantages[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(advantages[1, 0]), 10.0, places=5)


class TestKinematicObstacles(unittest.TestCase):
    def test_axis_aligned_velocities_match_world_motion(self):
        env_params, state = make_env(map_id=1, max_steps=10)
        _, next_state, _, _, _ = RobotaxiEnv.step(
            jax.random.PRNGKey(0), state, jnp.array([0.0, 0.0]), env_params
        )
        delta = np.asarray(next_state.kinematic_obstacles - state.kinematic_obstacles)
        expected = np.asarray(state.kinematic_obst_velocities) / env_params.fps
        np.testing.assert_allclose(delta, expected, atol=1e-5)

        # h obstacles move along world X, v obstacles along world Y.
        velocities = np.asarray(state.kinematic_obst_velocities)
        horizontal = velocities[:, 0] != 0
        vertical = velocities[:, 1] != 0
        self.assertTrue(np.any(horizontal))
        self.assertTrue(np.any(vertical))
        np.testing.assert_allclose(delta[horizontal, 1], 0.0, atol=1e-6)
        np.testing.assert_allclose(delta[vertical, 0], 0.0, atol=1e-6)


class TestMaps(unittest.TestCase):
    def test_all_maps_produce_a_complete_route(self):
        for map_id in (0, 1, 2):
            with self.subTest(map_id=map_id):
                env_params, state = make_env(map_id=map_id)
                self.assertGreater(float(RobotaxiEnv._path_length(state.path_array)), 0.0)
                self.assertAlmostEqual(
                    float(jnp.linalg.norm(state.path_array[-1] - state.goal_pos)),
                    0.0,
                    places=4,
                )
                self.assertEqual(
                    RobotaxiEnv.get_observation(state, env_params)
                    .policy_vector(env_params)
                    .shape[0],
                    1 + 2 + 2 * env_params.num_ray_sensors + 1 + 1 + 2,
                )

    def test_source_map_is_scaled_without_changing_topology(self):
        env_params, state = make_env(map_id=1)
        self.assertEqual(env_params.map_scale, 3)
        self.assertEqual(env_params.map_height_width, (28, 58))
        self.assertAlmostEqual(float(state.agent_pos[0] % 3), 0.0, places=5)
        self.assertAlmostEqual(float(state.agent_pos[1] % 3), 0.0, places=5)

    def test_unsupported_discretization_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            RobotaxiEnv.init_params(
                key=jax.random.PRNGKey(0), map_id=1, max_steps=10,
                path_length=100, discretization_scale=2,
            )


if __name__ == "__main__":
    unittest.main()
