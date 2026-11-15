import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pygame
from jax import random

from utils import utils

FPS = 60
WINDOW_SCALE = 1.5

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK_GRAY = (80, 80, 80)
RED = (200, 50, 50)
BLUE = (50, 50, 200)
GREEN = (50, 200, 50)
YELLOW = (200, 200, 50)
WHITE_BG = (255, 255, 255)

class PygameFrontend:
    def __init__(self, env, env_params, init_state, eval_mode=False, agent_fn=None):
        pygame.init()
        self.env = env
        self.params = env_params
        self.init_state = init_state
        self.eval_mode = eval_mode
        self.agent_fn = agent_fn

        h, w = int(env_params.map_height_width[0]), int(env_params.map_height_width[1])
        world_scale = int(getattr(env_params, "map_scale", 1))
        self.CELL_SIZE = max(1, int(40 * WINDOW_SCALE / world_scale))
        self.screen = pygame.display.set_mode((w * self.CELL_SIZE, h * self.CELL_SIZE))
        pygame.display.set_caption("2D Env Renderer")

        object_radius = float(getattr(env_params, "object_radius", 0.5))
        self.COLLIDER_RADIUS_PX = max(1, int(object_radius * self.CELL_SIZE))
        self.AGENT_RADIUS_PX = self.COLLIDER_RADIUS_PX
        self.GOAL_RADIUS_PX = self.COLLIDER_RADIUS_PX
        self.OBSTACLE_SIDE_PX = 2 * self.COLLIDER_RADIUS_PX

        self.clock = pygame.time.Clock()
        self.key = random.PRNGKey(0)
        self.obs, self.state = self.env.reset(self.key, env_params, init_state)
        self.info = {}
        self.running = True

        self.font = pygame.font.Font(None, int(15 * WINDOW_SCALE))
        self.ray_surf = None

        self.map_shape = env_params.map_height_width

    def _to_px(self, pos_map):
        y, x = pos_map
        return (int((x + 0.5) * self.CELL_SIZE), int((y + 0.5) * self.CELL_SIZE))

    def _map_to_screen_vec(self, vec):
        return np.array([vec[0], -vec[1]], dtype=np.float32)

    def draw_square_with_striped_circle(
        self, center_px, square_side_px, circle_radius_px, square_color, num_stripes=6
    ):
        pygame.draw.rect(
            self.screen,
            square_color,
            (
                center_px[0] - square_side_px // 2,
                center_px[1] - square_side_px // 2,
                square_side_px,
                square_side_px,
            ),
        )
        for i in range(-num_stripes, num_stripes + 1):
            y_offset = i * circle_radius_px / num_stripes
            half_width = math.sqrt(max(circle_radius_px**2 - y_offset**2, 0))
            start_pos = (int(center_px[0] - half_width), int(center_px[1] + y_offset))
            end_pos = (int(center_px[0] + half_width), int(center_px[1] + y_offset))
            pygame.draw.line(self.screen, BLACK, start_pos, end_pos, 1)

    def draw_path(self, path_array: np.ndarray, agent_pos_map: np.ndarray):
        if path_array.shape[0] == 0:
            return

        waypoints = np.vstack([agent_pos_map[None], path_array])
        pixels = [
            (int((wp[1] + 0.5) * self.CELL_SIZE), int((wp[0] + 0.5) * self.CELL_SIZE))
            for wp in waypoints
        ]

        for start, end in zip(pixels[:-1], pixels[1:]):
            pygame.draw.line(self.screen, BLUE, start, end, 3)

    def draw_rays(self, screen: pygame.Surface, agent_px, rays_np, cell_size, alpha=80):
        screen_width, screen_height = screen.get_size()
        if self.ray_surf is None or self.ray_surf.get_size() != (screen_width, screen_height):
            self.ray_surf = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)
        else:
            self.ray_surf.fill((0, 0, 0, 0))

        for vec in rays_np:
            end_px = (int(agent_px[0] + vec[0] * cell_size),
                       int(agent_px[1] - vec[1] * cell_size))
            pygame.draw.line(self.ray_surf, (255, 0, 0, alpha), agent_px, end_px, 2)

        screen.blit(self.ray_surf, (0, 0))

    def draw_info(self, screen: pygame.Surface, info: dict, position=(10, 10), line_height=25, color=(255, 255, 255)):
        font = self.font
        x, y = position

        num_lines = len(info)
        box_height = num_lines * line_height + 8
        bg_rect = pygame.Rect(x - 4, y - 4, 260, box_height)
        bg_surf = pygame.Surface((bg_rect.width, bg_rect.height), pygame.SRCALPHA)
        bg_surf.fill((0, 0, 0, 180))
        screen.blit(bg_surf, bg_rect.topleft)

        for key, value in info.items():
            if key == "direction_of_path":
                value = f"(x={value[0]:.2f}, y={value[1]:.2f})"
            if key == "distance_to_path":
                value = f"{value:.4f}"
            if isinstance(value, (jax.Array, jnp.ndarray)):
                value = np.array(value)
            if isinstance(value, np.ndarray):
                value = str(value)
            text_surf = font.render(f"{key}: {value}", True, color)
            screen.blit(text_surf, (x, y))
            y += line_height

    def _to_map(self, pos_world):
        h, w = self.map_shape
        map_h = (h - 1) - pos_world[1]
        map_w = pos_world[0]
        return np.array([map_h, map_w], dtype=np.float32)

    def _to_map_batch(self, arr):
        result = np.empty_like(arr)
        if len(arr) == 0:
            return result
        h, w = self.map_shape
        result[:, 0] = (h - 1) - arr[:, 1]
        result[:, 1] = arr[:, 0]
        return result

    def draw(self):
        self.screen.fill(BLACK)

        state = self.state
        obs = self.obs

        path_array = np.array(state.path_array)
        static_obst_map = np.array(state.static_obstacles)
        kin_obst_map = np.array(state.kinematic_obstacles)
        agent_pos_world = np.array(state.agent_pos)
        goal_pos_world = np.array(state.goal_pos)
        forward_dir_world = np.array(state.agent_forward_dir)
        rays_world = np.array(obs.collision_rays)

        path_array_map = self._to_map_batch(path_array)
        static_obst_map = self._to_map_batch(static_obst_map)
        kin_obst_map = self._to_map_batch(kin_obst_map)
        agent_pos_map = self._to_map(agent_pos_world)
        goal_pos_map = self._to_map(goal_pos_world)

        self.draw_path(path_array_map, agent_pos_map)

        for pos in kin_obst_map:
            center_px = self._to_px(pos)
            self.draw_square_with_striped_circle(
                center_px, self.OBSTACLE_SIDE_PX, self.COLLIDER_RADIUS_PX, RED
            )

        for pos in static_obst_map:
            center_px = self._to_px(pos)
            self.draw_square_with_striped_circle(
                center_px, self.OBSTACLE_SIDE_PX, self.COLLIDER_RADIUS_PX, DARK_GRAY
            )

        goal_px = self._to_px(goal_pos_map)
        pygame.draw.circle(self.screen, GREEN, goal_px, self.GOAL_RADIUS_PX)

        agent_px = self._to_px(agent_pos_map)
        self.draw_rays(self.screen, agent_px, rays_world, self.CELL_SIZE)

        pygame.draw.circle(self.screen, BLUE, agent_px, self.AGENT_RADIUS_PX)

        dir_screen = self._map_to_screen_vec(forward_dir_world)
        norm = np.linalg.norm(dir_screen) + 1e-6
        dir_px = (
            int(dir_screen[0] / norm * self.AGENT_RADIUS_PX),
            int(dir_screen[1] / norm * self.AGENT_RADIUS_PX),
        )
        end_pos = (agent_px[0] + dir_px[0], agent_px[1] + dir_px[1])
        pygame.draw.line(self.screen, YELLOW, agent_px, end_pos, 3)

        info_np = {}
        for k, v in self.info.items():
            if isinstance(v, (jax.Array, jnp.ndarray)):
                info_np[k] = np.array(v)
            else:
                info_np[k] = v
        self.draw_info(self.screen, info_np)

        pygame.display.flip()

    def handle_keys(self):
        keys = pygame.key.get_pressed()
        accel = 0.0
        steer = 0.0
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            accel += 1.0
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            accel -= 1.0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            steer += 1.0
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            steer -= 1.0
        return jnp.array([accel, steer], dtype=jnp.float32)

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            if self.eval_mode and self.agent_fn is not None:
                action = self.agent_fn(self.state)
            else:
                action = self.handle_keys()

            self.obs, self.state, _, _, self.info = self.env.step(
                self.key, self.state, action, self.params
            )

            self.draw()
            self.clock.tick(FPS)

        pygame.quit()
