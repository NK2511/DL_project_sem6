"""
env_simulator.py
----------------
A 2-D grid-world simulator that produces sequences of binary occupancy
grids with dynamic (moving) obstacles.

Usage
-----
    env = GridEnvironment(cfg)
    frames = env.rollout(episode_length=50)  # list of np arrays [H, W]
"""

import numpy as np
from typing import List, Tuple, Literal


MotionPattern = Literal["linear", "sinusoidal", "random_walk"]


# ──────────────────────────────────────────────
#  Obstacle
# ──────────────────────────────────────────────

class Obstacle:
    """A single circular dynamic obstacle with a configurable motion pattern."""

    def __init__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        radius: int,
        grid_h: int,
        grid_w: int,
        pattern: MotionPattern = "linear",
        rng: np.random.Generator = None,
    ):
        self.pos = position.astype(float)   # [row, col]
        self.vel = velocity.astype(float)   # [drow, dcol]
        self.radius = radius
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.pattern = pattern
        self.rng = rng or np.random.default_rng()
        self._t = 0                          # internal time counter

    # ------------------------------------------------------------------
    def step(self) -> None:
        """Advance obstacle by one timestep using its motion pattern."""
        self._t += 1

        if self.pattern == "linear":
            self.pos += self.vel

        elif self.pattern == "sinusoidal":
            # Primary velocity + sinusoidal lateral wobble
            perp = np.array([-self.vel[1], self.vel[0]])  # 90° rotation
            self.pos += self.vel + perp * 0.5 * np.sin(self._t * 0.3)

        elif self.pattern == "random_walk":
            noise = self.rng.uniform(-0.5, 0.5, size=2)
            self.vel = np.clip(self.vel + noise, -2, 2)
            self.pos += self.vel

        # Bounce off walls
        for dim, size in enumerate([self.grid_h, self.grid_w]):
            if self.pos[dim] < self.radius or self.pos[dim] > size - self.radius:
                self.vel[dim] *= -1
                self.pos[dim] = np.clip(self.pos[dim], self.radius, size - self.radius)

    # ------------------------------------------------------------------
    def render(self, grid: np.ndarray) -> None:
        """Paint this obstacle onto a grid in-place."""
        r, c = int(round(self.pos[0])), int(round(self.pos[1]))
        rr_min = max(0, r - self.radius)
        rr_max = min(self.grid_h, r + self.radius + 1)
        cc_min = max(0, c - self.radius)
        cc_max = min(self.grid_w, c + self.radius + 1)

        for rr in range(rr_min, rr_max):
            for cc in range(cc_min, cc_max):
                if (rr - r) ** 2 + (cc - c) ** 2 <= self.radius ** 2:
                    grid[rr, cc] = 1.0


# ──────────────────────────────────────────────
#  GridEnvironment
# ──────────────────────────────────────────────

class GridEnvironment:
    """
    Simulates a 2-D occupancy grid with dynamic obstacles.

    Parameters
    ----------
    cfg : dict   Full config loaded from config.yaml (env section).
    seed : int   Random seed for reproducibility.
    """

    def __init__(self, cfg: dict, seed: int = 42):
        env_cfg = cfg["environment"]
        self.grid_h        = env_cfg["grid_h"]
        self.grid_w        = env_cfg["grid_w"]
        self.num_obstacles = env_cfg["num_obstacles"]
        self.obs_radius    = env_cfg["obstacle_radius"]
        self.obs_speed     = env_cfg["obstacle_speed"]
        self.patterns      = env_cfg["motion_patterns"]
        self.rng           = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        """Randomly place all obstacles and return the first frame."""
        self.obstacles: List[Obstacle] = []

        for _ in range(self.num_obstacles):
            pos = self.rng.uniform(
                [self.obs_radius, self.obs_radius],
                [self.grid_h - self.obs_radius, self.grid_w - self.obs_radius],
            )
            angle = self.rng.uniform(0, 2 * np.pi)
            speed = self.rng.uniform(0.5, self.obs_speed)
            vel   = speed * np.array([np.sin(angle), np.cos(angle)])
            pat   = self.rng.choice(self.patterns)

            self.obstacles.append(
                Obstacle(pos, vel, self.obs_radius, self.grid_h, self.grid_w, pat, self.rng)
            )

        return self._render_frame()

    # ------------------------------------------------------------------
    def step(self) -> np.ndarray:
        """Advance all obstacles and return the new occupancy grid."""
        for obs in self.obstacles:
            obs.step()
        return self._render_frame()

    # ------------------------------------------------------------------
    def rollout(self, episode_length: int) -> List[np.ndarray]:
        """
        Run a full episode.

        Returns
        -------
        frames : list of np.ndarray, shape (H, W), dtype float32
            One binary occupancy grid per timestep.
        """
        frames = [self.reset()]
        for _ in range(episode_length - 1):
            frames.append(self.step())
        return frames

    # ------------------------------------------------------------------
    def _render_frame(self) -> np.ndarray:
        grid = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        for obs in self.obstacles:
            obs.render(grid)
        return grid

    # ------------------------------------------------------------------
    def get_free_positions(self, frame: np.ndarray) -> List[Tuple[int, int]]:
        """Return a list of (row, col) cells that are currently obstacle-free."""
        rows, cols = np.where(frame == 0)
        return list(zip(rows.tolist(), cols.tolist()))
