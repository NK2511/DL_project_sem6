"""
astar_planner.py
----------------
A* path planner that operates on a continuous cost map (output of
CostMapHead).  Cells with cost above `safety_margin` are treated as
impassable obstacles.

The heuristic is Euclidean or Manhattan distance to the goal — both
are admissible.
"""

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np


# ──────────────────────────────────────────────
#  Type aliases
# ──────────────────────────────────────────────

Cell      = Tuple[int, int]       # (row, col)
Path      = List[Cell]


# ──────────────────────────────────────────────
#  AStarPlanner
# ──────────────────────────────────────────────

class AStarPlanner:
    """
    Grid-based A* planner.

    Parameters
    ----------
    safety_margin : float   Cells with cost > safety_margin are walls.
    heuristic     : str     'euclidean' or 'manhattan'.
    """

    def __init__(self, safety_margin: float = 0.3, heuristic: str = "euclidean"):
        self.safety_margin = safety_margin
        self.heuristic     = heuristic

    # ------------------------------------------------------------------
    def plan(
        self,
        cost_map: np.ndarray,
        start: Cell,
        goal: Cell,
    ) -> Optional[Path]:
        """
        Find the lowest-cost path from `start` to `goal` on `cost_map`.

        Parameters
        ----------
        cost_map : np.ndarray [H, W]   Values in [0, 1]; higher = costlier.
        start    : (row, col)
        goal     : (row, col)

        Returns
        -------
        path : List of (row, col) cells from start to goal, or None if
               no path exists.
        """
        H, W = cost_map.shape

        def h(cell: Cell) -> float:
            dr = goal[0] - cell[0]
            dc = goal[1] - cell[1]
            if self.heuristic == "manhattan":
                return abs(dr) + abs(dc)
            return math.sqrt(dr * dr + dc * dc)

        def neighbors(cell: Cell):
            r, c = cell
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    if cost_map[nr, nc] <= self.safety_margin:
                        # Diagonal moves cost √2 more
                        move_cost = 1.414 if abs(dr) + abs(dc) == 2 else 1.0
                        yield (nr, nc), move_cost * (1.0 + cost_map[nr, nc])

        # Priority queue: (f_score, g_score, cell)
        open_heap = [(h(start), 0.0, start)]
        came_from = {}
        g_score   = {start: 0.0}

        while open_heap:
            _, g, current = heapq.heappop(open_heap)

            if current == goal:
                return self._reconstruct(came_from, current)

            if g > g_score.get(current, float("inf")):
                continue   # stale entry

            for nb, edge_cost in neighbors(current):
                tentative_g = g + edge_cost
                if tentative_g < g_score.get(nb, float("inf")):
                    g_score[nb]  = tentative_g
                    f            = tentative_g + h(nb)
                    came_from[nb] = current
                    heapq.heappush(open_heap, (f, tentative_g, nb))

        return None   # no path found

    # ------------------------------------------------------------------
    @staticmethod
    def _reconstruct(came_from: dict, current: Cell) -> Path:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return list(reversed(path))

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "AStarPlanner":
        p = cfg["planning"]
        return cls(
            safety_margin = p["safety_margin"],
            heuristic     = p["heuristic"],
        )
