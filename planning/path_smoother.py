"""
path_smoother.py
----------------
Smooths a raw discrete waypoint path returned by the A* planner into a
continuous trajectory using cubic spline interpolation.

Returns a denser set of waypoints at a configurable resolution so the
downstream controller or evaluator can follow a smooth trajectory.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import List, Optional, Tuple


Cell = Tuple[int, int]


class PathSmoother:
    """
    Fits a cubic spline through a list of (row, col) waypoints and
    resamples it at a given density.

    Parameters
    ----------
    points_per_segment : int
        How many interpolated points to insert between each pair of
        original waypoints.  Higher = smoother but denser output.
    """

    def __init__(self, points_per_segment: int = 5):
        self.points_per_segment = points_per_segment

    # ------------------------------------------------------------------
    def smooth(self, path: Optional[List[Cell]]) -> Optional[np.ndarray]:
        """
        Parameters
        ----------
        path : list of (row, col) tuples or None

        Returns
        -------
        smooth_path : np.ndarray [N, 2]  — densified (row, col) waypoints,
                      or None if path is None or too short.
        """
        if path is None or len(path) < 2:
            return np.array(path) if path else None

        arr = np.array(path, dtype=float)   # [K, 2]
        K   = len(arr)

        # Arc-length parameterisation for better spline behaviour
        diffs = np.diff(arr, axis=0)
        seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
        t = np.concatenate([[0.0], np.cumsum(seg_lengths)])

        # Total number of output points
        n_out = (K - 1) * self.points_per_segment + 1
        t_dense = np.linspace(t[0], t[-1], n_out)

        # Fit separate spline per dimension
        cs_row = CubicSpline(t, arr[:, 0])
        cs_col = CubicSpline(t, arr[:, 1])

        rows = cs_row(t_dense)
        cols = cs_col(t_dense)

        return np.stack([rows, cols], axis=1)   # [n_out, 2]

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "PathSmoother":
        smoother_type = cfg["planning"].get("smoother", "spline")
        if smoother_type == "none":
            return cls(points_per_segment=1)
        return cls()
