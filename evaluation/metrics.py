"""
metrics.py
----------
Metrics for two sub-problems:

1. Occupancy prediction quality
   - IoU (Intersection over Union) per timestep
   - F1 score per timestep

2. Path quality (evaluated against the ground-truth future environment)
   - Success Rate  — did the agent reach the goal without collision?
   - Path Length   — total Euclidean distance of the planned path
   - ADE           — Average Displacement Error (pred vs oracle path)
   - FDE           — Final Displacement Error
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ──────────────────────────────────────────────
#  Prediction metrics
# ──────────────────────────────────────────────

def compute_prediction_metrics(
    probs:   torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Parameters
    ----------
    probs   : Tensor [B, T, 1, H, W]   — predicted occupancy probabilities
    targets : Tensor [B, T, 1, H, W]   — binary ground truth
    threshold : float                   — binarisation threshold

    Returns
    -------
    dict with keys: 'iou_mean', 'f1_mean', and per-timestep 'iou_t{i}', 'f1_t{i}'
    """
    preds = (probs >= threshold).float()

    T = probs.shape[1]
    metrics = {}
    ious, f1s = [], []

    for t in range(T):
        p = preds[:, t].reshape(-1).cpu()
        g = targets[:, t].reshape(-1).float().cpu()

        tp = (p * g).sum().item()
        fp = (p * (1 - g)).sum().item()
        fn = ((1 - p) * g).sum().item()

        iou = tp / (tp + fp + fn + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)

        metrics[f"iou_t{t}"] = iou
        metrics[f"f1_t{t}"]  = f1
        ious.append(iou)
        f1s.append(f1)

    metrics["iou_mean"] = float(np.mean(ious))
    metrics["f1_mean"]  = float(np.mean(f1s))
    return metrics


# ──────────────────────────────────────────────
#  Path metrics
# ──────────────────────────────────────────────

def _path_length(path: np.ndarray) -> float:
    """Cumulative Euclidean distance along a [N, 2] path."""
    diffs = np.diff(path, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def _check_collision(
    path: np.ndarray,
    future_grids: np.ndarray,   # [T, H, W]
    grid_h: int,
    grid_w: int,
) -> bool:
    """
    Returns True if any path point falls in an occupied cell in
    the corresponding future grid frame.
    """
    T = future_grids.shape[0]
    n_pts = len(path)
    step = max(1, n_pts // T)

    for i, (r, c) in enumerate(path):
        t = min(i // step, T - 1)
        ri, ci = int(round(r)), int(round(c))
        ri = np.clip(ri, 0, grid_h - 1)
        ci = np.clip(ci, 0, grid_w - 1)
        if future_grids[t, ri, ci] > 0.5:
            return True
    return False


def compute_path_metrics(
    planned_paths:    List[Optional[np.ndarray]],   # each [N, 2] or None
    oracle_paths:     List[Optional[np.ndarray]],   # each [M, 2] or None
    future_grids:     List[np.ndarray],             # each [T, H, W]
    goals:            List[Tuple[int, int]],
    grid_h:           int,
    grid_w:           int,
    success_radius:   float = 3.0,
) -> Dict[str, float]:
    """
    Parameters
    ----------
    planned_paths : predicted planner paths (may be None if no path found)
    oracle_paths  : optimal paths computed on ground-truth maps
    future_grids  : actual future occupancy grids (used for collision check)
    goals         : (row, col) goal positions
    success_radius: max distance from goal to count as success

    Returns
    -------
    dict with keys: success_rate, path_length_mean, ade, fde
    """
    successes, lengths, ades, fdes = [], [], [], []

    for planned, oracle, grids, goal in zip(planned_paths, oracle_paths, future_grids, goals):
        if planned is None:
            successes.append(0.0)
            continue

        # Success: reached goal without collision
        endpoint = planned[-1]
        dist_to_goal = np.hypot(endpoint[0] - goal[0], endpoint[1] - goal[1])
        collision    = _check_collision(planned, grids, grid_h, grid_w)
        successes.append(float(dist_to_goal <= success_radius and not collision))

        lengths.append(_path_length(planned))

        # ADE / FDE — only if oracle path available
        if oracle is not None and len(oracle) > 1 and len(planned) > 1:
            # Resample oracle to same length as planned
            t_oracle  = np.linspace(0, 1, len(oracle))
            t_planned = np.linspace(0, 1, len(planned))
            oracle_r  = np.interp(t_planned, t_oracle, oracle[:, 0])
            oracle_c  = np.interp(t_planned, t_oracle, oracle[:, 1])
            dists = np.hypot(planned[:, 0] - oracle_r, planned[:, 1] - oracle_c)
            ades.append(float(dists.mean()))
            fdes.append(float(dists[-1]))

    metrics = {
        "success_rate":      float(np.mean(successes)) if successes else 0.0,
        "path_length_mean":  float(np.mean(lengths))   if lengths   else 0.0,
        "ade":               float(np.mean(ades))       if ades      else float("nan"),
        "fde":               float(np.mean(fdes))       if fdes      else float("nan"),
    }
    return metrics
