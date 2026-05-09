"""
evaluate.py
-----------
Loads a trained checkpoint and runs the full pipeline end-to-end:

    1. Load test data (sequences of occupancy grids)
    2. Run OccupancyPredictor → predicted future grids
    3. Run CostMapHead → traversability cost maps
    4. Run UncertaintyFilter (MC Dropout)
    5. Run AStarPlanner + PathSmoother
    6. Compute prediction + path metrics
    7. Save visualisations

Usage
-----
    python -m evaluation.evaluate --config config.yaml
    python -m evaluation.evaluate --config config.yaml --ckpt checkpoints/best_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from data import get_dataloaders
from models import OccupancyPredictor, CostMapHead
from planning import AStarPlanner, PathSmoother, UncertaintyFilter
from evaluation.metrics import compute_prediction_metrics, compute_path_metrics
from evaluation.visualizer import Visualizer


def evaluate_pipeline(cfg: dict, ckpt_path: str, device: torch.device) -> dict:
    """Run full evaluation; return a dict of all metrics."""

    # ── Load data ─────────────────────────────────────────────────────
    _, _, test_loader = get_dataloaders(cfg)

    # ── Load model ────────────────────────────────────────────────────
    predictor = OccupancyPredictor.from_config(cfg).to(device)
    state     = torch.load(ckpt_path, map_location=device)
    # Support both full checkpoint dicts and bare state dicts
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    predictor.load_state_dict(state)
    predictor.eval()

    cost_head  = CostMapHead.from_config(cfg).to(device)
    unc_filter = UncertaintyFilter.from_config(cfg, predictor, cost_head)
    planner    = AStarPlanner.from_config(cfg)
    smoother   = PathSmoother.from_config(cfg)
    viz        = Visualizer(out_dir="outputs/eval/")

    ev_cfg   = cfg["evaluation"]
    plan_cfg = cfg["planning"]

    goal_pos   = tuple(plan_cfg["goal_position"])
    grid_h     = cfg["environment"]["grid_h"]
    grid_w     = cfg["environment"]["grid_w"]

    all_pred_metrics = []
    planned_paths, oracle_paths, future_grids_list, goals_list = [], [], [], []

    # ── Batch loop ────────────────────────────────────────────────────
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs  = inputs.to(device)    # [B, T_in, 1, H, W]
            targets = targets.to(device)

            logits = predictor(inputs)     # [B, T_out, 1, H, W]
            probs  = torch.sigmoid(logits)

            # Prediction metrics (batched)
            pm = compute_prediction_metrics(probs, targets, threshold=ev_cfg.get("iou_threshold", 0.5))
            all_pred_metrics.append(pm)

            # Plan one path per sample in batch
            B = inputs.shape[0]
            for i in range(B):
                x_single = inputs[i:i+1]          # [1, T_in, 1, H, W]
                cost_map, uncertainty = unc_filter.get_cost_map(x_single)

                start_candidates = list(zip(*np.where(cost_map < plan_cfg["safety_margin"])))
                if not start_candidates:
                    planned_paths.append(None)
                    oracle_paths.append(None)
                    future_grids_list.append(targets[i].squeeze(1).cpu().numpy())
                    goals_list.append(goal_pos)
                    continue

                start = start_candidates[0]         # top-left free cell as default start
                path  = planner.plan(cost_map, start, goal_pos)
                smooth_path = smoother.smooth(path)

                planned_paths.append(smooth_path)
                oracle_paths.append(None)           # oracle can be computed offline
                future_grids_list.append(targets[i].squeeze(1).cpu().numpy())
                goals_list.append(goal_pos)

            # Visualise first batch
            if batch_idx == 0:
                inp_np  = inputs[0].squeeze(1).cpu().numpy()
                tgt_np  = targets[0].squeeze(1).cpu().numpy()
                pred_np = probs[0].squeeze(1).cpu().numpy()
                viz.plot_prediction_comparison(inp_np, tgt_np, pred_np)
                if planned_paths and planned_paths[-1] is not None:
                    start_v = planned_paths[-1][0].astype(int)
                    viz.plot_cost_map_with_path(
                        cost_map,
                        planned_paths[-1],
                        tuple(start_v),
                        goal_pos,
                        uncertainty,
                    )

    # ── Aggregate prediction metrics ──────────────────────────────────
    agg_pred = {}
    for key in all_pred_metrics[0]:
        agg_pred[key] = float(np.mean([m[key] for m in all_pred_metrics]))

    # ── Path metrics ──────────────────────────────────────────────────
    path_metrics = compute_path_metrics(
        planned_paths   = planned_paths,
        oracle_paths    = oracle_paths,
        future_grids    = future_grids_list,
        goals           = goals_list,
        grid_h          = grid_h,
        grid_w          = grid_w,
        success_radius  = ev_cfg.get("success_radius", 3),
    )

    all_metrics = {**agg_pred, **path_metrics}

    # ── Print summary ─────────────────────────────────────────────────
    print("\n── Evaluation Results ─────────────────────────")
    for k, v in sorted(all_metrics.items()):
        if "mean" in k or k in ("success_rate", "ade", "fde", "path_length_mean"):
            print(f"  {k:<25} {v:.4f}")
    print("────────────────────────────────────────────────\n")

    return all_metrics


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--ckpt",   default=None,
                        help="Override checkpoint path from config")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt_path = args.ckpt or cfg["evaluation"]["checkpoint_path"]

    device_str = args.device or cfg.get("device", "cpu")
    if device_str == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    evaluate_pipeline(cfg, ckpt_path, device)
