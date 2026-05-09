"""
uncertainty_filter.py
---------------------
Estimates prediction uncertainty via Monte Carlo Dropout:
run N stochastic forward passes through the model (with dropout ON),
compute the variance across passes, and inflate the cost map in regions
where the model is uncertain.

This makes the planner conservative — it avoids zones the model is
unsure about, even if the mean prediction says they're obstacle-free.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class UncertaintyFilter:
    """
    Wraps an OccupancyPredictor and a CostMapHead to produce an
    uncertainty-aware cost map.

    Parameters
    ----------
    predictor    : nn.Module   OccupancyPredictor (must have Dropout layers).
    cost_head    : nn.Module   CostMapHead.
    mc_samples   : int         Number of MC Dropout forward passes.
    inflate      : bool        Whether to add variance to the cost map.
    """

    def __init__(
        self,
        predictor:  nn.Module,
        cost_head:  nn.Module,
        mc_samples: int  = 10,
        inflate:    bool = True,
    ):
        self.predictor  = predictor
        self.cost_head  = cost_head
        self.mc_samples = mc_samples
        self.inflate    = inflate

    # ------------------------------------------------------------------
    def _enable_dropout(self) -> None:
        """Set model to train mode only for Dropout layers."""
        self.predictor.eval()
        for m in self.predictor.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def get_cost_map(
        self,
        x: torch.Tensor,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Produce a mean cost map and an uncertainty map.

        Parameters
        ----------
        x : Tensor [1, T_in, 1, H, W]   — single input sequence (batch=1)

        Returns
        -------
        cost_map    : np.ndarray [H, W]   — mean cost inflated by variance
        uncertainty : np.ndarray [H, W]   — raw variance across MC samples
        """
        self._enable_dropout()

        occ_samples = []
        for _ in range(self.mc_samples):
            occ_pred = self.predictor(x)          # [1, T_out, 1, H, W]
            occ_samples.append(torch.sigmoid(occ_pred))

        # Stack: [mc_samples, 1, T_out, 1, H, W]
        stacked = torch.stack(occ_samples, dim=0)

        mean_occ = stacked.mean(dim=0)            # [1, T_out, 1, H, W]
        var_occ  = stacked.var(dim=0)             # [1, T_out, 1, H, W]

        # Cost map from mean predictions
        mean_cost = self.cost_head(mean_occ)      # [1, 1, H, W]

        # Uncertainty: average variance over time and channel dims
        uncertainty = var_occ.squeeze(0).mean(dim=(0, 1))   # [H, W]

        if self.inflate:
            # Inflate cost by normalised uncertainty (capped at 0.5 extra)
            u_norm    = uncertainty / (uncertainty.max().clamp(min=1e-6))
            inflation = 0.5 * u_norm
            cost_map  = (mean_cost.squeeze() + inflation).clamp(0, 1)
        else:
            cost_map = mean_cost.squeeze()

        return cost_map.cpu().numpy(), uncertainty.cpu().numpy()

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict, predictor: nn.Module, cost_head: nn.Module):
        p = cfg["planning"]
        return cls(
            predictor  = predictor,
            cost_head  = cost_head,
            mc_samples = p.get("mc_samples", 10),
            inflate    = p.get("uncertainty_inflate", True),
        )
