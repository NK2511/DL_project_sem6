"""
cost_map_head.py
----------------
A lightweight CNN that converts raw predicted occupancy probability maps
into smooth traversability cost maps suitable for the path planner.

Why a separate head?
--------------------
The raw occupancy grids are binary predictions.  The planner benefits from:
  • Soft costs (distance-transform-like gradients near obstacles)
  • Multi-frame fusion (aggregate N predicted frames into one cost map)
  • Learned smoothing that accounts for prediction confidence

Input  : [B, T_out, 1, H, W]  — occupancy probabilities (0-1)
Output : [B, 1, H, W]          — cost map (higher = harder to traverse)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CostMapHead(nn.Module):
    """
    Fuses T predicted occupancy frames into a single cost map via a small CNN.

    Parameters
    ----------
    pred_frames  : int   Number of predicted frames (T_out).
    hidden_dim   : int   Intermediate channel width.
    """

    def __init__(self, pred_frames: int = 5, hidden_dim: int = 16):
        super().__init__()
        self.pred_frames = pred_frames

        # Each frame is 1 channel → T_out channels in total after collapsing
        self.net = nn.Sequential(
            nn.Conv2d(pred_frames, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
            nn.Sigmoid(),                             # cost ∈ [0, 1]
        )

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def forward(self, occ_preds: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        occ_preds : Tensor [B, T_out, 1, H, W]  — occupancy probabilities

        Returns
        -------
        cost_map  : Tensor [B, 1, H, W]          — traversability cost [0,1]
        """
        B, T, C, H, W = occ_preds.shape
        assert C == 1 and T == self.pred_frames

        # Collapse channel dim: [B, T, H, W]
        x = occ_preds.squeeze(2)
        cost = self.net(x)                           # [B, 1, H, W]
        return cost

    # ------------------------------------------------------------------
    @staticmethod
    def max_fusion(occ_preds: torch.Tensor) -> torch.Tensor:
        """
        Simple non-learned baseline: take the max occupancy over time.
        Use this to compare against the learned head.
        """
        return occ_preds.squeeze(2).max(dim=1, keepdim=True).values  # [B, 1, H, W]

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "CostMapHead":
        return cls(pred_frames=cfg["model"]["pred_frames"])
