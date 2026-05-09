"""
losses.py
---------
Combined loss for occupancy grid prediction:

    L = w_bce  * BCE(logits, targets)
      + w_focal * FocalLoss(logits, targets)
      + w_ssim  * (1 - SSIM(probs, targets))

BCE handles pixel-level accuracy.
Focal loss down-weights easy negatives (most cells are empty).
SSIM penalises structural / spatial dissimilarity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
#  Focal Loss
# ──────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Binary focal loss.

    FL(p) = -α (1-p)^γ log(p)

    Parameters
    ----------
    alpha : float   Weighting factor for the positive class.
    gamma : float   Focusing parameter (higher → more focus on hard examples).
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce  = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t  = torch.exp(-bce)
        loss = self.alpha * (1 - p_t) ** self.gamma * bce
        return loss.mean()


# ──────────────────────────────────────────────
#  SSIM Loss helper
# ──────────────────────────────────────────────

def _ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """
    Compute mean SSIM between pred and target.

    Both inputs: [B, 1, H, W], values in [0, 1].
    Returns a scalar.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    # Gaussian window
    sigma  = 1.5
    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device)
    coords -= window_size // 2
    gauss  = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss /= gauss.sum()
    kernel = gauss.outer(gauss).unsqueeze(0).unsqueeze(0)  # [1, 1, W, W]

    pad = window_size // 2
    mu1  = F.conv2d(pred,   kernel, padding=pad)
    mu2  = F.conv2d(target, kernel, padding=pad)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12   = mu1 * mu2

    sig1_sq = F.conv2d(pred   ** 2, kernel, padding=pad) - mu1_sq
    sig2_sq = F.conv2d(target ** 2, kernel, padding=pad) - mu2_sq
    sig12   = F.conv2d(pred * target, kernel, padding=pad) - mu12

    ssim_map = ((2 * mu12 + C1) * (2 * sig12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2))
    return ssim_map.mean()


# ──────────────────────────────────────────────
#  Combined Loss
# ──────────────────────────────────────────────

class OccupancyLoss(nn.Module):
    """
    Weighted combination of BCE, Focal, and SSIM losses.

    Parameters
    ----------
    bce_weight   : float
    focal_weight : float
    ssim_weight  : float
    """

    def __init__(
        self,
        bce_weight:   float = 1.0,
        focal_weight: float = 0.5,
        ssim_weight:  float = 0.2,
    ):
        super().__init__()
        self.bce_weight   = bce_weight
        self.focal_weight = focal_weight
        self.ssim_weight  = ssim_weight
        self.focal        = FocalLoss()

    # ------------------------------------------------------------------
    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Parameters
        ----------
        logits  : Tensor [B, T_out, 1, H, W]   — raw model output
        targets : Tensor [B, T_out, 1, H, W]   — binary ground truth

        Returns
        -------
        total_loss : scalar Tensor
        components : dict with keys 'bce', 'focal', 'ssim'
        """
        B, T, C, H, W = logits.shape

        # Flatten time into batch for loss computation
        logits_flat  = logits.reshape(B * T, C, H, W)
        targets_flat = targets.reshape(B * T, C, H, W)
        probs_flat   = torch.sigmoid(logits_flat)

        bce_loss   = F.binary_cross_entropy_with_logits(logits_flat, targets_flat)
        focal_loss = self.focal(logits_flat, targets_flat)
        ssim_loss  = 1.0 - _ssim(probs_flat, targets_flat)

        total = (
            self.bce_weight   * bce_loss
          + self.focal_weight * focal_loss
          + self.ssim_weight  * ssim_loss
        )

        return total, {
            "bce":   bce_loss.item(),
            "focal": focal_loss.item(),
            "ssim":  ssim_loss.item(),
        }

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "OccupancyLoss":
        loss_cfg = cfg["training"]["loss"]
        return cls(
            bce_weight   = loss_cfg.get("bce_weight",   1.0),
            focal_weight = loss_cfg.get("focal_weight", 0.5),
            ssim_weight  = loss_cfg.get("ssim_weight",  0.2),
        )
