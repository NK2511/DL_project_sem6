"""
occupancy_predictor.py
-----------------------
Multi-layer ConvLSTM encoder that predicts N future occupancy grids
from a sequence of T past grids.

Architecture
------------
    Input  [B, T_in, 1, H, W]
       ↓  ConvLSTM layer 1  (hidden_channels[0])
       ↓  ConvLSTM layer 2  (hidden_channels[1])
       ↓  ...
       ↓  Final hidden state  [B, hidden_channels[-1], H, W]
       ↓  Autoregressive decoder: predict one frame at a time
    Output [B, T_out, 1, H, W]  — logits (apply sigmoid for probabilities)
"""

import torch
import torch.nn as nn
from typing import List, Tuple

from .convlstm_cell import ConvLSTMCell


class OccupancyPredictor(nn.Module):
    """
    Stacked ConvLSTM predictor.

    Parameters
    ----------
    in_channels      : int         Input channels (1 for binary grids).
    hidden_channels  : List[int]   Hidden dim for each ConvLSTM layer.
    kernel_size      : int         Convolution kernel size.
    pred_frames      : int         Number of future frames to predict.
    dropout_rate     : float       Dropout applied after each layer (MC Dropout).
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: List[int] = [32, 64, 64],
        kernel_size: int = 3,
        pred_frames: int = 5,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.pred_frames = pred_frames
        self.num_layers  = len(hidden_channels)

        # Build one ConvLSTM cell per layer
        cells = []
        for i, hc in enumerate(hidden_channels):
            ic = in_channels if i == 0 else hidden_channels[i - 1]
            cells.append(ConvLSTMCell(ic, hc, kernel_size))
        self.cells = nn.ModuleList(cells)

        # Dropout for MC Dropout uncertainty estimation
        self.dropout = nn.Dropout2d(p=dropout_rate)

        # 1×1 conv to project last hidden state → 1 channel per prediction step
        self.output_conv = nn.Conv2d(hidden_channels[-1], 1, kernel_size=1)

        self._init_output_conv()

    # ------------------------------------------------------------------
    def _init_output_conv(self) -> None:
        nn.init.xavier_uniform_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    # ------------------------------------------------------------------
    def _encode(
        self,
        x: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Run all input frames through the stacked ConvLSTM encoder.

        Parameters
        ----------
        x : Tensor [B, T_in, 1, H, W]

        Returns
        -------
        states : list of (h, c) tuples, one per layer
        """
        B, T, C, H, W = x.shape

        # Initialise states for each layer
        states = [cell.init_hidden(B, H, W, x.device) for cell in self.cells]

        for t in range(T):
            frame = x[:, t]                          # [B, 1, H, W]

            for i, cell in enumerate(self.cells):
                h, c = states[i]
                h, c = cell(frame, (h, c))
                h = self.dropout(h)
                states[i] = (h, c)
                frame = h                            # pass h to next layer

        return states

    # ------------------------------------------------------------------
    def _decode_step(
        self,
        x: torch.Tensor,
        states: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Predict one frame autoregressively.

        Parameters
        ----------
        x      : Tensor [B, 1, H, W]   — current input to decoder
        states : list of (h, c) tuples

        Returns
        -------
        logit  : Tensor [B, 1, H, W]
        states : updated list of (h, c) tuples
        """
        frame = x
        for i, cell in enumerate(self.cells):
            h, c = states[i]
            h, c = cell(frame, (h, c))
            h = self.dropout(h)
            states[i] = (h, c)
            frame = h

        logit = self.output_conv(frame)              # [B, 1, H, W]
        return logit, states

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor [B, T_in, 1, H, W]   — input occupancy sequence

        Returns
        -------
        preds : Tensor [B, T_out, 1, H, W]   — predicted logits
                Apply torch.sigmoid() to get occupancy probabilities.
        """
        states = self._encode(x)

        # Start decoding from the last observed frame
        dec_input = x[:, -1]                        # [B, 1, H, W]
        predictions = []

        for _ in range(self.pred_frames):
            logit, states = self._decode_step(dec_input, states)
            predictions.append(logit)
            # Feed predicted probability as next input (scheduled sampling ready)
            dec_input = torch.sigmoid(logit).detach()

        return torch.stack(predictions, dim=1)       # [B, T_out, 1, H, W]

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "OccupancyPredictor":
        m = cfg["model"]
        return cls(
            in_channels     = m["in_channels"],
            hidden_channels = m["hidden_channels"],
            kernel_size     = m["kernel_size"],
            pred_frames     = m["pred_frames"],
            dropout_rate    = m["dropout_rate"],
        )
