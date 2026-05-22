"""
convlstm_cell.py
----------------
A single ConvLSTM cell.

Unlike a vanilla LSTM which operates on 1-D vectors, ConvLSTM replaces
all the matrix multiplications with convolutions so that spatial structure
is preserved through the recurrence.

Gate equations
--------------
    i = σ(W_xi * X + W_hi * H + b_i)   — input gate
    f = σ(W_xf * X + W_hf * H + b_f)   — forget gate
    g = tanh(W_xg * X + W_hg * H + b_g)— cell gate
    o = σ(W_xo * X + W_ho * H + b_o)   — output gate
    C = f ⊙ C_prev + i ⊙ g
    H = o ⊙ tanh(C)

where * denotes a 2-D convolution and ⊙ element-wise multiplication.
"""

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """
    Single ConvLSTM cell.

    Parameters
    ----------
    in_channels  : int   Number of input channels (e.g. 1 for binary grid).
    hidden_channels : int  Number of hidden (state) channels.
    kernel_size  : int   Convolution kernel size (padding keeps spatial dims).
    bias         : bool  Whether to use bias in convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        # Fuse all four gates into one conv for efficiency (4× output channels)
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
            # Initialise forget-gate bias to 1 for stable gradients
            hc = self.hidden_channels
            self.conv.bias.data[hc : 2 * hc].fill_(1.0)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x     : Tensor [B, in_channels, H, W]
        state : (h, c) each [B, hidden_channels, H, W], or None

        Returns
        -------
        h_new, c_new : Tensor [B, hidden_channels, H, W]
        """
        B, _, H, W = x.shape

        if state is None:
            h = x.new_zeros(B, self.hidden_channels, H, W)
            c = x.new_zeros(B, self.hidden_channels, H, W)
        else:
            h, c = state

        combined = torch.cat([x, h], dim=1)          # [B, in+hid, H, W]
        gates    = self.conv(combined)                # [B, 4*hid, H, W]

        hc = self.hidden_channels
        i = torch.sigmoid(gates[:, 0*hc : 1*hc])
        f = torch.sigmoid(gates[:, 1*hc : 2*hc])
        g = torch.tanh(   gates[:, 2*hc : 3*hc])
        o = torch.sigmoid(gates[:, 3*hc : 4*hc])

        ##########
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        ##########

        return h_new, c_new

    # ------------------------------------------------------------------
    def init_hidden(self, batch_size: int, h: int, w: int, device: torch.device):
        """Convenience: return zero (h, c) state."""
        zeros = torch.zeros(batch_size, self.hidden_channels, h, w, device=device)
        return zeros, zeros.clone()
