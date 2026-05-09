"""
visualizer.py
-------------
Rendering utilities for:
  • Side-by-side ground-truth vs predicted occupancy grids
  • Planned path overlaid on the cost map
  • Uncertainty heatmap
  • Episode animation (save to GIF or MP4)
"""

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


Cell = Tuple[int, int]


class Visualizer:
    """
    Parameters
    ----------
    out_dir : str   Directory where images / animations are saved.
    """

    def __init__(self, out_dir: str = "outputs/"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def plot_prediction_comparison(
        self,
        inputs:   np.ndarray,   # [T_in, H, W]
        targets:  np.ndarray,   # [T_out, H, W]
        preds:    np.ndarray,   # [T_out, H, W]
        filename: str = "prediction_comparison.png",
    ) -> None:
        """Plot a grid of input frames, GT frames, and predicted frames."""
        T_in  = inputs.shape[0]
        T_out = targets.shape[0]
        cols  = max(T_in, T_out)

        fig, axes = plt.subplots(3, cols, figsize=(2.5 * cols, 7))
        fig.suptitle("Occupancy Prediction — Input | GT | Predicted", fontsize=12)

        for t in range(cols):
            # Row 0: inputs
            ax = axes[0, t]
            if t < T_in:
                ax.imshow(inputs[t], cmap="binary", vmin=0, vmax=1)
                ax.set_title(f"Input t-{T_in-t}", fontsize=8)
            ax.axis("off")

            # Row 1: ground-truth future
            ax = axes[1, t]
            if t < T_out:
                ax.imshow(targets[t], cmap="binary", vmin=0, vmax=1)
                ax.set_title(f"GT t+{t+1}", fontsize=8)
            ax.axis("off")

            # Row 2: predicted future
            ax = axes[2, t]
            if t < T_out:
                ax.imshow(preds[t], cmap="Blues", vmin=0, vmax=1)
                ax.set_title(f"Pred t+{t+1}", fontsize=8)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(self.out_dir / filename, dpi=120, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------
    def plot_cost_map_with_path(
        self,
        cost_map:    np.ndarray,            # [H, W]
        path:        Optional[np.ndarray],  # [N, 2] or None
        start:       Cell,
        goal:        Cell,
        uncertainty: Optional[np.ndarray] = None,  # [H, W]
        filename:    str = "cost_map_path.png",
    ) -> None:
        """Overlay the planned path and uncertainty on the cost map."""
        ncols = 2 if uncertainty is not None else 1
        fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
        if ncols == 1:
            axes = [axes]

        # Cost map + path
        ax = axes[0]
        ax.imshow(cost_map, cmap="RdYlGn_r", vmin=0, vmax=1)
        ax.set_title("Cost map + planned path")

        if path is not None:
            ax.plot(path[:, 1], path[:, 0], "b-", linewidth=1.5, label="Path")
            ax.plot(path[0,  1], path[0,  0], "go", markersize=8, label="Start")
            ax.plot(path[-1, 1], path[-1, 0], "r*", markersize=10, label="Goal")

        ax.plot(start[1], start[0], "go", markersize=8)
        ax.plot(goal[1],  goal[0],  "r*", markersize=10)
        ax.legend(loc="upper right", fontsize=7)
        ax.axis("off")

        # Uncertainty
        if uncertainty is not None:
            ax2 = axes[1]
            im = ax2.imshow(uncertainty, cmap="hot", vmin=0)
            ax2.set_title("Prediction uncertainty (variance)")
            ax2.axis("off")
            plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(self.out_dir / filename, dpi=120, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------
    def animate_episode(
        self,
        frames:    List[np.ndarray],   # list of [H, W]
        paths:     Optional[List],     # list of paths per frame (or None)
        filename:  str = "episode.gif",
    ) -> None:
        """
        Save an animated GIF of the episode with optional path overlays.
        Requires matplotlib + Pillow.
        """
        from matplotlib.animation import FuncAnimation, PillowWriter

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.axis("off")
        im = ax.imshow(frames[0], cmap="binary", vmin=0, vmax=1, animated=True)
        path_line, = ax.plot([], [], "b-", linewidth=1.5)

        def update(t):
            im.set_data(frames[t])
            if paths and paths[t] is not None:
                p = np.array(paths[t])
                path_line.set_data(p[:, 1], p[:, 0])
            return [im, path_line]

        anim = FuncAnimation(fig, update, frames=len(frames), interval=150, blit=True)
        anim.save(self.out_dir / filename, writer=PillowWriter(fps=7))
        plt.close()
        print(f"Saved animation → {self.out_dir / filename}")
