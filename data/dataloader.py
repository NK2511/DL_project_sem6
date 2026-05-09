"""
dataloader.py
-------------
PyTorch Dataset backed by HDF5 files produced by dataset_generator.py.
Supports on-the-fly augmentation (random flips and 90° rotations).

Usage
-----
    train_loader, val_loader, test_loader = get_dataloaders(cfg)
"""

import os
import random

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


# ──────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────

class OccupancyDataset(Dataset):
    """
    Loads (input_sequence, target_sequence) pairs from an HDF5 file.

    Parameters
    ----------
    h5_path  : str   Path to the .h5 file.
    augment  : bool  Whether to apply random flip / rotation augmentation.
    """

    def __init__(self, h5_path: str, augment: bool = False):
        super().__init__()
        self.h5_path = h5_path
        self.augment = augment

        # Open once to read length; keep closed otherwise (multi-worker safe)
        with h5py.File(h5_path, "r") as f:
            self.length = len(f["inputs"])

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.length

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int):
        # Lazy open per worker — avoids HDF5 multi-process issues
        if not hasattr(self, "_file"):
            self._file = h5py.File(self.h5_path, "r")

        inp = self._file["inputs"][idx]   # [T_in, H, W]  float32
        tgt = self._file["targets"][idx]  # [T_out, H, W] float32

        if self.augment:
            inp, tgt = self._augment(inp, tgt)

        # Add channel dim → [T, 1, H, W]
        inp = torch.from_numpy(inp).unsqueeze(1)
        tgt = torch.from_numpy(tgt).unsqueeze(1)
        return inp, tgt

    # ------------------------------------------------------------------
    @staticmethod
    def _augment(inp: np.ndarray, tgt: np.ndarray):
        """Random horizontal/vertical flip and 90° rotation."""
        stacked = np.concatenate([inp, tgt], axis=0)  # [T_total, H, W]

        # Horizontal flip
        if random.random() > 0.5:
            stacked = stacked[:, :, ::-1]
        # Vertical flip
        if random.random() > 0.5:
            stacked = stacked[:, ::-1, :]
        # 90° rotation (k ∈ {0,1,2,3})
        k = random.randint(0, 3)
        if k:
            stacked = np.rot90(stacked, k=k, axes=(1, 2))

        stacked = np.ascontiguousarray(stacked)
        T_in = inp.shape[0]
        return stacked[:T_in], stacked[T_in:]


# ──────────────────────────────────────────────
#  DataLoader factory
# ──────────────────────────────────────────────

def get_dataloaders(cfg: dict):
    """
    Build train, val, and test DataLoaders from config.

    Returns
    -------
    train_loader, val_loader, test_loader : DataLoader
    """
    ds_cfg  = cfg["dataset"]
    tr_cfg  = cfg["training"]
    root    = ds_cfg["root_dir"]
    augment = ds_cfg.get("augment", False)

    train_ds = OccupancyDataset(os.path.join(root, "train.h5"), augment=augment)
    val_ds   = OccupancyDataset(os.path.join(root, "val.h5"),   augment=False)
    test_ds  = OccupancyDataset(os.path.join(root, "test.h5"),  augment=False)

    common = dict(
        batch_size  = tr_cfg["batch_size"],
        num_workers = min(4, os.cpu_count() or 1),
        pin_memory  = True,
    )

    train_loader = DataLoader(train_ds, shuffle=True,  **common)
    val_loader   = DataLoader(val_ds,   shuffle=False, **common)
    test_loader  = DataLoader(test_ds,  shuffle=False, **common)

    return train_loader, val_loader, test_loader
