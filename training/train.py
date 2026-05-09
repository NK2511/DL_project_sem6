"""
train.py
--------
Entry point for training the OccupancyPredictor.

Usage
-----
    python train.py --config config.yaml
    python train.py --config config.yaml --device cuda
"""

import argparse
import random

import numpy as np
import torch
import yaml

from data import get_dataloaders
from models import OccupancyPredictor
from training import Trainer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def resolve_device(cfg_device: str) -> torch.device:
    if cfg_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if cfg_device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--device", default=None, help="Override device (cuda|mps|cpu)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg.get("seed", 42))

    device_str = args.device or cfg.get("device", "cpu")
    device = resolve_device(device_str)
    print(f"Using device: {device}")

    # ── Data ──────────────────────────────────────────────────────────
    print("Loading dataloaders …")
    train_loader, val_loader, _ = get_dataloaders(cfg)

    # ── Model ─────────────────────────────────────────────────────────
    model = OccupancyPredictor.from_config(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # ── Train ─────────────────────────────────────────────────────────
    trainer = Trainer(model, cfg, device)
    trainer.fit(train_loader, val_loader)

    print("Done.")


if __name__ == "__main__":
    main()
