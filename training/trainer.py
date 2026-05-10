"""
trainer.py
----------
Manages the full train / validation loop, LR scheduling, gradient
clipping, checkpointing, and logging (TensorBoard / W&B).
"""

import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .losses import OccupancyLoss


class Trainer:
    """
    Parameters
    ----------
    model      : nn.Module           OccupancyPredictor instance.
    cfg        : dict                Full config dict.
    device     : torch.device
    """

    def __init__(self, model: nn.Module, cfg: dict, device: torch.device):
        self.model  = model.to(device)
        self.cfg    = cfg
        self.device = device
        tr          = cfg["training"]

        self.epochs     = tr["epochs"]
        self.grad_clip  = tr["grad_clip"]
        self.ckpt_dir   = Path(tr["checkpoint_dir"])
        self.ckpt_every = tr["save_every_n_epochs"]
        self.patience   = tr["early_stopping_patience"]
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = OccupancyLoss.from_config(cfg)
        self.optimizer = AdamW(
            model.parameters(),
            lr           = tr["learning_rate"],
            weight_decay = tr["weight_decay"],
        )
        self.scheduler = self._build_scheduler(tr)

        # Logging
        log_cfg = cfg["logging"]
        self.writer: Optional[SummaryWriter] = None
        if log_cfg.get("use_tensorboard", False):
            self.writer = SummaryWriter(log_dir=log_cfg.get("log_dir", "runs/"))

        self.use_wandb = log_cfg.get("use_wandb", False)
        if self.use_wandb:
            import wandb
            wandb.init(project=log_cfg.get("wandb_project", "path-planning"), config=cfg)

        self.best_val_loss = float("inf")
        self.epochs_no_improve = 0
        self.global_step = 0

        # Mixed Precision
        self.scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # ------------------------------------------------------------------
    def _build_scheduler(self, tr: dict):
        sched_type = tr.get("lr_scheduler", "cosine")
        if sched_type == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=tr["epochs"])
        elif sched_type == "plateau":
            return ReduceLROnPlateau(self.optimizer, patience=5, factor=0.5)
        elif sched_type == "step":
            return StepLR(self.optimizer, step_size=10, gamma=0.5)
        raise ValueError(f"Unknown scheduler: {sched_type}")

    # ------------------------------------------------------------------
    def _train_epoch(self, loader: DataLoader) -> dict:
        self.model.train()
        running = {"loss": 0, "bce": 0, "focal": 0, "ssim": 0}
        log_every = self.cfg["logging"].get("log_every_n_steps", 10)

        pbar = tqdm(enumerate(loader), total=len(loader), desc="  Train", leave=False)
        for step, (inputs, targets) in pbar:
            inputs  = inputs.to(self.device)    # [B, T_in, 1, H, W]
            targets = targets.to(self.device)   # [B, T_out, 1, H, W]

            self.optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
                logits = self.model(inputs)
                loss, parts = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            for k, v in parts.items():
                running[k] += v
            running["loss"] += loss.item()
            self.global_step += 1

            if self.writer and self.global_step % log_every == 0:
                self.writer.add_scalar("train/loss_step", loss.item(), self.global_step)
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        n = len(loader)
        return {k: v / n for k, v in running.items()}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> dict:
        self.model.eval()
        running = {"loss": 0, "bce": 0, "focal": 0, "ssim": 0}

        pbar = tqdm(loader, desc="  Val", leave=False)
        for inputs, targets in pbar:
            inputs  = inputs.to(self.device)
            targets = targets.to(self.device)
            with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
                logits  = self.model(inputs)
                loss, parts = self.criterion(logits, targets)

            for k, v in parts.items():
                running[k] += v
            running["loss"] += loss.item()

        n = len(loader)
        return {k: v / n for k, v in running.items()}

    # ------------------------------------------------------------------
    def _log_epoch(self, phase: str, metrics: dict, epoch: int) -> None:
        for k, v in metrics.items():
            if self.writer:
                self.writer.add_scalar(f"{phase}/{k}", v, epoch)
            if self.use_wandb:
                import wandb
                wandb.log({f"{phase}/{k}": v, "epoch": epoch})

    # ------------------------------------------------------------------
    def _save_checkpoint(self, epoch: int, tag: str = "") -> None:
        name = f"checkpoint_ep{epoch:03d}{tag}.pt"
        path = self.ckpt_dir / name
        torch.save({
            "epoch":      epoch,
            "model":      self.model.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "scheduler":  self.scheduler.state_dict(),
            "val_loss":   self.best_val_loss,
            "cfg":        self.cfg,
        }, path)
        print(f"  → Saved checkpoint: {path}")

    # ------------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        print(f"\n🚀 Starting training for {self.epochs} epochs on {self.device}")
        print(f"   Train batches: {len(train_loader)}")
        print(f"   Val batches:   {len(val_loader)}\n")
        t0 = time.time()

        for epoch in range(1, self.epochs + 1):
            train_metrics = self._train_epoch(train_loader)
            val_metrics   = self._val_epoch(val_loader)

            # LR step
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics["loss"])
            else:
                self.scheduler.step()

            self._log_epoch("train", train_metrics, epoch)
            self._log_epoch("val",   val_metrics,   epoch)

            elapsed = (time.time() - t0) / 60
            print(
                f"[{epoch:03d}/{self.epochs}] "
                f"train_loss={train_metrics['loss']:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"({elapsed:.1f}min)"
            )

            # Checkpoint every N epochs
            if epoch % self.ckpt_every == 0:
                self._save_checkpoint(epoch)

            # Best-model checkpoint + early stopping
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss     = val_metrics["loss"]
                self.epochs_no_improve = 0
                self._save_checkpoint(epoch, tag="_best")
                # Overwrite canonical best path
                best_path = self.ckpt_dir / "best_model.pt"
                torch.save(self.model.state_dict(), best_path)
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        if self.writer:
            self.writer.close()
