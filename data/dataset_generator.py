"""
dataset_generator.py
--------------------
Generates training, validation, and test datasets by rolling out the
GridEnvironment and saving sliding-window sequences to HDF5 files.

Usage
-----
    python -m data.dataset_generator --config config.yaml
"""

import argparse
import os

import h5py
import numpy as np
import yaml
from tqdm import tqdm

from .env_simulator import GridEnvironment


# ──────────────────────────────────────────────
#  Core generation logic
# ──────────────────────────────────────────────

def generate_split(
    env: GridEnvironment,
    num_episodes: int,
    episode_length: int,
    input_seq_len: int,
    pred_seq_len: int,
    out_path: str,
    seed_offset: int = 0,
) -> None:
    """
    Roll out `num_episodes` episodes and save (input, target) pairs to HDF5.

    Each sample:
        input  : float32 [input_seq_len,  H, W]  — T past occupancy grids
        target : float32 [pred_seq_len,   H, W]  — N future occupancy grids
    """
    window = input_seq_len + pred_seq_len
    samples_per_ep = max(1, episode_length - window + 1)
    total_samples  = num_episodes * samples_per_ep

    H, W = env.grid_h, env.grid_w

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with h5py.File(out_path, "w") as f:
        inputs  = f.create_dataset("inputs",  shape=(total_samples, input_seq_len, H, W), dtype="float32")
        targets = f.create_dataset("targets", shape=(total_samples, pred_seq_len,  H, W), dtype="float32")

        idx = 0
        for ep in tqdm(range(num_episodes), desc=f"Generating {os.path.basename(out_path)}"):
            # Use a deterministic but varied seed per episode
            ep_env = GridEnvironment.__new__(GridEnvironment)
            ep_env.__dict__.update(env.__dict__)
            ep_env.rng = np.random.default_rng(seed_offset + ep)

            frames = ep_env.rollout(episode_length)  # list of [H, W]
            frames = np.stack(frames, axis=0)         # [episode_length, H, W]

            for start in range(0, episode_length - window + 1):
                window_frames = frames[start : start + window]
                inputs[idx]   = window_frames[:input_seq_len]
                targets[idx]  = window_frames[input_seq_len:]
                idx += 1

    print(f"Saved {idx} samples → {out_path}")


def generate_dataset(cfg: dict) -> None:
    """Generate train, val, and test splits from config."""
    ds_cfg  = cfg["dataset"]
    env_cfg = cfg["environment"]
    seed    = cfg.get("seed", 42)

    env = GridEnvironment(cfg, seed=seed)

    splits = {
        "train": (ds_cfg["num_train_episodes"], 0),
        "val":   (ds_cfg["num_val_episodes"],   100_000),
        "test":  (ds_cfg["num_test_episodes"],  200_000),
    }

    for split, (n_eps, seed_offset) in splits.items():
        out_path = os.path.join(ds_cfg["root_dir"], f"{split}.h5")
        generate_split(
            env            = env,
            num_episodes   = n_eps,
            episode_length = ds_cfg["episode_length"],
            input_seq_len  = ds_cfg["input_seq_len"],
            pred_seq_len   = ds_cfg["pred_seq_len"],
            out_path       = out_path,
            seed_offset    = seed_offset,
        )


# ──────────────────────────────────────────────
#  CLI entry-point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    generate_dataset(cfg)
