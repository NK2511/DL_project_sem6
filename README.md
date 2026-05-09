# Dynamic Path Planning via Occupancy Prediction

A deep learning pipeline for path planning in dynamic environments.
A ConvLSTM model predicts future occupancy grids; an A\* planner then
routes through the predicted safe zones, with MC Dropout providing
uncertainty-aware cost inflation.

```
Occupancy grid sequence (t-k … t)
         ↓
   ConvLSTM encoder-decoder        ← OccupancyPredictor
         ↓
   Predicted future grids (t+1 … t+N)
         ↓
   CostMapHead + UncertaintyFilter  ← risk-aware cost map
         ↓
   A* Planner + PathSmoother        ← smooth collision-free path
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset
python -m data.dataset_generator --config config.yaml

# 3. Train the model
python -m training.train --config config.yaml

# 4. Evaluate end-to-end
python -m evaluation.evaluate --config config.yaml
```

---

## Project structure

```
dynamic_path_planning/
├── config.yaml                  ← all hyperparameters
├── requirements.txt
│
├── data/
│   ├── env_simulator.py         ← grid world + dynamic obstacles
│   ├── dataset_generator.py     ← rollout episodes → HDF5 files
│   └── dataloader.py            ← PyTorch Dataset / DataLoader
│
├── models/
│   ├── convlstm_cell.py         ← single ConvLSTM cell
│   ├── occupancy_predictor.py   ← stacked encoder-decoder
│   └── cost_map_head.py         ← CNN: predicted grids → cost map
│
├── planning/
│   ├── astar_planner.py         ← A* on cost maps
│   ├── path_smoother.py         ← cubic spline smoothing
│   └── uncertainty_filter.py   ← MC Dropout risk inflation
│
├── training/
│   ├── losses.py                ← BCE + Focal + SSIM
│   ├── trainer.py               ← train/val loop, checkpointing
│   └── train.py                 ← entry point
│
├── evaluation/
│   ├── metrics.py               ← IoU, F1, ADE, FDE, success rate
│   ├── visualizer.py            ← plots and GIF animation
│   └── evaluate.py              ← full pipeline benchmark
│
├── notebooks/
│   ├── explore_data.ipynb
│   └── visualize_preds.ipynb
│
├── datasets/                    ← generated HDF5 files (git-ignored)
└── checkpoints/                 ← saved model weights (git-ignored)
```

---

## Key configuration options (`config.yaml`)

| Section | Key | Description |
|---|---|---|
| `environment` | `num_obstacles` | How many dynamic obstacles |
| `environment` | `motion_patterns` | `linear`, `sinusoidal`, `random_walk` |
| `dataset` | `input_seq_len` | Past frames fed to the model |
| `dataset` | `pred_seq_len` | Future frames to predict |
| `model` | `hidden_channels` | ConvLSTM hidden dims per layer |
| `training` | `loss.*_weight` | Mix BCE / Focal / SSIM |
| `planning` | `uncertainty_inflate` | Enable MC Dropout cost inflation |
| `planning` | `mc_samples` | Dropout forward passes |

---

## Extending the project

- **GRU variant** — swap `ConvLSTMCell` for a `ConvGRUCell` (simpler, often comparably accurate)
- **Transformer predictor** — replace the ConvLSTM stack with a SwinTransformer backbone
- **Real data** — swap `env_simulator.py` for the Stanford Drone Dataset loader
- **End-to-end** — make the cost head differentiable and back-prop through the planner
- **Multi-agent** — add an attention module over obstacle trajectories before prediction
