import torch
import numpy as np
import yaml
from data.env_simulator import GridEnvironment
from models.occupancy_predictor import OccupancyPredictor
from evaluation.metrics import compute_prediction_metrics

def run_validation(cfg, device, predictor, pattern, num_obs, speed=1.5, runs=50):
    # Temporarily override config
    cfg['environment']['motion_patterns'] = [pattern]
    cfg['environment']['num_obstacles'] = num_obs
    cfg['environment']['obstacle_speed'] = speed
    
    iou_scores = []
    
    for seed in range(runs):
        env = GridEnvironment(cfg, seed=seed)
        frames = env.rollout(10) # 5 past frames, 5 future frames
        frames = np.stack(frames) # [10, H, W]
        
        inputs = torch.from_numpy(frames[:5]).float().unsqueeze(0).unsqueeze(2).to(device)
        targets = torch.from_numpy(frames[5:]).float().unsqueeze(0).unsqueeze(2).to(device)
        
        with torch.no_grad():
            logits = predictor(inputs)
            probs = torch.sigmoid(logits)
            
        metrics = compute_prediction_metrics(probs, targets, threshold=0.5)
        iou_scores.append(metrics['iou_mean'])
        
    return np.mean(iou_scores)

if __name__ == "__main__":
    print("Initializing PPT Validation Script...")
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predictor = OccupancyPredictor.from_config(cfg).to(device)
    checkpoint = torch.load(r"checkpoints\checkpoint_ep006_best.pt", map_location=device)
    predictor.load_state_dict(checkpoint['model'])
    predictor.eval()

    print("\n" + "="*50)
    print(" PPT SLIDE VALIDATION RESULTS")
    print("="*50)

    # 1. Linear
    iou_linear = run_validation(cfg, device, predictor, 'linear', num_obs=8)
    print(f"1. Linear Obstacles IoU:      {iou_linear:.4f}  (Expected: High)")

    # 2. Sinusoidal
    iou_sinusoidal = run_validation(cfg, device, predictor, 'sinusoidal', num_obs=8)
    print(f"2. Sinusoidal Obstacles IoU:  {iou_sinusoidal:.4f}  (Expected: Slight Drop vs Linear)")

    # 3. Random Walk
    iou_random = run_validation(cfg, device, predictor, 'random_walk', num_obs=8)
    print(f"3. Random Walk Obstacles IoU: {iou_random:.4f}  (Expected: Lowest due to uncertainty)")

    # 4. Crowded
    iou_crowded = run_validation(cfg, device, predictor, 'linear', num_obs=20)
    print(f"4. Crowded (20 obs) IoU:      {iou_crowded:.4f}  (Expected: Drop due to dense overlap)")

    # 5. Fast
    iou_fast = run_validation(cfg, device, predictor, 'linear', num_obs=8, speed=3.0)
    print(f"5. Fast (Speed 3.0) IoU:      {iou_fast:.4f}  (Expected: Fails outside training distribution)")
    print("="*50 + "\n")
