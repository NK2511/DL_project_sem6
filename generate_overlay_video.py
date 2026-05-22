import os
import torch
import numpy as np
import yaml
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap

from data.env_simulator import GridEnvironment
from models.occupancy_predictor import OccupancyPredictor
from models.cost_map_head import CostMapHead
from planning.uncertainty_filter import UncertaintyFilter
from planning.astar_planner import AStarPlanner

print("1. Initializing Models & Environment...")
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

predictor = OccupancyPredictor.from_config(cfg).to(device)
checkpoint = torch.load(r"checkpoints\checkpoint_ep006_best.pt", map_location=device)
predictor.load_state_dict(checkpoint['model'])
predictor.eval()

cost_head = CostMapHead.from_config(cfg).to(device)
unc_filter = UncertaintyFilter.from_config(cfg, predictor, cost_head)
planner = AStarPlanner.from_config(cfg)

print("2. Running Simulation with Predictions...")
cfg['environment']['num_obstacles'] = 6 
env = GridEnvironment(cfg) 
planner.safety_margin = 0.50

start_pos = (5, 5)
goal_pos = (58, 58)

past_frames = [env.reset()]
for _ in range(4):
    past_frames.append(env.step())

history = [] 
cost_history = []  # <--- NEW: We store the AI's predictions here
robot_positions = [start_pos]
current_pos = start_pos
MAX_STEPS = 400

for i in range(MAX_STEPS):
    frame = env.step()
    past_frames.pop(0)
    past_frames.append(frame)
    history.append(frame.copy())
    
    inputs_live = torch.from_numpy(np.stack(past_frames)).float().unsqueeze(0).unsqueeze(2).to(device)
    
    with torch.no_grad():
        cost_map, _ = unc_filter.get_cost_map(inputs_live)
    
    cost_map_np = cost_map.cpu().numpy() if torch.is_tensor(cost_map) else cost_map
    cost_history.append(cost_map_np.copy()) # Store the prediction!
    
    path = planner.plan(cost_map_np, current_pos, goal_pos)
    
    if path and len(path) > 1:
        current_pos = path[1] 
    
    robot_positions.append(current_pos)
    
    if np.sqrt((current_pos[0]-goal_pos[0])**2 + (current_pos[1]-goal_pos[1])**2) < 3:
        print(f"   ★ Goal Reached at step {i}!")
        break

print("3. Rendering Prediction Overlay GIF...")
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_facecolor('#ffffff')

# Base Image: True Obstacles
im_base = ax.imshow(history[0], cmap='binary', vmin=0, vmax=1)

# Overlay Image: Predicted Danger Zones (Transparent Red)
colors = [(1, 0, 0, 0), (1, 0, 0, 0.7)] # Transparent to Solid Red
red_cmap = LinearSegmentedColormap.from_list("danger_red", colors)
im_overlay = ax.imshow(cost_history[0], cmap=red_cmap, vmin=0, vmax=1)

# Goal, Trace, and Robot
ax.plot(goal_pos[1], goal_pos[0], marker='*', color='#FFD700', markersize=30, markeredgecolor='black', markeredgewidth=1)
robot_trace, = ax.plot([], [], color='#32CD32', linewidth=3, linestyle='--', alpha=0.7)
robot_dot, = ax.plot([], [], marker='o', color='#00FF00', markersize=15, markeredgecolor='black', markeredgewidth=2)

ax.axis('off')

# Custom Legend so your audience understands
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
bg_patch = mpatches.Patch(color='black', label='Actual Obstacle')
pred_patch = mpatches.Patch(color=(1, 0, 0, 0.5), label='Predicted Future (AI Vision)')
robot_line = mlines.Line2D([], [], color='#00FF00', marker='o', markersize=10, label='Robot')
goal_line = mlines.Line2D([], [], color='#FFD700', marker='*', markersize=15, label='Goal')
plt.legend(handles=[bg_patch, pred_patch, robot_line, goal_line], loc='upper right', fontsize=12, framealpha=0.9)

plt.title("Robot Dodging Predicted Futures", fontsize=18, fontweight='bold', pad=15)
plt.tight_layout()

def update(frame_idx):
    im_base.set_data(history[frame_idx])
    im_overlay.set_data(cost_history[frame_idx]) # Update the red prediction overlay!
    
    current_x = robot_positions[frame_idx+1][1]
    current_y = robot_positions[frame_idx+1][0]
    robot_dot.set_data([current_x], [current_y])
    
    trace_x = [p[1] for p in robot_positions[:frame_idx+2]]
    trace_y = [p[0] for p in robot_positions[:frame_idx+2]]
    robot_trace.set_data(trace_x, trace_y)
    
    return im_base, im_overlay, robot_dot, robot_trace

ani = animation.FuncAnimation(fig, update, frames=len(history), interval=150, blit=True)

os.makedirs('ppt_results', exist_ok=True)
output_path = 'ppt_results/prediction_overlay.gif'
ani.save(output_path, writer='pillow', fps=8)
plt.close()

print(f"✓ Overlay Video saved successfully to: {output_path}")
