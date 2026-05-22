import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import os

log_path = r'c:\Desktop\Python\Amrita_Vishwa_Vidyapeetam\Sem_6\DL_Project\runs\events.out.tfevents.1778382490.Nandhith.31284.0'
output_dir = 'ppt_results'
os.makedirs(output_dir, exist_ok=True)

event_acc = EventAccumulator(log_path)
event_acc.Reload()

def get_smooth_df(tag, weight=0.9):
    scalar_data = event_acc.Scalars(tag)
    df = pd.DataFrame(scalar_data)
    # Applying exponential smoothing just like TensorBoard
    df['value'] = df['value'].ewm(alpha=(1 - weight)).mean()
    return df

print("Generating the full 73,600-step Learning Curve...")
# Change this line:
train_loss = get_smooth_df('train/loss_step') 

val_loss = get_smooth_df('val/loss')

plt.figure(figsize=(12, 6))
sns.set_style("darkgrid") # Darker grid looks great in PPTs
plt.plot(train_loss['step'], train_loss['value'], label='Training Loss (Smoothed)', color='#1f77b4')
# plt.plot(val_loss['step'], val_loss['value'], label='Validation Loss (Smoothed)', color='#ff7f0e', linewidth=2)

plt.title('ConvLSTM Model Training History (0 to 73,600 Steps)', fontsize=16, fontweight='bold')
plt.xlabel('Training Steps', fontsize=12)
plt.ylabel('Loss Value', fontsize=12)
plt.legend()

# Save the plot
plt.savefig(f'{output_dir}/full_training_history.png', dpi=300, bbox_inches='tight')
print(f"✓ DONE! Open '{output_dir}/full_training_history.png' to see the result.")
