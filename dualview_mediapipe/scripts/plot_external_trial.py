import matplotlib.pyplot as plt
import pandas as pd

INPUT_FILE = "external_trial_12_dualview_angles.csv"
OUTPUT_FILE = "trial_12_dualview_raw_angles.png"

df = pd.read_csv(INPUT_FILE)

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

plots = [
    ("shoulder_flexion", "Shoulder flexion (deg)", "#1f77b4"),
    ("shoulder_abduction", "Shoulder abduction (deg)", "#ff7f0e"),
    ("elbow_flexion", "Elbow flexion (deg)", "#2ca02c"),
]

for ax, (column, label, color) in zip(axes, plots):
    ax.plot(df["time"], df[column], color=color, linewidth=1.2)
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time (s)")
TITLE = "Raw dual-view MediaPipe-estimated joint angles: Trial 12"
fig.tight_layout()

fig.savefig(OUTPUT_FILE, dpi=300)
print(f"Created: {OUTPUT_FILE}")