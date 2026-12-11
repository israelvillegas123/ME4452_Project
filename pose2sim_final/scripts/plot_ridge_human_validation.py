#!/usr/bin/env python3
"""Plot and score held-out human angles versus Ridge predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

INPUT_CSV = Path("pose2sim_model_results/ridge_replay_trajectory.csv")
OUTPUT_DIR = Path("pose2sim_model_results")
OUTPUT_PLOT = OUTPUT_DIR / "ridge_heldout_actual_vs_predicted.png"
OUTPUT_METRICS = OUTPUT_DIR / "ridge_heldout_metrics_recomputed.csv"

JOINTS = [
    (
        "Shoulder flexion",
        "actual_shoulder_flexion_deg",
        "pred_shoulder_flexion_deg",
    ),
    (
        "Shoulder abduction",
        "actual_shoulder_abduction_deg",
        "pred_shoulder_abduction_deg",
    ),
    (
        "Elbow flexion",
        "actual_elbow_flexion_deg",
        "pred_elbow_flexion_deg",
    ),
]

df = pd.read_csv(INPUT_CSV)
time = df["target_time_s"] - df["target_time_s"].iloc[0]

rows = []
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

for axis, (joint_name, actual_column, prediction_column) in zip(axes, JOINTS):
    actual = df[actual_column].to_numpy()
    prediction = df[prediction_column].to_numpy()
    error = prediction - actual

    mse = mean_squared_error(actual, prediction)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, prediction)

    rows.append({
        "joint": joint_name,
        "mse_deg2": mse,
        "rmse_deg": rmse,
        "mae_deg": mae,
        "percent_within_10_deg": 100.0 * np.mean(np.abs(error) <= 10.0),
    })

    axis.plot(time, actual, color="black", linewidth=2.5, label="Held-out actual")
    axis.plot(time, prediction, color="tab:orange", linewidth=1.8, label="Ridge prediction")
    axis.set_ylabel(f"{joint_name}\n(deg)")
    axis.grid(alpha=0.3)
    axis.legend(loc="upper right")

axes[-1].set_xlabel("Target time within held-out trial (s)")
fig.suptitle("Held-out human joint-angle prediction: Ridge regression", fontsize=16)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT, dpi=200)
plt.close()

metrics = pd.DataFrame(rows)
metrics.to_csv(OUTPUT_METRICS, index=False)

print(metrics.to_string(index=False))
print(f"\nSaved plot: {OUTPUT_PLOT}")
print(f"Saved metrics: {OUTPUT_METRICS}")