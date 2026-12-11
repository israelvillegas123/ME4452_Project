## create trial-summary CSV, one raw=angle plot per trial, and list of possible angle-wrap discontinuities

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_DIR = Path("pose2sim_raw_trials")
OUTPUT_DIR = Path("pose2sim_qc")

ANGLE_COLUMNS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "elbow_flexion",
]

PLOT_LABELS = [
    "Shoulder flexion",
    "Shoulder abduction",
    "Elbow flexion",
]

# A frame-to-frame change larger than this is flagged for review.
# This detects potential angle wrapping; it does not modify data.
JUMP_THRESHOLD_DEG = 90.0


OUTPUT_DIR.mkdir(exist_ok=True)

summary_rows = []

for csv_path in sorted(INPUT_DIR.glob("arm_angles*.csv")):
    df = pd.read_csv(csv_path)

    required_columns = ["time", *ANGLE_COLUMNS]
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{csv_path.name} is missing columns: {sorted(missing_columns)}"
        )

    dt = df["time"].diff().dropna()
    median_dt = dt.median()
    estimated_fps = 1.0 / median_dt if median_dt > 0 else np.nan

    row = {
        "trial_file": csv_path.name,
        "samples": len(df),
        "duration_s": df["time"].iloc[-1] - df["time"].iloc[0],
        "estimated_fps": estimated_fps,
        "missing_values": int(df[required_columns].isna().sum().sum()),
    }

    for angle in ANGLE_COLUMNS:
        angle_steps = df[angle].diff().abs()

        row[f"{angle}_min_deg"] = df[angle].min()
        row[f"{angle}_max_deg"] = df[angle].max()
        row[f"{angle}_max_step_deg"] = angle_steps.max()
        row[f"{angle}_jumps_over_90_deg"] = int(
            (angle_steps > JUMP_THRESHOLD_DEG).sum()
        )

    summary_rows.append(row)

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 8), sharex=True, constrained_layout=True
    )

    for ax, angle, label in zip(axes, ANGLE_COLUMNS, PLOT_LABELS):
        ax.plot(df["time"], df[angle], linewidth=1.2)
        ax.set_ylabel("deg")
        ax.set_title(label, loc="left", fontweight="bold")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Raw Pose2Sim joint angles: {csv_path.stem}")

    output_plot = OUTPUT_DIR / f"{csv_path.stem}_raw_angles.png"
    fig.savefig(output_plot, dpi=200)
    plt.close(fig)

summary = pd.DataFrame(summary_rows).sort_values("trial_file")
summary.to_csv(OUTPUT_DIR / "pose2sim_trial_summary.csv", index=False)

print("\nPose2Sim quality-control summary:")
print(summary.to_string(index=False))
print(f"\nSaved summary: {OUTPUT_DIR / 'pose2sim_trial_summary.csv'}")
print(f"Saved plots in: {OUTPUT_DIR}")