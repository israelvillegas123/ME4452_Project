#!/usr/bin/env python3
"""Create final report tables and figures from completed Pose2Sim results."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RAW_DIR = Path("pose2sim_raw_trials")
SEGMENT_DIR = Path("pose2sim_segments_5s")
WINDOWS_CSV = Path("pose2sim_ml_windows.csv")

MODEL_DIR = Path("pose2sim_model_results")
TREE_DIR = Path("pose2sim_tree_model_results")

OUTPUT_DIR = Path("pose2sim_final_report_artifacts")
OUTPUT_DIR.mkdir(exist_ok=True)

ANGLE_COLUMNS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "elbow_flexion",
]

JOINT_LABELS = {
    "shoulder_flexion": "Shoulder flexion",
    "shoulder_abduction": "Shoulder abduction",
    "elbow_flexion": "Elbow flexion",
}

TRAIN_TRIALS = {
    "arm_angles2", "arm_angles3", "arm_angles4",
    "arm_angles5", "arm_angles6", "arm_angles7",
}
VALIDATION_TRIALS = {"arm_angles8"}
TEST_TRIALS = {"arm_angles9"}


def split_name(trial):
    if trial in TRAIN_TRIALS:
        return "Training"
    if trial in VALIDATION_TRIALS:
        return "Validation"
    if trial in TEST_TRIALS:
        return "Testing"
    return "Unused"


# ---------- Figure 1: quality control ----------
raw_path = RAW_DIR / "arm_angles4.csv"
raw_df = pd.read_csv(raw_path)

time_column = "time_s" if "time_s" in raw_df.columns else "time"

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for axis, angle in zip(axes, ANGLE_COLUMNS):
    axis.plot(
        raw_df[time_column],
        raw_df[angle],
        color="lightgray",
        linewidth=1.2,
        label="Raw Pose2Sim trajectory",
    )

    for segment_path in sorted(
        SEGMENT_DIR.glob("arm_angles4_seg_*.csv")
    ):
        segment_df = pd.read_csv(segment_path)
        segment_time_column = (
            "time_s" if "time_s" in segment_df.columns else "time"
        )

        axis.plot(
            segment_df[segment_time_column],
            segment_df[angle],
            linewidth=1.8,
            label="Accepted continuous segment",
        )

    axis.set_ylabel(f"{JOINT_LABELS[angle]}\n(deg)")
    axis.grid(alpha=0.3)

handles, labels = axes[0].get_legend_handles_labels()
by_label = dict(zip(labels, handles))
axes[0].legend(by_label.values(), by_label.keys(), loc="upper right")

axes[-1].set_xlabel("Original trial time (s)")
fig.suptitle(
    "Quality control example: discontinuity screening and segmentation",
    fontsize=16,
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "figure_01_quality_control_arm_angles4.png",
    dpi=250,
)
plt.close()


# ---------- Table 1: dataset and split ----------
windows_df = pd.read_csv(WINDOWS_CSV)

rows = []

for raw_path in sorted(RAW_DIR.glob("arm_angles*.csv")):
    trial = raw_path.stem

    if trial == "arm_angles1":
        continue

    raw_df = pd.read_csv(raw_path)
    segment_paths = list(SEGMENT_DIR.glob(f"{trial}_seg_*.csv"))

    usable_samples = sum(
        len(pd.read_csv(segment_path))
        for segment_path in segment_paths
    )

    windows = int(
        (windows_df["source_trial"] == trial).sum()
    )

    rows.append({
        "source_trial": trial,
        "split": split_name(trial),
        "raw_samples": len(raw_df),
        "accepted_segments": len(segment_paths),
        "usable_segment_samples": usable_samples,
        "window_samples": windows,
    })

dataset_table = pd.DataFrame(rows)

dataset_table.to_csv(
    OUTPUT_DIR / "table_01_dataset_split_summary.csv",
    index=False,
)

print("\nDataset and split table:")
print(dataset_table.to_string(index=False))


# ---------- Figure 2: windows by split ----------
plot_df = dataset_table.sort_values(
    ["split", "source_trial"]
).copy()

colors = {
    "Training": "tab:blue",
    "Validation": "tab:orange",
    "Testing": "tab:green",
}

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.bar(
    plot_df["source_trial"],
    plot_df["window_samples"],
    color=[colors[value] for value in plot_df["split"]],
)

ax.set_title("Final prediction windows by source trial and split")
ax.set_xlabel("Source trial")
ax.set_ylabel("Time-window samples")
ax.grid(axis="y", alpha=0.3)

for index, row in plot_df.reset_index(drop=True).iterrows():
    ax.text(
        index,
        row["window_samples"] + 25,
        row["split"][0],
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "figure_02_windows_by_trial_and_split.png",
    dpi=250,
)
plt.close()


# ---------- Combine all test metrics ----------
main_metrics = pd.read_csv(
    MODEL_DIR / "test_metrics_by_joint.csv"
)

tree_metrics = pd.read_csv(
    TREE_DIR / "tree_model_metrics_by_joint.csv"
)

tree_test_metrics = tree_metrics[
    tree_metrics["subset"] == "Testing"
].copy()

tree_test_metrics = tree_test_metrics[
    ["model", "joint", "mse_deg2", "rmse_deg",
     "mae_deg", "percent_within_10_deg"]
]

all_metrics = pd.concat(
    [main_metrics, tree_test_metrics],
    ignore_index=True,
)

model_order = [
    "Persistence baseline",
    "Ridge regression",
    "MLP (27-32-16-3)",
    "Random forest",
    "Gradient boosting",
]

all_metrics["model"] = pd.Categorical(
    all_metrics["model"],
    categories=model_order,
    ordered=True,
)

all_metrics = all_metrics.sort_values(["joint", "model"])

all_metrics.to_csv(
    OUTPUT_DIR / "table_02_all_models_test_metrics_by_joint.csv",
    index=False,
)

all_mean_metrics = (
    all_metrics
    .groupby("model", observed=True, as_index=False)
    [["mse_deg2", "rmse_deg", "mae_deg",
      "percent_within_10_deg"]]
    .mean()
    .sort_values("rmse_deg")
)

all_mean_metrics.to_csv(
    OUTPUT_DIR / "table_03_all_models_mean_test_metrics.csv",
    index=False,
)

print("\nAll-model mean test metrics:")
print(all_mean_metrics.to_string(index=False))


# ---------- Figure 3: all-model test RMSE ----------
rmse_pivot = (
    all_metrics
    .pivot(index="joint", columns="model", values="rmse_deg")
    .reindex([
        "Shoulder flexion",
        "Shoulder abduction",
        "Elbow flexion",
    ])
    .reindex(columns=model_order)
)

fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
rmse_pivot.plot(kind="bar", ax=ax)

ax.set_title("Trial-separated test RMSE by model")
ax.set_xlabel("")
ax.set_ylabel("Test RMSE (deg)")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Model", fontsize=8)

fig.savefig(
    OUTPUT_DIR / "figure_03_all_models_test_rmse.png",
    dpi=250,
)
plt.close()

print(f"\nSaved final-report artifacts in: {OUTPUT_DIR}")