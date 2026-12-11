#!/usr/bin/env python3
## random forest and gradient bosting comparisons 

"""Compare nonlinear tree models on the existing Pose2Sim window dataset."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

WINDOWS_CSV = Path("pose2sim_ml_windows.csv")
OUTPUT_DIR = Path("pose2sim_tree_model_results")
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_TRIALS = {
    "arm_angles2", "arm_angles3", "arm_angles4",
    "arm_angles5", "arm_angles6", "arm_angles7",
}
VALIDATION_TRIALS = {"arm_angles8"}
TEST_TRIALS = {"arm_angles9"}

# These should match the target names in pose2sim_ml_windows.csv.
TARGET_COLUMNS = [
    "target_shoulder_flexion_deg",
    "target_shoulder_abduction_deg",
    "target_elbow_flexion_deg",
]

JOINT_NAMES = [
    "Shoulder flexion",
    "Shoulder abduction",
    "Elbow flexion",
]

def metric_rows(model_name, subset_name, y_true, y_pred):
    rows = []
    for index, joint_name in enumerate(JOINT_NAMES):
        mse = mean_squared_error(y_true[:, index], y_pred[:, index])
        rows.append({
            "subset": subset_name,
            "model": model_name,
            "joint": joint_name,
            "mse_deg2": mse,
            "rmse_deg": np.sqrt(mse),
            "mae_deg": mean_absolute_error(y_true[:, index], y_pred[:, index]),
            "percent_within_10_deg": 100.0 * np.mean(
                np.abs(y_true[:, index] - y_pred[:, index]) <= 10.0
            ),
        })
    return rows

df = pd.read_csv(WINDOWS_CSV)

# Expected feature naming from the window-building script.
FEATURE_COLUMNS = [column for column in df.columns if "_lag_" in column]

if len(FEATURE_COLUMNS) != 27:
    raise ValueError(
        f"Expected 27 lagged feature columns but found {len(FEATURE_COLUMNS)}.\n"
        f"Columns: {df.columns.tolist()}"
    )

missing_targets = [column for column in TARGET_COLUMNS if column not in df.columns]
if missing_targets:
    raise ValueError(
        f"Update TARGET_COLUMNS at the top of this script.\n"
        f"Missing: {missing_targets}\n"
        f"Available columns: {df.columns.tolist()}"
    )

train_df = df[df["source_trial"].isin(TRAIN_TRIALS)].copy()
val_df = df[df["source_trial"].isin(VALIDATION_TRIALS)].copy()
test_df = df[df["source_trial"].isin(TEST_TRIALS)].copy()

X_train = train_df[FEATURE_COLUMNS].to_numpy()
y_train = train_df[TARGET_COLUMNS].to_numpy()
X_val = val_df[FEATURE_COLUMNS].to_numpy()
y_val = val_df[TARGET_COLUMNS].to_numpy()
X_test = test_df[FEATURE_COLUMNS].to_numpy()
y_test = test_df[TARGET_COLUMNS].to_numpy()

models = {
    "Random forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient boosting": MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=4,
            random_state=42,
        )
    ),
}

all_rows = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    val_prediction = model.predict(X_val)
    test_prediction = model.predict(X_test)

    all_rows.extend(metric_rows(name, "Validation", y_val, val_prediction))
    all_rows.extend(metric_rows(name, "Testing", y_test, test_prediction))

metrics = pd.DataFrame(all_rows)
metrics.to_csv(OUTPUT_DIR / "tree_model_metrics_by_joint.csv", index=False)

summary = (
    metrics.groupby(["subset", "model"], as_index=False)
    .agg(
        mse_deg2=("mse_deg2", "mean"),
        rmse_deg=("rmse_deg", "mean"),
        mae_deg=("mae_deg", "mean"),
        percent_within_10_deg=("percent_within_10_deg", "mean"),
    )
)
summary.to_csv(OUTPUT_DIR / "tree_model_metrics_mean.csv", index=False)

print("\nMean metrics:")
print(summary.to_string(index=False))

test_metrics = metrics[metrics["subset"] == "Testing"]
pivot = test_metrics.pivot(index="joint", columns="model", values="rmse_deg")

ax = pivot.plot(kind="bar", figsize=(10, 6), rot=0)
ax.set_ylabel("Test RMSE (deg)")
ax.set_title("Held-out test error: nonlinear tree models")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "tree_model_test_rmse.png", dpi=200)
plt.close()

print(f"\nSaved outputs in: {OUTPUT_DIR}")