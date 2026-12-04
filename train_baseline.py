from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


# ---------- Settings ----------
INPUT_FILE = "arm_motion_ml_ready.csv"
OUTPUT_DIR = Path("baseline_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Exclude initial setup/pose-estimation settling data.
# Change to 0.0 if that early motion was intentional.
START_TIME_S = 2.3

FEATURE_COLUMNS = [
    "shoulder_flexion_smooth_deg",
    "shoulder_abduction_smooth_deg",
    "elbow_flexion_smooth_deg",
    "shoulder_flexion_velocity_deg_s",
    "shoulder_abduction_velocity_deg_s",
    "elbow_flexion_velocity_deg_s",
]

TARGET_COLUMNS = [
    "target_shoulder_flexion_deg",
    "target_shoulder_abduction_deg",
    "target_elbow_flexion_deg",
]

JOINT_LABELS = [
    "Shoulder flexion",
    "Shoulder abduction",
    "Elbow flexion",
]


# ---------- Load and clean data ----------
df = pd.read_csv(INPUT_FILE)

# Keep only the analyzed motion interval and complete rows.
df = df[df["time"] >= START_TIME_S].dropna().reset_index(drop=True)

print(f"Usable samples after filtering: {len(df)}")

# ---------- Chronological 80/10/10 split ----------
n = len(df)
train_end = int(0.80 * n)
val_end = int(0.90 * n)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

print(f"Training samples:   {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Testing samples:    {len(test_df)}")

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET_COLUMNS]

X_val = val_df[FEATURE_COLUMNS]
y_val = val_df[TARGET_COLUMNS]

X_test = test_df[FEATURE_COLUMNS]
y_test = test_df[TARGET_COLUMNS]

# ---------- Train linear-regression baseline ----------
model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

model.fit(X_train, y_train)

val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

# ---------- Metrics ----------
results = []

for i, joint_name in enumerate(JOINT_LABELS):
    actual = y_test.iloc[:, i].to_numpy()
    predicted = test_predictions[:, i]

    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    within_10_deg = 100 * np.mean(np.abs(actual - predicted) <= 10)

    results.append({
        "Joint": joint_name,
        "MSE_deg2": mse,
        "RMSE_deg": rmse,
        "Percent_within_10_deg": within_10_deg,
    })

metrics_df = pd.DataFrame(results)
metrics_df.to_csv(OUTPUT_DIR / "baseline_test_metrics.csv", index=False)

print("\nTest-set baseline metrics:")
print(metrics_df.to_string(index=False))

# ---------- Three predicted-versus-actual test plots ----------
plt.style.use("seaborn-v0_8-whitegrid")

for i, joint_name in enumerate(JOINT_LABELS):
    actual = y_test.iloc[:, i].to_numpy()
    predicted = test_predictions[:, i]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.plot(
        test_df["target_time_s"],
        actual,
        marker="o",
        linewidth=2,
        label="Actual target angle",
    )

    ax.plot(
        test_df["target_time_s"],
        predicted,
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Linear-regression prediction",
    )

    ax.set_title(f"Baseline prediction: {joint_name}")
    ax.set_xlabel("Future target time (s)")
    ax.set_ylabel("Joint angle (deg)")
    ax.legend()
    fig.tight_layout()

    file_name = (
        joint_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + "_prediction.png"
    )

    fig.savefig(OUTPUT_DIR / file_name, dpi=300)
    plt.close(fig)

print(f"\nSaved metrics and plots in: {OUTPUT_DIR}")