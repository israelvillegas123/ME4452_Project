## exploratory ridge multi-step rollout 
#!/usr/bin/env python3
"""Train and evaluate an autonomous multi-step Ridge rollout.

This is an exploratory extension. It is separate from the final
short-horizon Ridge result used for the main project comparison.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

INPUT_DIR = Path("pose2sim_ml_ready_segments")
OUTPUT_DIR = Path("pose2sim_autonomous_rollout_results")
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_TRIALS = {
    "arm_angles2", "arm_angles3", "arm_angles4",
    "arm_angles5", "arm_angles6", "arm_angles7",
}
VALIDATION_TRIALS = {"arm_angles8"}
TEST_TRIALS = {"arm_angles9"}

HISTORY_FRAMES = 9
FUTURE_FRAMES = 8
FPS = 30.0
MAX_ROLLOUT_SECONDS = 5.0

# Update only if your ML-ready CSV uses different names.
ANGLE_COLUMNS = [
    "shoulder_flexion_smooth_deg",
    "shoulder_abduction_smooth_deg",
    "elbow_flexion_smooth_deg",
]

JOINT_NAMES = [
    "Shoulder flexion",
    "Shoulder abduction",
    "Elbow flexion",
]

def get_angle_columns(df):
    """Allow either common smooth-angle naming convention."""
    candidates = [
        [
            "shoulder_flexion_smooth_deg",
            "shoulder_abduction_smooth_deg",
            "elbow_flexion_smooth_deg",
        ],
        [
            "shoulder_flexion_relative_smooth_deg",
            "shoulder_abduction_relative_smooth_deg",
            "elbow_flexion_relative_smooth_deg",
        ],
    ]

    for candidate in candidates:
        if all(column in df.columns for column in candidate):
            return candidate

    raise ValueError(
        "Could not find smoothed angle columns. "
        f"Available columns: {df.columns.tolist()}"
    )

def load_segments():
    segments = []

    for csv_path in sorted(INPUT_DIR.glob("*_ml_ready.csv")):
        df = pd.read_csv(csv_path)
        angle_columns = get_angle_columns(df)

        source_trial = df["source_trial"].iloc[0]
        segment_id = df["segment_id"].iloc[0]

        time_column = "time_s" if "time_s" in df.columns else "time"

        segments.append({
            "source_trial": source_trial,
            "segment_id": segment_id,
            "time": df[time_column].to_numpy(),
            "angles": df[angle_columns].to_numpy(),
        })

    return segments

def make_multistep_windows(segments):
    x_values, y_values = [], []

    for segment in segments:
        angles = segment["angles"]

        for index in range(HISTORY_FRAMES - 1, len(angles) - FUTURE_FRAMES):
            history = angles[index - HISTORY_FRAMES + 1:index + 1]
            future = angles[index + 1:index + 1 + FUTURE_FRAMES]

            x_values.append(history.reshape(-1))
            y_values.append(future.reshape(-1))

    return np.asarray(x_values), np.asarray(y_values)

def fit_model(x_train, y_train, alpha):
    x_scaler = StandardScaler().fit(x_train)
    y_scaler = StandardScaler().fit(y_train)

    model = Ridge(alpha=alpha)
    model.fit(
        x_scaler.transform(x_train),
        y_scaler.transform(y_train),
    )

    return model, x_scaler, y_scaler

def predict(model, x_scaler, y_scaler, x):
    y_scaled = model.predict(x_scaler.transform(x))
    return y_scaler.inverse_transform(y_scaled)

def mean_block_mse(model, x_scaler, y_scaler, x, y):
    prediction = predict(model, x_scaler, y_scaler, x)
    return mean_squared_error(y, prediction)

def autonomous_rollout(model, x_scaler, y_scaler, seed_history, frame_count):
    history = seed_history.copy()
    generated = []

    while len(generated) < frame_count:
        future_block = predict(
            model,
            x_scaler,
            y_scaler,
            history.reshape(1, -1),
        ).reshape(FUTURE_FRAMES, 3)

        generated.extend(future_block)
        history = np.vstack([history, future_block])[-HISTORY_FRAMES:]

    return np.asarray(generated[:frame_count])

segments = load_segments()

train_segments = [
    segment for segment in segments
    if segment["source_trial"] in TRAIN_TRIALS
]
validation_segments = [
    segment for segment in segments
    if segment["source_trial"] in VALIDATION_TRIALS
]
test_segments = [
    segment for segment in segments
    if segment["source_trial"] in TEST_TRIALS
]

x_train, y_train = make_multistep_windows(train_segments)
x_validation, y_validation = make_multistep_windows(validation_segments)

# Choose Ridge alpha only using validation data.
candidate_alphas = [0.1, 1.0, 10.0, 100.0]
validation_results = []

for alpha in candidate_alphas:
    model, x_scaler, y_scaler = fit_model(x_train, y_train, alpha)
    validation_mse = mean_block_mse(
        model, x_scaler, y_scaler, x_validation, y_validation
    )

    validation_results.append({
        "alpha": alpha,
        "validation_block_mse_deg2": validation_mse,
    })

validation_table = pd.DataFrame(validation_results)
validation_table.to_csv(
    OUTPUT_DIR / "multistep_validation_alpha_search.csv",
    index=False,
)

best_alpha = validation_table.loc[
    validation_table["validation_block_mse_deg2"].idxmin(),
    "alpha",
]

print("Validation alpha search:")
print(validation_table.to_string(index=False))
print(f"\nSelected Ridge alpha: {best_alpha}")

model, x_scaler, y_scaler = fit_model(x_train, y_train, best_alpha)

# Select the longest held-out continuous segment for visualization.
test_segment = max(test_segments, key=lambda segment: len(segment["angles"]))
actual = test_segment["angles"]

max_frames = int(MAX_ROLLOUT_SECONDS * FPS)
rollout_frames = min(max_frames, len(actual) - HISTORY_FRAMES)

seed = actual[:HISTORY_FRAMES]
generated = autonomous_rollout(
    model,
    x_scaler,
    y_scaler,
    seed_history=seed,
    frame_count=rollout_frames,
)

actual_comparison = actual[
    HISTORY_FRAMES:HISTORY_FRAMES + rollout_frames
]
time = test_segment["time"][
    HISTORY_FRAMES:HISTORY_FRAMES + rollout_frames
]
time = time - time[0]

rows = []

for joint_index, joint_name in enumerate(JOINT_NAMES):
    error = generated[:, joint_index] - actual_comparison[:, joint_index]

    rows.append({
        "joint": joint_name,
        "rollout_duration_s": rollout_frames / FPS,
        "mse_deg2": mean_squared_error(
            actual_comparison[:, joint_index],
            generated[:, joint_index],
        ),
        "rmse_deg": np.sqrt(np.mean(error ** 2)),
        "mae_deg": mean_absolute_error(
            actual_comparison[:, joint_index],
            generated[:, joint_index],
        ),
    })

metrics = pd.DataFrame(rows)
metrics.to_csv(OUTPUT_DIR / "autonomous_rollout_metrics.csv", index=False)

print("\nAutonomous rollout metrics:")
print(metrics.to_string(index=False))

prediction_df = pd.DataFrame({
    "time_s": time,
    "actual_shoulder_flexion_deg": actual_comparison[:, 0],
    "pred_shoulder_flexion_deg": generated[:, 0],
    "actual_shoulder_abduction_deg": actual_comparison[:, 1],
    "pred_shoulder_abduction_deg": generated[:, 1],
    "actual_elbow_flexion_deg": actual_comparison[:, 2],
    "pred_elbow_flexion_deg": generated[:, 2],
})
prediction_df.to_csv(
    OUTPUT_DIR / "autonomous_rollout_predictions.csv",
    index=False,
)

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

for joint_index, axis in enumerate(axes):
    axis.plot(
        time,
        actual_comparison[:, joint_index],
        color="black",
        linewidth=2,
        label="Held-out actual",
    )
    axis.plot(
        time,
        generated[:, joint_index],
        color="tab:orange",
        linewidth=2,
        label="Autonomous Ridge rollout",
    )
    axis.set_ylabel(f"{JOINT_NAMES[joint_index]}\n(deg)")
    axis.grid(alpha=0.3)
    axis.legend(loc="upper right")

axes[-1].set_xlabel("Time after seed sequence (s)")
fig.suptitle(
    "Autonomous multi-step Ridge rollout on held-out Pose2Sim segment",
    fontsize=16,
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "autonomous_rollout_vs_actual.png",
    dpi=200,
)
plt.close()

print(f"\nSaved rollout results in: {OUTPUT_DIR}")