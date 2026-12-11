## build supervised learning windows 

from pathlib import Path

import pandas as pd


INPUT_DIR = Path("pose2sim_ml_ready_segments")
OUTPUT_FILE = Path("pose2sim_ml_windows.csv")

ANGLE_COLUMNS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "elbow_flexion",
]

HISTORY_FRAMES = 9
PREDICTION_FRAMES = 8


window_rows = []

for input_path in sorted(INPUT_DIR.glob("*_ml_ready.csv")):
    df = pd.read_csv(input_path)

    minimum_frames = HISTORY_FRAMES + PREDICTION_FRAMES
    if len(df) < minimum_frames:
        print(f"Skipping {input_path.name}: too short for a full window.")
        continue

    for current_index in range(
        HISTORY_FRAMES - 1,
        len(df) - PREDICTION_FRAMES
    ):
        target_index = current_index + PREDICTION_FRAMES

        row = {
            "source_trial": df["source_trial"].iloc[0],
            "segment_id": df["segment_id"].iloc[0],
            "current_time_s": df["time"].iloc[current_index],
            "target_time_s": df["time"].iloc[target_index],
        }

        # Nine-frame causal history: lag 8 is oldest and lag 0 is current.
        for lag in range(HISTORY_FRAMES - 1, -1, -1):
            history_index = current_index - lag

            for angle in ANGLE_COLUMNS:
                row[f"{angle}_lag_{lag}_deg"] = df[
                    f"{angle}_smooth_deg"
                ].iloc[history_index]

        # Three human-angle targets, 8 frames in the future.
        for angle in ANGLE_COLUMNS:
            row[f"target_{angle}_deg"] = df[
                f"{angle}_smooth_deg"
            ].iloc[target_index]

        window_rows.append(row)

windows = pd.DataFrame(window_rows)

if windows.empty:
    raise RuntimeError("No ML windows were created.")

windows.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved {len(windows)} time-window samples to {OUTPUT_FILE}")

print("\nWindows by original source trial:")
print(
    windows.groupby("source_trial")
    .size()
    .rename("window_samples")
    .to_string()
)

print("\nWindows by continuous segment:")
print(
    windows.groupby(["source_trial", "segment_id"])
    .size()
    .rename("window_samples")
    .to_string()
)

feature_columns = [
    column for column in windows.columns
    if "_lag_" in column and column.endswith("_deg")
]

print(f"\nFeature count: {len(feature_columns)}")
print(f"Prediction horizon: {PREDICTION_FRAMES} frames")