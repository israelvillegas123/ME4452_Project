## preserve source trial during model splitting 
# segments from same original recording cannot leak into both training and testing 

# preprocessing tasks: 
# 1 - keep only continuity-screened segments
# 2 - normalize each segment to initial pose
# 3 - apply casual median and moving-avg smoothing 

## cotinuous segments represented as motion relative to starting pose 
# prevent reference-offset differences from dominating model 

from pathlib import Path

import pandas as pd


INPUT_DIR = Path("pose2sim_segments_5s")
OUTPUT_DIR = Path("pose2sim_ml_ready_segments")

ANGLE_COLUMNS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "elbow_flexion",
]

BASELINE_FRAMES = 30       # First second at 30 Hz
MEDIAN_WINDOW = 5          # Causal spike reduction
MEAN_WINDOW = 5            # Causal smoothing


OUTPUT_DIR.mkdir(exist_ok=True)

summary_rows = []

for input_path in sorted(INPUT_DIR.glob("*_seg_*.csv")):
    df = pd.read_csv(input_path).copy()

    if len(df) < BASELINE_FRAMES:
        print(f"Skipping {input_path.name}: too short for baseline.")
        continue

    output_df = df[
        ["time", "source_time", "source_trial", "segment_id"]
    ].copy()

    baseline_values = {}

    for angle in ANGLE_COLUMNS:
        # Normalize each continuous segment to its initial one-second pose.
        # This handles different coordinate offsets between recordings.
        baseline = df[angle].iloc[:BASELINE_FRAMES].median()
        baseline_values[angle] = baseline

        relative_column = f"{angle}_relative_deg"
        smooth_column = f"{angle}_smooth_deg"

        output_df[relative_column] = df[angle] - baseline

        # Both filters are trailing/causal: no future frames are used.
        median_filtered = (
            output_df[relative_column]
            .rolling(window=MEDIAN_WINDOW, min_periods=1)
            .median()
        )

        output_df[smooth_column] = (
            median_filtered
            .rolling(window=MEAN_WINDOW, min_periods=1)
            .mean()
        )

    output_path = OUTPUT_DIR / input_path.name.replace(
        ".csv", "_ml_ready.csv"
    )
    output_df.to_csv(output_path, index=False)

    summary_rows.append({
        "source_trial": df["source_trial"].iloc[0],
        "segment_id": df["segment_id"].iloc[0],
        "samples": len(output_df),
        "duration_s": output_df["time"].iloc[-1],
        "shoulder_flexion_baseline_deg":
            baseline_values["shoulder_flexion"],
        "shoulder_abduction_baseline_deg":
            baseline_values["shoulder_abduction"],
        "elbow_flexion_baseline_deg":
            baseline_values["elbow_flexion"],
        "output_file": str(output_path),
    })

summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUTPUT_DIR / "pose2sim_preprocessing_summary.csv",
    index=False,
)

print("\nPrepared Pose2Sim segments:")
print(summary.to_string(index=False))
print(f"\nSaved files in: {OUTPUT_DIR}")