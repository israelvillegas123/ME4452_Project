## split every source trial into continuous segments and prevent ML windows from crossing
## a discontinuity
# raw trials contain real discontinuities
# keep only continuous sections of at least 5 seconds
# remove short fragments that contain too few motion windows to train / evaluate model

from pathlib import Path

import numpy as np
import pandas as pd

 
INPUT_DIR = Path("pose2sim_raw_trials")
OUTPUT_DIR = Path("pose2sim_segments_5s") 

# cleaned dataset: 20 continuous segments from 8 independent trials, totaling 8204 frames after discontinuity removal

ANGLE_COLUMNS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "elbow_flexion",
]

# A human arm cannot physically move 60 degrees in one 30 Hz frame.
# A step larger than this is treated as a Pose2Sim discontinuity.
JUMP_THRESHOLD_DEG = 60.0

# Keep only usable continuous motion segments of at least 3 seconds.
MIN_SEGMENT_FRAMES = 150


OUTPUT_DIR.mkdir(exist_ok=True)

segment_summary_rows = []
jump_rows = []

for csv_path in sorted(INPUT_DIR.glob("arm_angles*.csv")):
    df = pd.read_csv(csv_path).copy()
    source_trial = csv_path.stem

    angle_steps = df[ANGLE_COLUMNS].diff().abs()

    # A boundary occurs when any tracked angle jumps too far in one frame.
    discontinuity_mask = (angle_steps > JUMP_THRESHOLD_DEG).any(axis=1)
    boundary_indices = np.flatnonzero(discontinuity_mask.to_numpy())

    for index in boundary_indices:
        jump_rows.append({
            "source_trial": source_trial,
            "frame_after_jump": int(index),
            "time_s": df.loc[index, "time"],
            "shoulder_flexion_step_deg":
                angle_steps.loc[index, "shoulder_flexion"],
            "shoulder_abduction_step_deg":
                angle_steps.loc[index, "shoulder_abduction"],
            "elbow_flexion_step_deg":
                angle_steps.loc[index, "elbow_flexion"],
            "largest_step_deg": angle_steps.loc[index, ANGLE_COLUMNS].max(),
        })

    # Each jump starts a new continuous segment.
    cut_points = [0, *boundary_indices.tolist(), len(df)]

    saved_segment_number = 0

    for start, end in zip(cut_points[:-1], cut_points[1:]):
        segment = df.iloc[start:end].copy()

        if len(segment) < MIN_SEGMENT_FRAMES:
            continue

        saved_segment_number += 1

        # Each segment begins at t = 0 so it can later be windowed independently.
        segment["source_time"] = segment["time"]
        segment["time"] = segment["time"] - segment["time"].iloc[0]
        segment["source_trial"] = source_trial
        segment["segment_id"] = f"{source_trial}_seg_{saved_segment_number:02d}"

        output_path = OUTPUT_DIR / f"{segment['segment_id'].iloc[0]}.csv"
        segment.to_csv(output_path, index=False)

        segment_summary_rows.append({
            "source_trial": source_trial,
            "segment_id": segment["segment_id"].iloc[0],
            "samples": len(segment),
            "duration_s": segment["time"].iloc[-1],
            "source_start_time_s": segment["source_time"].iloc[0],
            "source_end_time_s": segment["source_time"].iloc[-1],
            "output_file": str(output_path),
        })

segment_summary = pd.DataFrame(segment_summary_rows)
segment_summary.to_csv(
    OUTPUT_DIR / "pose2sim_segment_summary.csv",
    index=False,
)

jump_summary = pd.DataFrame(jump_rows)
jump_summary.to_csv(
    OUTPUT_DIR / "pose2sim_discontinuities.csv",
    index=False,
)

print("\nSaved continuous Pose2Sim segments:")
print(segment_summary.to_string(index=False))

print("\nDetected discontinuities:")
if jump_summary.empty:
    print("None detected above threshold.")
else:
    print(jump_summary.to_string(index=False))

print(f"\nSegment CSV files: {OUTPUT_DIR}")