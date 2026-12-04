from pathlib import Path
import pandas as pd

mot_file = Path(
    r"C:\Users\fifty\Documents\ArmMotion\kinematics"
    r"\ArmMotion_1-1475_filt_butterworth_LSTM.mot"
)

with open(mot_file) as file:
    for line_number, line in enumerate(file):
        if line.strip().lower() == "endheader":
            break

angles = pd.read_csv(mot_file, sep=r"\s+", skiprows=line_number + 1)

selected_columns = [
    "time",
    "arm_flex_r",     # shoulder flexion / extension
    "arm_add_r",      # shoulder adduction / abduction
    "elbow_flex_r",   # elbow flexion / extension
]

arm_angles = angles[selected_columns].rename(columns={
    "arm_flex_r": "shoulder_flexion",
    "arm_add_r": "shoulder_abduction",
    "elbow_flex_r": "elbow_flexion",
})

print(arm_angles.head())

arm_angles.to_csv(
    r"C:\Users\fifty\Documents\ArmMotion\arm_angles2.csv",
    index=False
)

print("\nSaved:arm_angles.csv")


