from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------- Settings ----------
SIDE_VIDEO = "external_trial_12_side.mp4"
FRONT_VIDEO = "external_trial_12_front.mp4"
MODEL_FILE = "pose_landmarker_lite.task"

# Change to "left" only if the left arm is the intended moving arm.
ARM_SIDE = "right"


OUTPUT_CSV = "external_trial_12_dualview_angles.csv"
SIDE_PREVIEW = "external_trial_12_side_preview.mp4"
FRONT_PREVIEW = "external_trial_12_front_preview.mp4"

MIN_CONFIDENCE = 0.50


# ---------- MediaPipe landmark indices ----------
NOSE = 0

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24


def unit(vector):
    """Return a unit vector, or None if the vector is too small."""
    length = np.linalg.norm(vector)

    if length < 1e-8:
        return None

    return vector / length


def point_xy(landmarks, index):
    """Return one normalized MediaPipe image landmark as [x, y]."""
    landmark = landmarks[index]
    return np.array([landmark.x, landmark.y], dtype=float)


def arm_indices(arm_side):
    """Return selected shoulder, elbow, wrist indices and lateral sign."""
    if arm_side == "right":
        return RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, 1.0

    return LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, -1.0


def selected_arm_points(image_landmarks, arm_side):
    """Return selected shoulder, elbow, wrist 2D points."""
    shoulder_index, elbow_index, wrist_index, _ = arm_indices(arm_side)

    shoulder = point_xy(image_landmarks, shoulder_index)
    elbow = point_xy(image_landmarks, elbow_index)
    wrist = point_xy(image_landmarks, wrist_index)

    return shoulder, elbow, wrist


def side_view_angles(image_landmarks, arm_side):
    """
    Estimate shoulder flexion and elbow flexion from the profile panel.

    Shoulder flexion is signed relative to the torso-down direction and
    the visible head-facing direction. Elbow flexion is 0° when straight.
    """
    left_shoulder = point_xy(image_landmarks, LEFT_SHOULDER)
    right_shoulder = point_xy(image_landmarks, RIGHT_SHOULDER)
    left_hip = point_xy(image_landmarks, LEFT_HIP)
    right_hip = point_xy(image_landmarks, RIGHT_HIP)
    nose = point_xy(image_landmarks, NOSE)

    shoulder, elbow, wrist = selected_arm_points(image_landmarks, arm_side)

    mid_shoulder = (left_shoulder + right_shoulder) / 2
    mid_hip = (left_hip + right_hip) / 2

    torso_down = unit(mid_hip - mid_shoulder)
    upper_arm = unit(elbow - shoulder)
    forearm = unit(wrist - elbow)

    # The nose position determines whether the person faces screen-right
    # or screen-left in the profile panel.
    face_direction = nose[0] - mid_shoulder[0]

    if abs(face_direction) < 1e-6:
        return None

    forward = np.array([np.sign(face_direction), 0.0])

    if any(vector is None for vector in [torso_down, upper_arm, forearm]):
        return None

    shoulder_flexion = np.degrees(
        np.arctan2(
            np.dot(upper_arm, forward),
            np.dot(upper_arm, torso_down),
        )
    )

    included_elbow_angle = np.degrees(
        np.arccos(np.clip(np.dot(-upper_arm, forearm), -1.0, 1.0))
    )

    elbow_flexion = 180.0 - included_elbow_angle

    return shoulder_flexion, elbow_flexion


def front_view_abduction(image_landmarks, arm_side):
    """
    Estimate shoulder abduction from the frontal panel.

    The angle is approximately 0° with the arm down and positive when
    the selected arm moves laterally away from the torso.
    """
    left_shoulder = point_xy(image_landmarks, LEFT_SHOULDER)
    right_shoulder = point_xy(image_landmarks, RIGHT_SHOULDER)
    left_hip = point_xy(image_landmarks, LEFT_HIP)
    right_hip = point_xy(image_landmarks, RIGHT_HIP)

    shoulder, elbow, _ = selected_arm_points(image_landmarks, arm_side)
    _, _, _, side_sign = arm_indices(arm_side)

    mid_shoulder = (left_shoulder + right_shoulder) / 2
    mid_hip = (left_hip + right_hip) / 2

    torso_down = unit(mid_hip - mid_shoulder)
    body_right = unit(right_shoulder - left_shoulder)
    upper_arm = unit(elbow - shoulder)

    if any(vector is None for vector in
           [torso_down, body_right, upper_arm]):
        return None

    shoulder_abduction = np.degrees(
        np.arctan2(
            side_sign * np.dot(upper_arm, body_right),
            np.dot(upper_arm, torso_down),
        )
    )

    return shoulder_abduction


def draw_arm(frame, image_landmarks, arm_side, color=(0, 255, 0)):
    """Draw selected shoulder-elbow-wrist landmarks on one frame."""
    height, width = frame.shape[:2]

    shoulder, elbow, wrist = selected_arm_points(
        image_landmarks,
        arm_side,
    )

    points = [
        (int(shoulder[0] * width), int(shoulder[1] * height)),
        (int(elbow[0] * width), int(elbow[1] * height)),
        (int(wrist[0] * width), int(wrist[1] * height)),
    ]

    cv2.line(frame, points[0], points[1], color, 3)
    cv2.line(frame, points[1], points[2], color, 3)

    for point in points:
        cv2.circle(frame, point, 6, (0, 0, 255), -1)


def add_text(frame, lines):
    """Add angle labels to a preview frame."""
    for row, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (25, 35 + 30 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (0, 255, 0),
            2,
        )


# ---------- Validate inputs ----------
for file_name in [SIDE_VIDEO, FRONT_VIDEO, MODEL_FILE]:
    if not Path(file_name).exists():
        raise FileNotFoundError(f"Missing file: {file_name}")

# ---------- Create two independent video-mode landmarkers ----------
base_options = python.BaseOptions(model_asset_path=MODEL_FILE)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=MIN_CONFIDENCE,
    min_pose_presence_confidence=MIN_CONFIDENCE,
    min_tracking_confidence=MIN_CONFIDENCE,
)

side_landmarker = vision.PoseLandmarker.create_from_options(options)
front_landmarker = vision.PoseLandmarker.create_from_options(options)

# ---------- Open synchronized videos ----------
side_cap = cv2.VideoCapture(SIDE_VIDEO)
front_cap = cv2.VideoCapture(FRONT_VIDEO)

if not side_cap.isOpened() or not front_cap.isOpened():
    raise RuntimeError("Could not open one or both split-view videos.")

fps = side_cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

side_width = int(side_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
side_height = int(side_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

front_width = int(front_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
front_height = int(front_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

side_writer = cv2.VideoWriter(
    SIDE_PREVIEW,
    fourcc,
    fps,
    (side_width, side_height),
)

front_writer = cv2.VideoWriter(
    FRONT_PREVIEW,
    fourcc,
    fps,
    (front_width, front_height),
)

rows = []
frame_number = 0
paired_detections = 0

# ---------- Extract synchronized dual-view angles ----------
while True:
    side_ok, side_bgr = side_cap.read()
    front_ok, front_bgr = front_cap.read()

    if not side_ok or not front_ok:
        break

    time_s = frame_number / fps
    timestamp_ms = int(round(time_s * 1000))

    side_rgb = cv2.cvtColor(side_bgr, cv2.COLOR_BGR2RGB)
    front_rgb = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2RGB)

    side_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=side_rgb,
    )
    front_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=front_rgb,
    )

    side_result = side_landmarker.detect_for_video(
        side_image,
        timestamp_ms,
    )
    front_result = front_landmarker.detect_for_video(
        front_image,
        timestamp_ms,
    )

    side_preview = side_bgr.copy()
    front_preview = front_bgr.copy()

    side_has_pose = bool(side_result.pose_landmarks)
    front_has_pose = bool(front_result.pose_landmarks)

    if side_has_pose:
        side_landmarks = side_result.pose_landmarks[0]
        draw_arm(side_preview, side_landmarks, ARM_SIDE)

    if front_has_pose:
        front_landmarks = front_result.pose_landmarks[0]
        draw_arm(front_preview, front_landmarks, ARM_SIDE)

    if side_has_pose and front_has_pose:
        side_angles = side_view_angles(side_landmarks, ARM_SIDE)
        shoulder_abduction = front_view_abduction(
            front_landmarks,
            ARM_SIDE,
        )

        if side_angles is not None and shoulder_abduction is not None:
            shoulder_flexion, elbow_flexion = side_angles

            rows.append({
                "time": time_s,
                "shoulder_flexion": shoulder_flexion,
                "shoulder_abduction": shoulder_abduction,
                "elbow_flexion": elbow_flexion,
            })

            paired_detections += 1

            add_text(
                side_preview,
                [
                    f"Flexion: {shoulder_flexion:6.1f} deg",
                    f"Elbow flexion: {elbow_flexion:6.1f} deg",
                ],
            )

            add_text(
                front_preview,
                [f"Abduction: {shoulder_abduction:6.1f} deg"],
            )
    else:
        add_text(side_preview, ["No paired pose detected"])
        add_text(front_preview, ["No paired pose detected"])

    side_writer.write(side_preview)
    front_writer.write(front_preview)
    frame_number += 1

# ---------- Save ----------
side_cap.release()
front_cap.release()
side_writer.release()
front_writer.release()
side_landmarker.close()
front_landmarker.close()

angles_df = pd.DataFrame(rows)
angles_df.to_csv(OUTPUT_CSV, index=False)

print(f"Processed synchronized frames: {frame_number}")
print(f"Frames with usable paired pose estimates: {paired_detections}")
print(f"Saved dual-view angle CSV: {OUTPUT_CSV}")
print(f"Saved side preview: {SIDE_PREVIEW}")
print(f"Saved front preview: {FRONT_PREVIEW}")