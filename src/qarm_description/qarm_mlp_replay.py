#!/usr/bin/env python3
"""Replay MLP-predicted human motion on the RViz QArm.

The node reads model_results/mlp_replay_trajectory.csv created by
train_models.py.  It is a visualization/retargeting demonstration, not a
hardware controller.  Tune the scale, sign, and home-angle constants only
after checking the arm motion in RViz.
"""
## gives one row for each predicted human sample and its actual published QArm command 
import csv
import math
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class QArmMLPReplay(Node):
    def __init__(self):
        super().__init__("qarm_mlp_replay")

        self.declare_parameter("prediction_csv", "")
        self.declare_parameter("playback_rate", 1.0)
        self.declare_parameter(
            "qarm_log_csv",
            "/workspaces/qarm_ros2_llm/src/qarm_description/data/ridge_qarm_replay_log.csv",
        )

        prediction_csv = Path(self.get_parameter("prediction_csv").value)
        self.playback_rate = float(self.get_parameter("playback_rate").value)
        if not prediction_csv.is_file():
            raise FileNotFoundError(
                "Set prediction_csv to the absolute path of "
                "mlp_replay_trajectory.csv."
            )

        with prediction_csv.open(newline="") as csv_file:
            self.samples = list(csv.DictReader(csv_file))

        if not self.samples:
            raise ValueError(f"No replay samples found in {prediction_csv}.")

                

        self.qarm_log_path = Path(self.get_parameter("qarm_log_csv").value)
        self.qarm_log_file = self.qarm_log_path.open("w", newline="")
        self.qarm_log_writer = csv.DictWriter(
            self.qarm_log_file,
            fieldnames=[
                "sample_index",
                "target_time_s",
                "pred_shoulder_flexion_deg",
                "pred_shoulder_abduction_deg",
                "pred_elbow_flexion_deg",
                "joint1_published_rad",
                "joint2_published_rad",
                "joint3_published_rad",
            ],
        )
        self.qarm_log_writer.writeheader()
        self.publisher = self.create_publisher(JointState, "/joint_states", 10)
        self.joint_names = [
            "joint1", "joint2", "joint3", "joint4",
            "left_gripper_joint", "right_gripper_joint",
        ]

        # QArm visualization posture and conservative mapping gains.
        self.home = [0.0, -0.80, -0.80, 0.0, 0.0, 0.0]
        self.current = self.home.copy()
        self.target = self.home.copy()
        self.lower = [-3.0, -1.5, -1.5, -3.0, 0.0, -0.025]
        self.upper = [3.0, 1.5, 1.5, 3.0, 0.025, 0.0]
        self.max_speed = [1.0, 1.0, 1.0, 1.5, 0.04, 0.04]

        # Human relative joint angles -> QArm joints.  These are deliberately
        # simple, documented visualization gains rather than a calibrated IK map.
        self.abduction_to_base_scale = 0.50
        self.flexion_to_shoulder_scale = -0.50
        self.elbow_to_elbow_scale = 0.50

        self.sample_index = 0
        self.previous_target_time = float(self.samples[0]["target_time_s"])
        self.timer_period = 1.0 / 30.0
        self.timer = self.create_timer(self.timer_period, self.step)
        self.get_logger().info(
            f"Replaying {len(self.samples)} MLP predictions from {prediction_csv}"
        )

    @staticmethod
    def clamp(value: float, lower: float, upper: float) -> float:
        return max(lower, min(value, upper))

    def map_human_to_qarm(self, sample: dict) -> list[float]:
        shoulder_flexion = math.radians(
            float(sample["pred_shoulder_flexion_deg"])
        )
        shoulder_abduction = math.radians(
            float(sample["pred_shoulder_abduction_deg"])
        )
        elbow_flexion = math.radians(float(sample["pred_elbow_flexion_deg"]))

        command = self.home.copy()
        command[0] += self.abduction_to_base_scale * shoulder_abduction
        command[1] += self.flexion_to_shoulder_scale * shoulder_flexion
        command[2] += self.elbow_to_elbow_scale * elbow_flexion
        command[3] = 0.0  # Wrist motion is outside the current ML model.

        return [
            self.clamp(value, self.lower[index], self.upper[index])
            for index, value in enumerate(command)
        ]

    def advance_toward_target(self) -> None:
        for index, desired in enumerate(self.target):
            maximum_step = self.max_speed[index] * self.timer_period
            difference = desired - self.current[index]
            if abs(difference) <= maximum_step:
                self.current[index] = desired
            else:
                self.current[index] += math.copysign(maximum_step, difference)

    def publish(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = self.current
        self.publisher.publish(msg)

    def step(self) -> None:
        if self.sample_index >= len(self.samples):
            self.get_logger().info("Replay complete; holding final pose.")
            self.timer.cancel()
            self.publish()
            return

        sample = self.samples[self.sample_index]
        sample_time = float(sample["target_time_s"])
        required_step_s = max(
            1.0 / 30.0,
            (sample_time - self.previous_target_time) / max(self.playback_rate, 1e-6),
        )

        # Only advance to the next CSV prediction at its recorded sample rate.
        # Recreate the timer if the source sample time differs from 30 Hz.
        if abs(required_step_s - self.timer_period) > 1e-4:
            self.timer.cancel()
            self.timer_period = required_step_s
            self.timer = self.create_timer(self.timer_period, self.step)

        self.target = self.map_human_to_qarm(sample)
        self.previous_target_time = sample_time
        self.sample_index += 1
        self.advance_toward_target()
        self.publish()

        self.qarm_log_writer.writerow({
            "sample_index": self.sample_index - 1,
            "target_time_s": sample_time,
            "pred_shoulder_flexion_deg": sample["pred_shoulder_flexion_deg"],
            "pred_shoulder_abduction_deg": sample["pred_shoulder_abduction_deg"],
            "pred_elbow_flexion_deg": sample["pred_elbow_flexion_deg"],
            "joint1_published_rad": self.current[0],
            "joint2_published_rad": self.current[1],
            "joint3_published_rad": self.current[2],
        })
        self.qarm_log_file.flush()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = QArmMLPReplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(node, "qarm_log_file"):
            node.qarm_log_file.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
