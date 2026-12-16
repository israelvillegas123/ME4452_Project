#!/usr/bin/env python3
"""English-language, safety-bounded QArm commands for Gazebo.

Ollama selects a named action only. This node—not the LLM—maps that action
to vetted QArm joint targets and publishes a JointTrajectory command.
"""

import json
import threading
import time
from typing import Literal
from urllib import request

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from pydantic import BaseModel


class QArmAction(BaseModel):
    action: Literal[
        "HOME",
        "READY",
        "REACH_FORWARD",
        "TURN_LEFT",
        "TURN_RIGHT",
        "STOP",
    ]


class QArmGazeboLLMCommander(Node):
    def __init__(self):
        super().__init__("qarm_gazebo_llm_commander")

        self.publisher = self.create_publisher(
            JointTrajectory,
            "/joint_trajectory_controller/joint_trajectory",
            10,
        )

        self.ollama_url = "http://192.168.65.254:11434/api/generate"
        self.ollama_model = "qwen3:4b-instruct"

        self.joint_names = ["YAW_JOINT", "SHOULDER", "ELBOW", "WRIST"]

        # Conservative, verified poses in radians.
        self.poses = {
            "HOME":          [0.00,  0.00, 0.00, 0.00],
            "READY":         [0.00, -0.35, 0.55, 0.00],
            "REACH_FORWARD": [0.00, -0.60, 0.70, 0.00],
            "TURN_LEFT":     [0.60, -0.45, 0.60, 0.25],
            "TURN_RIGHT":    [-0.60, -0.45, 0.60, -0.25],
        }

        self.system_instruction = """
You control a simulated Quanser QArm through an approved action library.
Choose exactly one action based on the user's English request.

Required interpretation rules:
- Requests containing "reach", "forward", or "extend" mean REACH_FORWARD,
  even when the request also says "safe".
- Requests containing "left" mean TURN_LEFT.
- Requests containing "right" mean TURN_RIGHT.
- Requests containing "home", "neutral", "rest", or "upright" mean HOME.
- Requests containing "ready" mean READY.
- Requests containing "stop", "freeze", or "hold" mean STOP.

Allowed actions:
- HOME: return arm to neutral upright configuration.
- READY: conservative ready posture.
- REACH_FORWARD: extend forward conservatively.
- TURN_LEFT: positive-yaw turn.
- TURN_RIGHT: negative-yaw turn.
- STOP: do not send a new motion command.

Examples:
User: "Extend the arm forward safely." -> {"action":"REACH_FORWARD"}
User: "Turn the arm left." -> {"action":"TURN_LEFT"}
User: "Return to the upright resting position." -> {"action":"HOME"}

Return only JSON matching the requested schema. Never output joint angles.
"""

        self.get_logger().info(
            "Gazebo QArm language commander ready. Commands are safety-bounded."
        )

    def publish_pose(self, action: str, duration_s: float = 3.0):
        if action == "STOP":
            self.get_logger().info("STOP selected: holding current controller target.")
            return

        target = self.poses[action]

        message = JointTrajectory()
        message.joint_names = self.joint_names

        point = JointTrajectoryPoint()
        point.positions = target
        point.time_from_start = Duration(
            sec=int(duration_s),
            nanosec=int((duration_s % 1.0) * 1_000_000_000),
        )

        message.points = [point]
        self.publisher.publish(message)
        self.get_logger().info(f"Commanded {action}: {target}")

    def interpret_prompt(self, user_prompt: str) -> str:
        # Reliable local commands, even if Ollama is unavailable.
        local_commands = {
            "home": "HOME",
            "go home": "HOME",
            "return home": "HOME",
            "ready": "READY",
            "ready pose": "READY",
            "reach forward": "REACH_FORWARD",
            "move forward": "REACH_FORWARD",
            "turn left": "TURN_LEFT",
            "move left": "TURN_LEFT",
            "turn right": "TURN_RIGHT",
            "move right": "TURN_RIGHT",
            "stop": "STOP",
        }

        normalized = user_prompt.strip().lower().rstrip(".!")
        if normalized in local_commands:
            return local_commands[normalized]

        payload = {
            "model": self.ollama_model,
            "system": self.system_instruction,
            "prompt": user_prompt,
            "format": QArmAction.model_json_schema(),
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        }

        request_data = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            self.ollama_url,
            data=request_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with request.urlopen(http_request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))

        return QArmAction.model_validate_json(result["response"]).action

    def command_from_prompt(self, user_prompt: str):
        try:
            action = self.interpret_prompt(user_prompt)
            self.get_logger().info(f"Prompt interpreted as: {action}")
            self.publish_pose(action)
        except Exception as exc:
            self.get_logger().error(
                f"Command not sent. Ollama interpretation failed: {exc}"
            )


def spin_node(node):
    rclpy.spin(node)


def main(args=None):
    rclpy.init(args=args)
    node = QArmGazeboLLMCommander()

    threading.Thread(target=spin_node, args=(node,), daemon=True).start()
    time.sleep(0.5)

    print("\nQArm Gazebo language commander")
    print("Examples: home, ready, reach forward, turn left, turn right")
    print("Type exit to quit.\n")

    try:
        while rclpy.ok():
            prompt = input("English QArm command: ").strip()
            if prompt.lower() == "exit":
                break
            if prompt:
                node.command_from_prompt(prompt)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()