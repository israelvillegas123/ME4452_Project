#!/usr/bin/env python3
"""Launch the Quanser QArm in Gazebo Fortress with ros2_control."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    qarm_share = Path(get_package_share_directory("qarm_description"))
    ros_gz_share = Path(get_package_share_directory("ros_gz_sim"))

    urdf_path = qarm_share / "urdf" / "quanser_qarm_gazebo.urdf"
    robot_description = urdf_path.read_text()

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": robot_description,
            "use_sim_time": True,
        }],
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(ros_gz_share / "launch" / "gz_sim.launch.py")
        ),
        launch_arguments={
            "gz_args": "-r empty.sdf",
        }.items(),
    )

    spawn_qarm = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                output="screen",
                arguments=[
                    "-world", "empty",
                    "-file", str(urdf_path),
                    "-name", "quanser_qarm",
                ],
            )
        ],
    )

    joint_state_broadcaster = TimerAction(
        period=8.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                output="screen",
                arguments=[
                    "joint_state_broadcaster",
                    "--controller-manager", "/controller_manager",
                ],
            )
        ],
    )

    joint_trajectory_controller = TimerAction(
        period=10.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                output="screen",
                arguments=[
                    "joint_trajectory_controller",
                    "--controller-manager", "/controller_manager",
                ],
            )
        ],
    )

    return LaunchDescription([
        robot_state_publisher,
        gazebo,
        spawn_qarm,
        joint_state_broadcaster,
        joint_trajectory_controller,
    ])