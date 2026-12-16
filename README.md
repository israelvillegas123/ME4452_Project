Gazebo QArm Simulation and Language Command Interface

## Purpose

This directory documents the Gazebo extension of the human-motion prediction
project. The project estimates human upper-limb motion from video, predicts
future joint angles with machine learning, and retargets those predictions to a
simulated Quanser QArm.

The Gazebo implementation also provides a constrained English-language command
interface. A local language model chooses an approved high-level action. Python, not the language model, converts that action into bounded joint targets and
sends a ROS 2 trajectory command.

> **Safety and scope:** This is a simulation and visualization prototype. It is
> not a hardware controller, an autonomous manipulation system, or a validated
> physical digital twin.

## System Architecture

flowchart TD

    A[Human-motion videos] --> B[Pose2Sim joint-angle extraction]
    B --> C[Quality control and continuous segments]
    C --> D[Filtering and per-segment baseline removal]
    D --> E[27-feature time windows]
    E --> F[Model comparison]
    F --> G[Ridge prediction CSV]
    G --> H[RViz replay]
    H --> I[/joint_states]
    J[English prompt] --> K[Local Qwen via Ollama]
    K --> L[Approved action label]
    L --> M[Safety-bounded joint target]
    M --> N[JointTrajectory controller]
    N --> O[Gazebo Quanser QArm]
    O --> P[/joint_states feedback]

The two replay paths have different purposes:

| Path | Purpose | Command interface |
|---|---|---|
| RViz replay | Fast visual retargeting of a prediction CSV | `/joint_states` |
| Gazebo replay | Controlled simulation with the Quanser CAD mesh and joint controller | `/joint_trajectory_controller/joint_trajectory` |

## Current Human-Motion ML Pipeline

1. Multi-view videos are processed with Pose2Sim to obtain shoulder flexion,
   shoulder abduction, and elbow flexion.
2. Quality control identifies implausible frame-to-frame discontinuities.
3. Each trial is split into continuous segments; segments shorter than five
   seconds are discarded.
4. Causal rolling filtering reduces jitter, and each segment is converted to
   relative joint angles by subtracting its initial baseline.
5. Nine prior frames of three angles form 27 input features.
6. The target is eight frames (0.267 s at 30 Hz) in the future.
7. Trials 2–7 train the models, trial 8 validates model choices, and trial 9
   is the held-out test trial.

The dataset contained 20 usable continuous segments, 8,204 usable samples, and
7,884 supervised windows. Ridge regression was the selected model because it
had the lowest mean held-out RMSE.

| Model | Mean held-out RMSE (deg) |
|---|---:|
| Persistence baseline | 24.72 |
| Ridge regression | **17.63** |
| MLP (27-32-16-3) | 19.98 |
| Random Forest | 22.61 |
| Gradient Boosting | 22.69 |

The Ridge prediction trajectory is exported as:

```text
src/qarm_description/data/ridge_replay_trajectory.csv
```

## Gazebo Simulation Architecture

The active Gazebo robot is based on the Quanser QArm CAD meshes. The simulated
arm is controlled through `gz_ros2_control` and a ROS 2
`joint_trajectory_controller`.

Human-motion angles are conceptually retargeted as follows:

| Human angle | QArm joint | Current treatment |
|---|---|---|
| Shoulder abduction | `YAW_JOINT` | Base yaw command |
| Shoulder flexion | `SHOULDER` | Shoulder pitch command |
| Elbow flexion | `ELBOW` | Elbow pitch command |
| Wrist motion | `WRIST` | Held at zero; not predicted by the current ML model |

The QArm has four arm degrees of freedom. The current ML analysis deliberately
uses only three upper-limb angles because they form the minimum mapping to the
base, shoulder, and elbow of the QArm and keep the learning problem feasible
with the available trial count.

## Requirements

This setup assumes a ROS 2 Humble development container with Gazebo Fortress
and the Gazebo ROS 2 control packages installed:

```bash
sudo apt update
sudo apt install -y \
  ros-humble-ros-gz-sim \
  ros-humble-gz-ros2-control \
  ros-humble-gz-ros2-control-demos \
  ros-humble-joint-trajectory-controller
```

The language commander additionally expects Ollama to be available and the
configured local model to exist (currently `qwen3:4b-instruct`).

## Build and Run Gazebo

Open two terminals in the ROS 2 development container.

### Terminal 1: launch the simulation

```bash
cd /workspaces/qarm_ros2_llm
source /opt/ros/humble/setup.bash
colcon build --packages-select qarm_description --symlink-install
source install/setup.bash
ros2 launch qarm_description quanser_qarm_gazebo.launch.py
```

Wait for Gazebo to open and for the controller spawners to complete.

### Terminal 2: verify the controller state

```bash
cd /workspaces/qarm_ros2_llm
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 control list_controllers
```

Expected active controllers:

```text
joint_state_broadcaster       active
joint_trajectory_controller  active
```

### Terminal 2: command a direct test trajectory

This is useful before starting the language commander.

```bash
ros2 topic pub --once /joint_trajectory_controller/joint_trajectory \
  trajectory_msgs/msg/JointTrajectory \
  "{joint_names: ['YAW_JOINT', 'SHOULDER', 'ELBOW', 'WRIST'], points: [{positions: [0.60, -0.60, 0.70, 0.50], time_from_start: {sec: 5, nanosec: 0}}]}"
```

Return the arm to its neutral pose:

```bash
ros2 topic pub --once /joint_trajectory_controller/joint_trajectory \
  trajectory_msgs/msg/JointTrajectory \
  "{joint_names: ['YAW_JOINT', 'SHOULDER', 'ELBOW', 'WRIST'], points: [{positions: [0.0, 0.0, 0.0, 0.0], time_from_start: {sec: 5, nanosec: 0}}]}"
```

## Run the English-Language Commander

With Gazebo still running, use Terminal 2:

```bash
cd /workspaces/qarm_ros2_llm
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run qarm_description qarm_gazebo_llm_commander.py
```

Examples:

```text
home
ready
Please extend the simulated QArm forward safely.
Turn the arm left.
Turn the arm right.
```

The commander accepts only these approved action labels:

| Action | QArm target `[YAW_JOINT, SHOULDER, ELBOW, WRIST]` in radians |
|---|---|
| `HOME` | `[0.00, 0.00, 0.00, 0.00]` |
| `READY` | `[0.00, -0.35, 0.55, 0.00]` |
| `REACH_FORWARD` | `[0.00, -0.60, 0.70, 0.00]` |
| `TURN_LEFT` | `[0.60, -0.45, 0.60, 0.25]` |
| `TURN_RIGHT` | `[-0.60, -0.45, 0.60, -0.25]` |
| `STOP` | Holds the current target; no new trajectory is sent |

The local language model returns only an action label. It does **not** generate
raw joint commands. This deterministic action-to-pose mapping is intentional:
it creates a visible safety boundary between language interpretation and robot
motion.

## Key Files

| File or directory | Role |
|---|---|
| `src/qarm_description/launch/quanser_qarm_gazebo.launch.py` | Launches Gazebo, robot state publisher, the QArm spawn process, and ROS 2 controller spawners. |
| `src/qarm_description/urdf/quanser_qarm_gazebo.urdf` | Active Gazebo QArm description: links, joints, CAD mesh references, limits, ROS 2 control interfaces, and Gazebo control plugin. |
| `src/qarm_description/urdf/quanser_qarm_source.urdf` | Reference copy of the source QArm description. Preserve it for provenance. |
| `src/qarm_description/urdf/qarm.urdf` | Earlier simple primitive-shape RViz model. |
| `src/qarm_description/urdf/qarm_gazebo.urdf` | Earlier preliminary Gazebo model; not the preferred active robot description. |
| `src/qarm_description/urdf/quanser_gripper_source.urdf` | Reference gripper geometry. It is not yet attached to the active QArm model. |
| `src/qarm_description/meshes/quanser_qarm/` | QArm CAD mesh files used by the active Gazebo model. |
| `src/qarm_description/meshes/quanser_gripper/` | Prepared gripper mesh files for a future fixed or actuated attachment. |
| `src/qarm_description/config/quanser_qarm_controllers.yaml` | Names and configures the joint-state broadcaster and joint-trajectory controller. |
| `src/qarm_description/qarm_gazebo_llm_commander.py` | English prompt → local Qwen/Ollama → approved action → safe `JointTrajectory` command. |
| `src/qarm_description/qarm_llm_commander.py` | Legacy direct `/joint_states` commander. Do not use this node to control Gazebo. |
| `src/qarm_description/qarm_mlp_replay.py` | RViz-only prediction replay node. It publishes `/joint_states`. |
| `src/qarm_description/data/ridge_replay_trajectory.csv` | Held-out Ridge prediction trajectory for replay/retargeting. |
| `src/qarm_description/data/ridge_qarm_replay_log.csv` | Logged RViz mapped/published QArm positions. |
| `src/qarm_description/CMakeLists.txt` | Installs package scripts, launch files, URDFs, configuration, and meshes. |
| `src/qarm_description/package.xml` | Declares ROS 2 package metadata and dependencies. |

## File Types

| Type | Meaning in this project |
|---|---|
| `.urdf` | XML robot description containing links, joints, collision geometry, visual geometry, joint limits, and control tags. |
| `.xml` | General markup format; URDF is a robotics-specific XML format. |
| `.stl` | CAD triangle mesh used to render the QArm and gripper geometry. |
| `.yaml` | Human-readable ROS 2 controller configuration. |
| `.csv` | Numeric trial data, model windows, predictions, and replay trajectories. |
| `.py` | Python ROS 2 nodes, ML scripts, and preprocessing tools. |
| `.txt` | Plain-text notes or logs; not a primary Gazebo runtime configuration format. |

## RViz Prediction Replay

The RViz replay is useful for a fast visual demonstration of a model prediction.
It is distinct from Gazebo and should be described as a visualization/
retargeting demonstration rather than physics validation.

Terminal 1:

```bash
cd /workspaces/qarm_ros2_llm
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch qarm_description rsp.launch.py
```

Terminal 2:

```bash
source /opt/ros/humble/setup.bash
source /workspaces/qarm_ros2_llm/install/setup.bash

ros2 run qarm_description qarm_mlp_replay.py --ros-args \
  -p prediction_csv:=/workspaces/qarm_ros2_llm/src/qarm_description/data/ridge_replay_trajectory.csv
```

## Gazebo Camera and Recording Guidance

For a clear replay video:

1. Select `quanser_qarm` in the Gazebo Entity Tree.
2. Hover over the 3D view and press `F` to focus on the arm.
3. Zoom out slightly and orbit to an elevated front-side view.
4. Keep the full base, shoulder, elbow, and end-effector visible.
5. Avoid a top-down view because it obscures pitch motion.

## Current Limitations and Next Steps

- The QArm CAD mesh and four primary arm joints are active in Gazebo.
- The gripper geometry has been copied into the project but is not yet mounted
  to the active QArm or controlled as an actuator.
- The selected Ridge model has been replayed in RViz. An automated
  Ridge-to-Gazebo trajectory-replay node is the next integration step.
- The simulation uses a robot-description-based approximation. Its behavior
  should not be presented as experimentally validated hardware dynamics.
- Current camera framing is a visualization view, not a calibrated physical
  camera model.
- The language interface is constrained action selection, not autonomous task
  planning or unrestricted robot control.
- The official gripper mesh assets were evaluated for Gazebo integration. Because the available separate gripper URDF did not include a verified QArm end-effector mounting transform or calibrated gripper actuation model, the final simulation retained the validated four-DOF QArm body. Gripper mounting and grasp dynamics are identified as future work.

## Recommended Final Demonstration

1. Launch the clean Gazebo QArm world.
2. Show `joint_trajectory_controller` is active.
3. Demonstrate one English prompt, such as “Please extend the simulated QArm
   forward safely.”
4. Record a short Ridge-prediction replay after the Gazebo replay node is
   complete.
5. Place the replay next to the held-out human trial and label it as a
   qualitative retargeting demonstration.
   
<img width="624" height="563" alt="Screenshot 2026-12-16 at 2 45 58 AM" src="https://github.com/user-attachments/assets/1f56ab2f-383b-419b-8071-93b2853ef3d0" />

Figure 1. 4D0F QArm model in Gazebo simulation environment. 

Preliminary demo video using 4DOF QArm robot arm, Gazebo simulation model on Mac, and Qwen/Ollama machine learning model to convert English text into joint commands for QArm: https://youtu.be/gY3Gnn0r_Gs 

## Q&A
# Q1 - What does the actual conversion of commands? 
The actual conversion is done by a Python node, not the LLM. For example, a user may ask "turn the QArm 45 deg CW."
The Qwen/Ollama model inteprets this as a REACH_FORWARD action. Python then safely maps this into a 4x1 vector in radians based on the QArm datasheet model specifications as joint limits, defined as yaw_joint, shoulder, elbow, and wrist. The ROS2JointTracetory is fed into the Gazebo joint controller. The Gazebo simulation model then makes the QArm model move. 

# Q2 - What does each layer do? 
| Layer | Current component | Actual role |
|---|---|---|
| Language interpretation | Local Qwen model through Ollama | Converts flexible English into one allowed action label. |
| Validation | `QArmAction` Pydantic schema | Rejects outputs that are not one of the approved action names. |
| Command conversion / safety layer | `qarm_gazebo_llm_commander.py` | Maps an approved action to known, bounded joint positions. |
| Trajectory generation | `publish_pose()` | Creates a ROS 2 `JointTrajectory` message with joint names, target positions, and a 3-second motion duration. |
| Low-level control | `joint_trajectory_controller` | Interpolates and sends position commands to the simulated joints. |
| Simulation | Gazebo + `gz_ros2_control` | Simulates the QArm links, joints, gravity, and state feedback. |

# Q3 - What is the python workflow / pipeline? 
command_from_prompt()
    ↓
interpret_prompt()
    ↓
Ollama response: {"action": "REACH_FORWARD"}
    ↓
publish_pose("REACH_FORWARD")
    ↓
self.poses["REACH_FORWARD"]
    ↓
JointTrajectory message
    ↓
/joint_trajectory_controller/joint_trajectory

# Q4 - Is there a task planner? 
Not as of yet. The current system uses a constrained language-command interpreter and action dispatcher/interface with deterministic trajectory generation, not a full task planner. The closes thing to a task planner in the current system is 
self.poses = {
    "HOME": ...,
    "READY": ...,
    "REACH_FORWARD": ...,
    "TURN_LEFT": ...,
    "TURN_RIGHT": ...,
}
The ML model chooses one approved pose at a time. It does not reason through a multi-step objective, check object locations, plan collision-free paths, or react to failed grasps. In the future, a task planner / task-planning layer would accept a command such as "Pick up the red block and place it in the green zone." It would then follow the following sequence: 

HOME
→ READY
→ move above pickup location
→ lower end effector
→ close gripper
→ verify grasp
→ move above drop zone
→ open gripper
→ HOME

This would be designed through a FSM. The LLM would then translate English into a high-level goal such as {"task": "PICK_AND_PLACE", "object": "red_cube", "destination": "green_zone"}. The role of the planner is to choose the motion sequence, verify the state, and handle handle failures. In essence, the LLM is the UI while the the task planner does the actual coding and background work. 

# Q5 - What does the LLM model actually do? 
The LLM's role is English sentence -> user intent / approved action label. It does not: 
- calculate inverse kinematics
- generate raw motor angles
- generate a full trajectory
- control joint velocity in real time
- observe Gazebo state
- plan collision-free motion
- decide whether a grasp succeeded
- control the physical QArm
