
# Step 05 — ROS 2 Integration

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Installation](#3-installation)
- [3. Launch the Simulation](#4-launch-the-simulation)
- [4. Control MicroDuck](#5-control-microduck)
- [5. Verify ROS 2 Communication](#6-verify-ros-2-communication)
- [6. Troubleshooting](#7-troubleshooting)
- [7. Completion Checklist](#8-completion-checklist)

---


## 1. Overview

This tutorial integrates MicroDuck with ROS 2 using MuJoCo and pretrained reinforcement learning policies.

MicroDuck-RL-HRI builds upon the following community-developed project:

[MicroDuck ROS 2 Integration](https://github.com/Arjunros/microduck_ros2)

The integration provides the communication and control infrastructure required to connect MicroDuck with external robotic applications, including future Human-Robot Interaction environments in Godot.

<p align="center">
    <img src="../images/05_ros2/microduck_mujoco.png"
         alt="MicroDuck ROS 2 simulation"
         width="750">
</p>

<p align="center">
    <i>MicroDuck running in MuJoCo through ROS 2.</i>
</p>

### Integration Architecture

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 400
    padding: 20
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD

    A["<b>External Controller</b><br/>Keyboard · Future Godot"]

    A -->|Velocity Commands| B["<b>MicroDuck ROS 2</b><br/>ONNX Policy Execution"]

    B <-->|Robot State and Motor Commands| C["<b>MuJoCo</b><br/>Physics Simulation"]

    C --> D["<b>ROS 2 Interfaces</b><br/>Joint States · Sensors · TF"]

    D --> E["<b>External Applications</b>"]

    classDef control fill:#263238,color:#ffffff,stroke:#607d8b
    classDef policy fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef application fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A control
    class B policy
    class C simulation
    class D communication
    class E application
```

> [!NOTE]
> This tutorial assumes previous knowledge of ROS 2.
> It focuses on installation, simulation and robot control.

---

## 2. Installation

MicroDuck-RL-HRI provides two installation methods:

- Automated installation using the provided Bash script.
- Manual installation for development and troubleshooting.

Choose one of the following methods.

### 3.1. Automated Installation (Recommended)

Navigate to the MicroDuck-RL-HRI repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```
Execute the installation script:

```bash
bash scripts/linux/install_microduck_ros2.sh
```

The intended installation workflow includes:

1. Installing Pixi.
2. Downloading MicroDuck ROS 2.
3. Installing project dependencies.
4. Downloading robot assets and pretrained policies.
5. Building the ROS 2 packages.

The upstream repository will be stored inside:

```text
MicroDuck-HRI/
└── external/
    ├── microduck_rl/
    └── microduck_ros2/
```

> [!NOTE]
> The automated installation script is under development.
> If it fails or is unavailable, follow the manual installation.

### 2.2. Manual Installation (Alternative)

#### Install Pixi

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Reload the current shell environment:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
```

Verify the installation:

```bash
pixi --version
```

#### Download MicroDuck ROS 2

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```

```bash
mkdir -p external
cd external
```

```bash
git clone https://github.com/Arjunros/microduck_ros2.git
cd microduck_ros2
```

If the repository already exists, enter the existing directory
instead of cloning it again.

#### Install Dependencies

```bash
pixi install
```

Pixi installs ROS 2 and the dependencies specified by the
upstream project.

> [!IMPORTANT]
> A separate system-wide ROS 2 installation is not required
> for this workflow.

#### Download Robot Assets and Policies

```bash
pixi run fetch
```

This task downloads the robot assets and compatible pretrained
motor policies required by the simulation.

#### Build the ROS 2 Packages

```bash
pixi run build
```

The build should complete without failed packages.

<p align="center">
    <img src="../images/05_ros2/ros2_build.png"
         alt="MicroDuck ROS 2 build output"
         width="750">
</p>

<p align="center">
    <i>Successful compilation of the MicroDuck ROS 2 packages.</i>
</p>

### 3.3. Verify the Installation

Enter the MicroDuck ROS 2 repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```

List available Pixi tasks:

```bash
pixi task list
```

Verify ROS 2:

```bash
pixi run ros2 pkg list
```

Inspect MicroDuck-related packages:

```bash
pixi run ros2 pkg list | grep microduck
```

Record the upstream repository version:

```bash
git rev-parse HEAD
```

---

## 3. Launch the Simulation

Navigate to the MicroDuck ROS 2 repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
Launch the simulation:

```bash
pixi run sim
```

A MuJoCo window containing the MicroDuck robot should appear.

<p align="center">
    <img src="../images/05_ros2/microduck_simulation.png"
         alt="MicroDuck simulation in MuJoCo"
         width="750">
</p>

<p align="center">
    <i>MicroDuck simulation launched using the Pixi simulation task.</i>
</p>

Keep this terminal running while executing the commands
in the following sections.

> [!TIP]
> Use a separate Ubuntu terminal for each ROS 2 operation.

To stop the simulation, press `Ctrl + C` in the corresponding
terminal.

---

## 4. Control MicroDuck

### 4.1. Keyboard Control

Open a second Ubuntu terminal:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
Execute:

```bash
pixi run keyboard
```

Follow the keyboard controls displayed in the terminal.

Test the available movement commands:

- Forward movement.
- Backward movement.
- Rotation.
- Stop.

<p align="center">
    <img src="../images/05_ros2/keyboard_control.png"
         alt="MicroDuck keyboard control"
         width="650">
</p>

<p align="center">
    <i>Keyboard-based control of the simulated MicroDuck robot.</i>
</p>

### 4.2. COntrol Using ROS 2 Topics

Open another Ubuntu terminal and enter the project:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
Inspect the velocity command topic:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

Verify its message type:

```bash
pixi run ros2 topic type /cmd_vel
```

If the topic uses `geometry_msgs/msg/Twist`, publish a
continuous forward velocity command:

```bash
pixi run ros2 topic pub -r 10 \
    /cmd_vel geometry_msgs/msg/Twist \
    "{linear: {x: 0.2, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

To rotate the robot:

```bash
pixi run ros2 topic pub -r 10 \
    /cmd_vel geometry_msgs/msg/Twist \
    "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.3}}"
```

Stop the active publisher using `Ctrl + C`.

Then publish a zero-velocity command:

```bash
pixi run ros2 topic pub --once \
    /cmd_vel geometry_msgs/msg/Twist \
    "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

> [!IMPORTANT]
> Stop the keyboard controller before publishing manual velocity
> commands to avoid conflicting publishers.
>
> Verify the topic name and message type against the installed
> upstream version.

---

## 5. Verify ROS 2 Communication

The simulation must remain running during these tests.

### 5.1. Nodes, Topics and Services

List active nodes:

```bash
pixi run ros2 node list
```

List available topics:

```bash
pixi run ros2 topic list
```

Display topic names and message types:

```bash
pixi run ros2 topic list -t
```

List available services:

```bash
pixi run ros2 service list -t
```

The available interfaces depend on the simulation configuration
and upstream repository version.

### 5.2. Joint States

Inspect the robot joint states:

```bash
pixi run ros2 topic echo /joint_states
```

Measure the publication frequency:

```bash
pixi run ros2 topic hz /joint_states
```

The joint states will be particularly important for future
MicroDuck visualization in Godot.

### 5.3. Velocity Commands

Inspect incoming velocity commands:

```bash
pixi run ros2 topic echo /cmd_vel
```

While this command is running, execute the keyboard controller
in another terminal and send movement commands.

Verify that the corresponding velocity values are received.

### 5.4. Additional Robot Interfaces

Inspect the available sensor and transformation topics:

```bash
pixi run ros2 topic list -t
```

Depending on the configuration, these may include:

| Interface | Purpose |
| :--- | :--- |
| `/joint_states` | Robot joint information |
| `/cmd_vel` | Velocity commands |
| `/imu/data` | Inertial measurements |
| `/odom` | Robot odometry |
| `/tf` | Dynamic transformations |
| `/tf_static` | Static transformations |
| Camera topics | Simulated camera images |

Always verify the actual topic names before subscribing.

### 5.5. Visualize the ROS 2 Graph

If `rqt_graph` is available in the Pixi environment:

```bash
pixi run rqt_graph
```

Alternatively:

```bash
pixi run ros2 run rqt_graph rqt_graph
```

Inspect the communication between the simulation,
policy and control nodes.

<p align="center">
    <img src="../images/05_ros2/rqt_graph.png"
         alt="MicroDuck ROS 2 communication graph"
         width="800">
</p>

<p align="center">
    <i>ROS 2 communication graph of the MicroDuck simulation.</i>
</p>

### 5.6. Verify Linux Dependencies

Return to the main repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```
Execute:

```bash
bash scripts/linux/check_dependencies.sh
```

> [!NOTE]
> ROSBridge will be installed in Step 06. Therefore, dependency
> checks related exclusively to ROSBridge may still fail.

---

## 6. Troubleshooting

### 6.1. Pixi Command Not Found

```bash
export PATH="$HOME/.pixi/bin:$PATH"
```

Verify:

```bash
pixi --version
```

### 6.2. Pixi Installation Times Out

If the official installation endpoint is unavailable, consult
the Pixi GitHub releases:

[Pixi Releases](https://github.com/prefix-dev/pixi/releases)

Check network connectivity:

```bash
curl -I --connect-timeout 15 https://github.com
```

### 6.3. ROS 2 Packages Are Missing

From the MicroDuck ROS 2 repository:

```bash
pixi install
pixi run fetch
pixi run build
```

Verify the available tasks:

```bash
pixi task list
```

### 6.4. Workspace Setup File Not Found

Possible error:

```text
install/setup.bash: No such file or directory
```

Verify that the build completed successfully:

```bash
pixi run build
```

Locate the generated workspace setup files:

```bash
find . -path "./.pixi" -prune -o -name "setup.bash" -print
```

The workspace location may depend on the upstream build task.

Use the environment provided by the Pixi tasks instead of
assuming a conventional ROS 2 workspace layout.

### 6.5. MicroDuck Does Not Move

Verify that the simulation is running:

```bash
pixi run ros2 node list
```

Verify the velocity command topic:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

Inspect incoming commands:

```bash
pixi run ros2 topic echo /cmd_vel
```

Check that:

- The motor policy has loaded successfully.
- Velocity commands are being published.
- The velocity command topic has an active subscriber.
- Joint states are being published.
- Multiple controllers are not publishing conflicting commands.
- The relevant nodes use compatible ROS 2 domain configurations.

### 6.6. MuJoCo Viewer Does Not Open

Verify graphical support:

```bash
glxinfo -B
```

```bash
echo $DISPLAY
echo $WAYLAND_DISPLAY
```

If graphical support is unavailable, follow the troubleshooting
instructions in Steps 01 and 02.

---

## 7. Completion Checklist

- [ ] Pixi is installed.
- [ ] MicroDuck ROS 2 has been downloaded.
- [ ] Project dependencies are installed.
- [ ] Robot assets and pretrained policies are available.
- [ ] ROS 2 packages have been built successfully.
- [ ] MicroDuck can be launched in MuJoCo.
- [ ] Keyboard control has been tested.
- [ ] Velocity commands have been tested.
- [ ] Joint states can be received.
- [ ] Available ROS 2 topics and services have been inspected.
- [ ] The upstream Git commit has been recorded.

### References

- [MicroDuck ROS 2 Integration](https://github.com/Arjunros/microduck_ros2)
- [MicroDuck ROS 2 Integration — Open Robotics Discourse](https://discourse.openrobotics.org/t/microduck-ros-2-integration-running-policies-in-mujoco-with-ros-2/59492)
- [MicroDuck RL](https://github.com/pollen-robotics/microduck_rl)
- [MicroDuck Description](https://github.com/adityakamath/microduck_description)
- [Pixi Documentation](https://pixi.sh/latest/)
- [RoboStack](https://robostack.github.io/)
- [ROS 2 Jazzy Documentation](https://docs.ros.org/en/jazzy/)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)

### Next Step

The next tutorial configures ROSBridge to enable communication
between ROS 2 inside Ubuntu and external applications running
on Windows, including Godot.

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← Reinforcement Learning with MJLab](04_reinforcement_learning.md) | [Main README](../../README.md) | [ROSBridge Installation →](06_rosbridge.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
