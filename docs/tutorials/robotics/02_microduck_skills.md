# Tutorial 02 - MicroDuck Motor Skills

## 1. Overview

In the previous tutorial, we learned how to control MicroDuck usign velocity, head and body commands.

In this tutorial, we will explore its pretrained motor skills and learn how to combine them into more complex behaviours.

By the end of this tutorial, you will be able to:

- Identify the available motor skills.
- Execute skills using ROS 2 services.
- Monitor the active motor policy.
- Request skills from Python.
- Detect motor policy transitions.
- Combine multiple skills into a sequence.
- Evaluate the execution of motor skills.

---

## 2. MicroDuck Motor Skills

MicroDuck uses different pretrained neural network policies to perform different types of movements.

Instead of programming the trajectory of each individual joint, we can request a particular motor skill.

### 2.1. Available Skills

Depending on the installed policy set, MicroDuck may provide the following capabilities:

| Skill | Description | ROS 2 interface |
|---|---|---|
| Walking | Locomotion and rotation | `/cmd_vel` |
| Idle standing | Maintain standing posture | `/cmd_vel` with zero velocity |
| Sit | Sit down | `/microduck/sit` |
| Stand up | Return from sitting | `/microduck/stand` |
| Left kick | Kick using the left foot | `/microduck/skill/kick_left` |
| Right kick | Kick using the right foot | `/microduck/skill/kick_right` |
| Ground pick | Perform a ground-picking movement | `/microduck/skill/ground_pick` |
| Roulade | Perform a rolling movement | `/microduck/skill/roulade` |

### 2.2. Control Architecture

```mermaid
flowchart TD

    A["High-Level Controller"]

    A --> B["Velocity Commands"]
    A --> C["Skill Requests"]

    B --> D["Locomotion Policy"]

    C --> E["Motor Skill Selection"]

    E --> F["Sit / Stand Policy"]
    E --> G["Ground Pick Policy"]
    E --> H["Kick Policy"]
    E --> I["Roulade Policy"]

    D --> J["Joint Targets"]
    F --> J
    G --> J
    H --> J
    I --> J

    J --> K["MuJoCo Simulation"]

    K --> L["Robot State"]
    L --> A
```

> [!IMPORTANT]
> 
> Motor skills are low-level motor capabilities.
> They do not automatically provide object detection, navigation or task planning.

For example, the ground-pìcking skill does not decide which object to pick up or how to reach it.

---

## 3. Exploring the Available Skills

#### Terminal 1 - Launch MicroDuck

Open an Ubuntu terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run sim scene:=flat camera:=false
```
Adjust the repository path if necessary.

#### Terminal 2 - Discover services

Open another Ubuntu terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42
```
List the available MicroDuck services:

```bash
pixi run ros2 service list | grep microduck
```
To display the services and their message types:

```bash
pixi run ros2 service list -t
```
Inspect a particular service:

```bash
pixi run ros2 service type /microduck/skill/ground_pick
```
Motor skill services use the following interface:

```text
std_srvs/srv/Trigger
```
Inspect its definition:

```bash
pixi run ros2 interface show std_srvs/srv/Trigger
```
Expected definition:

```text
---
bool success
string message
```
The service receives an empty request and returns whether the request was succesful, together with a message.

> [!NOTE]
> 
> A successful response indicates that the skill request was accepted. It does not necessarily mean that the movement has already finished.

### 3.1. Inspecting the downloaded policies

The upstream installation downloads a policy set containing ONNX models and a policy manifest.

Search for the manifest:

```bash
find "$HOME/microduck-policies" -name manifest.json
```
If you installed the policies elsewhere, modify the path.

Inspect the corresponding `manifest.json` to identify:

- Available policy names.
- ONNX model files.
- Policy configurations.
- Skill durations, when defined.
- Command encodings.
- Supported capabilities.

The manifest is especially useful when working with laternative policy sets or developing new motor skills.

---

## 4. Executing Motor Skills Manually

Before requesting a motor skill, stop keyboard teleoperation and any other controller publishing velocity commands.

Send a zero-velocity command:

```bash
pixi run ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
```

#### Terminal 3 - Monitor the current policy

Open another terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run ros2 topic echo /microduck/policy_state
```
Keep this terminañ running while testing the motor skills.

### 4.1. Sitting and standing

Request the sitting skill:

```bash
pixi run ros2 service call /microduck/sit std_srvs/srv/Trigger
```
Wait until MicroDuck finishes sitting.

Request the standing skill:

```bash
pixi run ros2 service call /microduck/stand std_srvs/srv/Trigger
```
Observe the policy transitions. A typical sequence is:

```mermaid
stateDiagram-v2

    [*] --> Walk

    Walk --> Sit: Request sit

    Sit --> Rise: Request stand

    Rise --> Walk: Movement completed
```
The `walk` policy can also maintain the robot standing when the velocity command is zero.

### 4.2. Ground-picking skill

Make sure MicroDuck is standing before continuing. Execute:

```bash
pixi run ros2 service call /microduck/skill/ground_pick std_srvs/srv/Trigger
```
MicroDuck should perform its pretrained ground-picking movement. Monitor the policy state during execution.

An expected transition is:

```text
walk
ground_pick
walk
```

