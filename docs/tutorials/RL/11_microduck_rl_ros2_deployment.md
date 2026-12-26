# Tutorial 11 - MicroDuck Reinforcement Learning Deployment with ROS 2

## Table of Contents

- [1. Overview](#1-overview)
- [2. Verify the MicroDuck ROS 2 Integration](#2-verify-the-microduck-ros-2-integration)
- [3. Deployment Architecture](#3-deployment-architecture)
- [4. Export the Learned Policy to ONNX](#4-export-the-learned-policy-to-onnx)
- [5. Implement the ROS 2 Policy Node](#5-implement-the-ros-2-policy-node)
- [6. Connect the MuJoCo Environment to ROS 2](#6-connect-the-mujoco-environment-to-ros-2)
- [7. Execute and Monitor the Complete System](#7-execute-and-monitor-the-complete-system)
- [8. Deployment Validation](#8-deployment-validation)

---

## 1. Overview

In previous tutorials, MicroDuck learned different navigation behaviours using reinforcement learning in MuJoCo.

The learned policies were executed directly from Python using Stable-Baselines3.

In this tutorial, we will deploy these policies through ROS 2, separating the simulation environment, perception system and high-level decision-making process.

```mermaid
flowchart TD

    A["MuJoCo Environment"]

    A --> B["RGB-D Perception"]

    B --> C["ROS 2 Observations"]

    C --> D["ROS 2 RL Policy Node"]

    D --> E["ONNX Policy Inference"]

    E --> F["Navigation Commands"]

    F --> G["ROS 2 Communication"]

    G --> H["MicroDuck Motor Policy"]

    H --> A
```
The deployment will support:

- Continuous visual navigation policies.
- Discrete skill selection policies.
- Policies trained using different reward functions.
- Policies trained through curriculum learning.

The observation and action formats used during training will remain unchanged.

### Learning Objectives

- Export a trained Stable-Baselines3 policy to ONNX.
- Verify equivalence between the original and exported policies.
- Implement a native ROS 2 policy inference node.
- Connect the existing MuJoCo environment to ROS 2.
- Publish and subscribe to navigation commands.
- Monitor and validate distributed policy execution.
- Prepare the navigation architecture for future HRI applications.

This tutorial focuses on deployment in simulation, not direct deployment on the physical robot. 

### Environment Setup

Open an Ubuntu or WSL2 terminal:

```bash
cd ~/RL_HRI

export HRI_ROOT="$(pwd)"

export RL_DIR="$HRI_ROOT/reinforcement_learning/python_rl"
```

Locate the MicroDuck RL installation:

```bash
if [ -d "$HRI_ROOT/external/microduck_rl" ]; then
    export MICRODUCK_RL="$HRI_ROOT/external/microduck_rl"
else
    export MICRODUCK_RL="$HRI_ROOT/microduck_rl"
fi
```

Locate the ROS 2 integration:

```bash
if [ -d "$HRI_ROOT/external/microduck_ros2" ]; then
    export MICRODUCK_ROS2="$HRI_ROOT/external/microduck_ros2"
else
    export MICRODUCK_ROS2="$HRI_ROOT/microduck_ros2"
fi
```

Define the reinforcement learning execution function:

```bash
run_rl() {
    uv run \
        --with gymnasium \
        --with stable-baselines3 \
        --with tensorboard \
        --with matplotlib \
        --with onnx \
        --with onnxruntime \
        --with 'websockets>=14' \
        "$@"
}
```

Set the scene used during visual navigation training:

```bash
export VISUAL_SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_visual.xml"
```

Reuse the previous motor policy:

```bash
export MICRODUCK_POLICY="/absolute/path/to/velstand.onnx"
```

---

## 2. Verify the MicroDuck ROS 2 Integration

Before connecting a learned navigation policy, verify that the existing MicroDuck ROS 2 integration works correctly.

The following repository provides the ROS 2 simulation and motor policy integration:

> [MicroDuck ROS 2](https://github.com/Arjunros/microduck_ros2)

### 2.1. Launch the Original ROS 2 Simulation

Open a terminal:

```bash
cd "$MICRODUCK_ROS2"

pixi run sim
```
Open a second terminal:

```bash
cd "$MICRODUCK_ROS2"

pixi run ros2 topic list
```
Depending on the installed repository version and enabled components, topics may include:
