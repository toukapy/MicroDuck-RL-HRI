# Tutorial 08 - MicroDuck Reward Design

## Table of Contents

- [1. Overview](#1-overview)
- [2. Understanding Reward Design](#2-understanding-reward-design)
- [3. Define the Reward Functions](#3-define-the-reward-fucntions)
- [4. Implement the Reward Environment](#4-implement-the-reward-environment)
- [5. Train and Compare Reward Configurations](#5-train-and-compare-reward-configurations)
- [6. Evaluate the Learned Behaviours](#6-evaluate-the-learned-behaviours)
- [7. Reward Analysis and Further Experiments](#7-reward-analysis-and-further-experiments)

---

## 1. Overview

In the previous tutorials, MicroDuck learned to reach targets, avoid obstacles, navigate using visual information and select predefined navigation skills.

In this tutorial, we will investigate how different reward functions influence the behaviour of the learned navigation policy.

The simulation environment, observation space, motor policy and available navigation skills will remain unchanged.

Only the reward function will be modified between experiments.

```mermaid
flowchart TD

    A["MicroDuck Environment"]

    A --> B["PPO Skill Selection"]
    B --> C["Execute Navigation Skill"]
    C --> A

    A --> D["Target Progress"]
    A --> E["Collision Information"]
    A --> F["Obstacle Clearance"]
    A --> G["Command Smoothness"]

    D --> H["Reward Function"]
    E --> H
    F --> H
    G --> H

    H --> I["PPO Optimization"]
    I --> B
```

### Learning Objectives

- Understand the relationship between rewards and learned behaviour.
- Implement sparse and dense reward functions.
- Introduce safety-related penalties.
- Penalize abrupt changes in navigation commands.
- Perform controller reinforcement learning experiments.
- Identify unintended behaviours caused by inappropriate reward design.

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

Define the execution function:

```bash
run_rl() {
    uv run \
        --with gymnasium \
        --with stable-baselines3 \
        --with tensorboard \
        --with matplotlib \
        "$@"
}
```

Reuse the visual navigation scene:

```bash
export VISUAL_SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_visual.xml"
```

Reuse the motor policy:

```bash
echo "$MICRODUCK_POLICY"
```

If necessary, locate the ONNX file:

```bash
find "$MICRODUCK_RL" -name "*.onnx"
```

```bash
export MICRODUCK_POLICY="/absolute/path/to/velstand.onnx"
```

---

## 2. Understanding Reward Design

### 2.1. Objective of the Agent

We want MicroDuck to develop a navigation behaviour that satisfies several objectives:

- Reach the requested target.
- Avoid collisions.
- Maintain balancee.
- Avoid unnecessary movements.
- Generate reasonably smooth navigation commands.

These objectives are not necessarily equivalent.

For example, the shortest path towards a target may pass through an obstacle, while the safest path may require a longer detour.

### 2.2. Sparse and Dense Rewards

#### Sparse Task Reward

The robot receives the main task reward only when an important event occurs.

For example:

```text
Target reached: +5

Collision: -5

Robot falls: -5
```
This formulation is simple but may make learning difficult because successful events can be infrequent during early training.

We will also include a small time cost to discourage unnecessarily long episodes.

#### Dense Reward

Additional feedback is provided at each navigation step.

For example:

```text
Moving towards the target: positive reward

Moving away from the target: negative reward
```
Dense rewards can help guide exploration, but inappropriate shaping terms may encourage unintended behaviours.

### 2.3. Multi-Objective Reward Function

The reward will be expressed as a weighted combination of several components:

```math
R_t =
w_p r_{progress}
+ w_o r_{proximity}
+ w_s r_{smoothness}
+ r_{time}
+ r_{terminal}
```
Where:

| Symbol | Meaning |
| --- | --- |
| `w_p` | Target progress weight |
| `w_o` | Obstacle proximity weight |
| `w_s` | Command smoothness weight |
| `r_time` | Time penalty |
| `r_terminal` | Success or failure reward |

Changing the weights modifies the relative importance of each objective.

---

## 3. Define the Reward Functions

### 3.1. Target Progress

Reward the robot for reducing its distance to the target.

```math
r_{progress} = d_{t-1} - d_t
```
Where:

- `d_(t-1)` is the previous distance to the target.
- `d_t` is the current distance to the target.

A positive value indicates that the robot has moved closer to the target.

A negative value indicates that it has moved away.

This reward must be used carefully because avoiding an obstacle may temporarily require moving away from the target.

### 3.2. Obstacle Proximity

We want MicroDuck to avoid approaching obstacles unnecessarily.

We will calculate an approximate horizontal clearance using the distance from the robot's main body to the obstacle bounding circles.

```math
c_t = \min_i \left(
\lVert p_{robot} - p_{obstacle_i} \rVert - r_i
\right)
```
The normalized proximity penalty is:

```math
r_{proximity} =
-\operatorname{clip}
\left(
\frac{c_{safe} - c_t}{c_{safe}},
0,
1
\right)
```
Initially:

```text
Clearance threshold = 0.25 m
```
The penalty increases when the approximate clearance decreases below this threshold.

This quantity is a conservative geometric proxy, not the exact distance between the robot's surface and the obstacle.

Actual collisions continue to be detected using MuJoCo contacts.

### 3.3. Command Smoothness

Penalize abrupt changes in normalized linear and angular velocity commands.

```math
r_{smoothness} =
-\frac{1}{2}
\lVert a_t - a_{t-1} \rVert^2
```
This component encourages smoother navigation commands.

It does not directly measure energy consumption, joint acceleration or physical comfort.

### 3.4. Terminal Rewards

| Event | Reward |
| --- | ---: |
| Target reached successfully | +5.0 |
| Obstacle collision | -5.0 |
| Robot falls | -5.0 |
| Robot leaves the arena | -5.0 |
| Other unsuccessful termination | -5.0 |
| Episode time limit | 0.0 |

A failure takes priority over success if both conditions occurs during the same step.

A time penalty of `-0.01` is applied at every navigation step.

