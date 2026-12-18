# Tutorial 07 - MicroDuck Skill Selection

## Table of Contents

- [1. Overview](#1-overview)
- [2. Hierarchical Control Architecture](#2-hierarchical-control-architecture)
- [3. Implement the Skill Library](#3-implement-the-skill-library)
- [4. Create the Skill Selection Environment](#4-create-the-skill-selection-environment)
- [5. Train the Skill Selection Environment](#5-train-the-skill-selection-environment)
- [6. Evaluate and Visualize Skill Selection](#6-evaluate-and-visualize-skill-selection)
- [7. Further Experiments and HRI Applications](#7-further-experiments-and-hri-applications)

---

## 1. Overview

In Tutorial 06, MicroDuck learned to navigate using visual information obtained from a simulated RGB-D camera.

The navigation policy directly generated continuous linear and angular velocity commands.

In this tutorial, we will introduce a higher level of abstraction. Instead of learning individual velocity commands, the reinforcement learning agent will learn to select predefined navigation skills.

For example, MicroDuck may decide to:

- Approach a detected target.
- Search for a target turning.
- Navigate around an obstacle.
- Move backwards.
- Stop and wait.

The selected skill generates velocity commands that are executed by the pretrained MicroDuck motor policy.

```mermaid
flowchart TD

    A["RGB-D Camera"] --> B["Visual Perception"]

    B --> C["PPO Skill Selection Policy"]

    C --> D["Approach Target"]
    C --> E["Search"]
    C --> F["Avoid Obstacle"]
    C --> G["Retreat"]
    C --> H["Wait"]

    D --> I["Velocity Commands"]
    E --> I
    F --> I
    G --> I
    H --> I

    I --> J["Pretrained Motor Policy"]

    J --> K["MicroDuck Joint Control"]

    K --> L["MuJoCo Environment"]

    L --> A
```

### Learning Objectives

- Understand hierarchical robot control.
- Design reusable robot navigation skills.
- Implement a discrete reinforcement learning action space.
- Train PPO to select appropriate skills.
- Compare learned skill selection with rule-based selection.
- Compare discrete and continuous navigation policies.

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

Reuse the motor policy from previous tutorials:

```bash
echo "$MICRODUCK_POLICY"
```

If necessary:

```bash
find "$MICRODUCK_RL" -name "*.onnx"
```

```bash
export MICRODUCK_POLICY="/absolute/path/to/velstand.onnx"
```

Verify the required files:

```bash
ls "$VISUAL_SCENE"

ls "$MICRODUCK_POLICY"
```

---

## 2. Hierarchical Control Architecture

### 2.1. Control levels

The system is divided into three control levels.

| Level | Responsibility |
| --- | --- |
| High-level policy | Select the appropriate skill |
| Skill controller | Convert the selected skill into velocity commands |
| Low-level motor policy | Control the robot's joints and maintain balance |

For example:

```mermaid
flowchart TD

    A["Obstacle detected in front"] --> B["Select BYPASS_LEFT"]

    B --> C["Generate forward and left-turn velocity"]

    C --> D["MicroDuck Motor Policy"]

    D --> E["Execute joint movements"]
```
The PPO agent learns which behaviour is appropriate for the current situation.

The individual skills in this tutorial are implemented manually. We are not training a separate neural network for each skill.

### 2.2. Observation Space


| Observation | Dimensions |
| --- | ---: |
| Target visibility | 1 |
| Target horizontal position | 1 |
| Target vertical position | 1 |
| Target depth | 1 |
| Left obstacle visibility and depth | 2 |
| Centre obstacle visibility and depth | 2 |
| Right obstacle visibility and depth | 2 |
| Previous velocity command | 2 |
| **Total** | **12** |

The skill selection policy does not receive ground-truth target or obstacle positions.

### 2.3. Discrete Action Space

The continuous action space from Tutorial 06 is replaced by a discrete action space containing seven skills.

| ID | Skill | Behaviour |
| ---: | --- | --- |
| 0 | APPROACH_TARGET | Approach the visually detected target |
| 1 | SCAN_LEFT | Search by turning left |
| 2 | SCAN_RIGHT | Search by turning right |
| 3 | BYPASS_LEFT | Move forwards while turning left |
| 4 | BYPASS_RIGHT | Move forwards while turning right |
| 5 | RETREAT | Move backwards |
| 6 | WAIT | Stop and maintain balance |

The Gymnasium action space becomes:


```python
spaces.Discrete(7)
```
Instead of predicting:


```python
action = [0.65, -0.30]
```
The new policy predicts:

```python
action = 4
```
The skill controller interprets this action as `BYPASS_RIGHT`.

### 2.4. Skill Execution Duration

Each skill will initially execute for three navigation steps.

The navigation environment from Tutorial 06 uses a control interval of approximately 0.20 seconds.

Therefore:

| Control Level | Approximate Frequency |
| --- | --- |
| MuJoCo physics simulation | 200 Hz |
| Motor policy | 50 Hz |
| Navigation commands | 5 Hz |
| Skill selection | 1.67 Hz |

A skill normally executes for approximately 0.60 seconds.

Execution stops earlier if the robot reaches the target, collides, falls or reaches the episode limit.

```mermaid
flowchart LR

    A["Select Skill"] --> B["Navigation Step 1"]

    B --> C["Navigation Step 2"]

    C --> D["Navigation Step 3"]

    D --> E["Select Next Skill"]
```
This temporal abstraction allows the high-level policy to select behaviours rather than individual motor commands.

---

## 3. Implement the Skill Library

### 3.1. Create the Navigation Skills

Create:

```bash
touch "$RL_DIR/controllers/navigation_skills.py"
```
Add:

```python
from enum import IntEnum

import numpy as np


class NavigationSkill(IntEnum):

    APPROACH_TARGET = 0

    SCAN_LEFT = 1

    SCAN_RIGHT = 2

    BYPASS_LEFT = 3

    BYPASS_RIGHT = 4

    RETREAT = 5

    WAIT = 6


def execute_skill(skill, observation):

    skill = NavigationSkill(int(skill))

    target_visible = observation[0] > 0.5

    target_x = observation[1]

    # All commands are normalized to [-1, 1].
    #
    # The original navigation environment
    # converts them into physical velocities.

    if skill == NavigationSkill.APPROACH_TARGET:

        if not target_visible:

            return np.array(
                [0.0, 0.0],
                dtype=np.float32,
            )

        # A target on the right side of the
        # image requires a right turn.

        angular = np.clip(
            -1.6 * target_x,
            -1.0,
            1.0,
        )

        # Reduce forward speed when the
        # target is far from the image centre.

        linear = 0.85 * max(
            0.0,
            1.0 - abs(target_x),
        )

        command = [
            linear,
            angular,
        ]

    elif skill == NavigationSkill.SCAN_LEFT:

        command = [
            0.0,
            1.0,
        ]

    elif skill == NavigationSkill.SCAN_RIGHT:

        command = [
            0.0,
            -1.0,
        ]

    elif skill == NavigationSkill.BYPASS_LEFT:

        command = [
            0.65,
            1.0,
        ]

    elif skill == NavigationSkill.BYPASS_RIGHT:

        command = [
            0.65,
            -1.0,
        ]

    elif skill == NavigationSkill.RETREAT:

        command = [
            -0.60,
            0.0,
        ]

    elif skill == NavigationSkill.WAIT:

        command = [
            0.0,
            0.0,
        ]

    else:

        raise ValueError(
            f"Unknown skill: {skill}"
        )

    return np.asarray(
        command,
        dtype=np.float32,
    )
```

### 3.2. Skill Behaviour

The maximum velocities remain those defined in the previous navigation environment:


```text
Maximum forward velocity: 0.20 m/s

Maximum angular velocity: 0.50 rad/s
```
For example:

| Skill | Normalized Linear Command | Normalized Angular Command |
| --- | ---: | ---: |
| SCAN_LEFT | 0.0 | +1.0 |
| SCAN_RIGHT | 0.0 | -1.0 |
| BYPASS_LEFT | 0.65 | +1.0 |
| BYPASS_RIGHT | 0.65 | -1.0 |
| RETREAT | -0.60 | 0.0 |
| WAIT | 0.0 | 0.0 |

The `APPROACH_TARGET` skill usees the horizontal target position to dynamically adjust its velocity commands.




