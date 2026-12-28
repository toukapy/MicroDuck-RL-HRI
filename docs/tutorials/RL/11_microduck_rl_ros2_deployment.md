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

| Topic | Purpose |
| --- | --- |
| `/cmd_vel` | Robot velocity commands |
| `/joint_states` | Joint positions and velocities |
| `/odom` | Robot odometry |
| `/imu/data` | Inertial measurements |
| `/camera/image_raw` | RGB camera images |
| `/camera/depth/image_raw` | Depth images |
| `/microduck/joint_targets` | Joint control targets |
| `/microduck/policy_state` | Current motor policy state |
| `/tf` | Coordinate transformations |

### 2.2 Verify Velocity Commands

Inspect the velocity command interface:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```
Expected message type:

```text
geometry_msgs/msg/Twist
```
Test forward motion in simulation:

```bash
pixi run ros2 topic pub -r 5 \
    /cmd_vel \
    geometry_msgs/msg/Twist \
    "{linear: {x: 0.10}, angular: {z: 0.0}}"
```
Press `Ctrl+C` and send a zero-velocity command:

```bash
pixi run ros2 topic pub --once \
    /cmd_vel \
    geometry_msgs/msg/Twist \
    "{}"
```
Do not run other velocity command publishers, such as teleoperation or Nav2, during this test.

### 2.3. Verify Sensor Topics

```bash
pixi run ros2 topic echo /joint_states --once
```

```bash
pixi run ros2 topic echo /odom --once
```
Check the camera publication frequency:

```bash
pixi run ros2 topic hz /camera/image_raw
```

> [!IMPORTANT]
> The original ROS 2 simulation uses its own robot scene and head camera configuration.
> These are not necessarily identical to the custom visual navigation environment developed in Tutorial 06.
> For this reason, the main deployment experiment in this tutorial will use our existing MuJoCo training environment.
> Stop the original simulation before continuing.

---

## 3. Deployment Architecture

### 3.1. Separate the Software Environments

The reinforcement learning and ROS 2 components will execute in separate Python environments.

| Environment | Components |
| --- | --- |
| MicroDuck RL — uv | MuJoCo, perception, simulation and motor policy |
| MicroDuck ROS 2 — Pixi | ROS 2 communication and ONNX inference |

ROSBridge connects both environments without requiring `rclpy` inside the original reinforcement learning environment.

```mermaid
flowchart LR

    subgraph UV["MicroDuck RL - uv"]

        A["MuJoCo"]
        B["Visual Perception"]
        C["Simulation Bridge"]

        A --> B
        B --> C
    end

    subgraph ROS["MicroDuck ROS 2 - Pixi"]

        D["ROSBridge Server"]
        E["Observation Topic"]
        F["RL Policy Node"]
        G["Action Topic"]

        D --> E
        E --> F
        F --> G
        G --> D
    end

    C <-->|WebSocket| D

    C --> H["Motor Policy"]

    H --> A
```

### 3.2. ROS 2 Communication Interface

We will introduce a dedicated namespace for the reinforcement learning deployment.

| Topic | Message Type | Purpose |
| --- | --- | --- |
| `/microduck_rl_hri/observation` | `std_msgs/msg/Float64MultiArray` | Visual observations |
| `/microduck_rl_hri/action` | `std_msgs/msg/Float64MultiArray` | Normalized velocity action |
| `/microduck_rl_hri/cmd_vel` | `geometry_msgs/msg/Twist` | Diagnostic velocity command in physical units |
| `/microduck_rl_hri/status` | `std_msgs/msg/String` | Simulation status |

The namespaced topics prevent interference with other MicroDuck controllers.

### 3.3. Observation and Action formats

The observation message contains:

```text
[
    episode_id,
    navigation_step,
    terminated,
    observation_0,
    observation_1,
    ...
    observation_11
]
```
The action message contains:

```text
[
    episode_id,
    navigation_step,
    normalized_linear_velocity,
    normalized_angular_velocity
]
```
The episode and navigation step identifiers ensure that the simulation only accepts the action corresponding to its current observation.

The velocity command topic publishes the same action converted to physical units:

```python
linear_velocity = action[0] * 0.20

angular_velocity = action[1] * 0.50
```
These are the velocity limits used in previous tutorials.

The `/microduck_rl_hri/cmd_vel` topic is diagnostic in this implementation. The custom simulator consumes the synchronized `/microduck_rl_hri/action` messages instead.

---

## 4. Export the Learned Policy to ONNX

### 4.1. Locate a Trained Policy

For example, select the curriculum learning policy:

```bash
export RL_POLICY="$RL_DIR/runs/curriculum/ppo/adaptive/seed_0/best_model.zip"
```

Alternatively:

```bash
export RL_POLICY="$RL_DIR/runs/visual_navigation/ppo/seed_0/best_model.zip"
```
Verify the file:

```bash
ls "$RL_POLICY"
```

### 4.2. Create the Export Script

Create:

```bash
mkdir -p "$RL_DIR/deployment"

touch "$RL_DIR/deployment/export_policy_onnx.py"
```
Add:

```python
import argparse
import hashlib
import json

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from gymnasium import spaces
from stable_baselines3 import PPO

def sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()

class ExportablePolicy(torch.nn.Module):

    def __init__(
        self,
        policy,
        continuous,
    ):

        super().__init__()

        self.policy = policy

        self.continuous = continuous

    def forward(self, observation):

        actions, _, _ = self.policy(
            observation,
            deterministic=True,
        )

        if self.continuous:

            actions = torch.clamp(
                actions,
                -1.0,
                1.0,
            )

        return actions

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--scene",
        required=True,
    )

    parser.add_argument(
        "--motor-policy",
        required=True,
    )

    parser.add_argument(
        "--skill-horizon",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    model_path = Path(args.model)

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = PPO.load(
        model_path,
        device="cpu",
    )

    if model.observation_space.shape != (12,):

        raise ValueError(
            "Expected the 12-dimensional "
            "visual observation space."
        )

    config_path = (
        model_path.parent / "config.json"
    )

    config = {}

    if config_path.exists():

        with config_path.open() as file:

            config = json.load(file)

    scene_hash = sha256(args.scene)

    motor_hash = sha256(args.motor_policy)

    for name, actual in [

        ("scene_sha256", scene_hash),

        ("motor_policy_sha256", motor_hash),
    ]:

        expected = config.get(name)

        if expected is not None and expected != actual:

            raise ValueError(
                f"Training configuration mismatch: {name}"
            )

    if isinstance(
        model.action_space,
        spaces.Discrete,
    ):

        if model.action_space.n != 7:

            raise ValueError(
                "Expected seven navigation skills."
            )

        kind = "skill"

        stored_horizon = config.get(
            "skill_horizon"
        )

        horizon = args.skill_horizon

        if horizon is None:

            horizon = stored_horizon

        if horizon is None or horizon < 1:

            raise ValueError(
                "Specify the trained skill horizon."
            )

        if (
            stored_horizon is not None

            and horizon != stored_horizon
        ):

            raise ValueError(
                "Incorrect skill horizon."
            )

    elif isinstance(
        model.action_space,
        spaces.Box,
    ):

        if model.action_space.shape != (2,):

            raise ValueError(
                "Expected two continuous actions."
            )

        if not (
            np.allclose(model.action_space.low, -1)

            and np.allclose(model.action_space.high, 1)
        ):

            raise ValueError(
                "Unexpected action normalization."
            )

        if model.policy.squash_output:

            raise ValueError(
                "This exporter expects unsquashed PPO actions."
            )

        kind = "continuous"

        horizon = 1

    else:

        raise ValueError(
            "Unsupported action space."
        )

    model.policy.set_training_mode(False)

    exportable = ExportablePolicy(

        model.policy,

        continuous=(kind == "continuous"),
    )

    exportable.eval()

    dummy_observation = torch.zeros(
        (1, 12),
        dtype=torch.float32,
    )

    torch.onnx.export(

        exportable,

        dummy_observation,

        str(output),

        input_names=["observation"],

        output_names=["action"],

        opset_version=17,

        dynamo=False,
    )

    onnx.checker.check_model(
        onnx.load(str(output))
    )

    session = ort.InferenceSession(

        str(output),

        providers=[
            "CPUExecutionProvider"
        ],
    )

    # Numerical comparison with SB3 inference.

    rng = np.random.default_rng(42)

    low = model.observation_space.low

    high = model.observation_space.high

    for _ in range(100):

        observation = rng.uniform(
            low,
            high,
        ).astype(np.float32)

        expected, _ = model.predict(

            observation,

            deterministic=True,
        )

        actual = session.run(

            None,

            {
                "observation": observation[None, :]
            },
        )[0]

        if kind == "skill":

            assert int(
                actual.reshape(-1)[0]
            ) == int(
                np.asarray(expected).item()
            )

        else:

            np.testing.assert_allclose(

                actual.reshape(2),

                np.asarray(expected).reshape(2),

                atol=1e-5,

                rtol=1e-5,
            )

    metadata = {

        "kind": kind,

        "observation_size": 12,

        "skill_horizon": horizon,

        "max_linear_speed": 0.20,

        "max_angular_speed": 0.50,

        "source_checkpoint_sha256": sha256(
            model_path
        ),

        "scene_sha256": scene_hash,

        "motor_policy_sha256": motor_hash,

        "onnx_sha256": sha256(output),
    }

    metadata_path = output.with_suffix(
        ".json"
    )

    with metadata_path.open("w") as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("ONNX model:", output)

    print("Metadata:", metadata_path)

    print(
        "ONNX inference verification passed."
    )

if __name__ == "__main__":

    main()
```

### 4.3. Export the Policy

```bash
export DEPLOYMENT_POLICY="$RL_DIR/deployment/policies/navigation_policy.onnx"
```

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/deployment/export_policy_onnx.py" \
    --model "$RL_POLICY" \
    --output "$DEPLOYMENT_POLICY" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY"
```
If the skill horizon cannot be recovered from the training configuration, specify it explicitly:

```bash
--skill-horizon 3
```
Use the actual horizon employed during training. For example, Tutorials 08 and 09 used a skill horizon of one.

Expected output:

```text
ONNX model: navigation_policy.onnx

Metadata: navigation_policy.json

ONNX inference verification passed.
```
The numerical verification ensures that the exported ONNX policy produces the same deterministic predictions as the original SB3 model on the tested observations.

It does not replace full navigation evaluation.

---

## 5. Implement the ROS 2 Policy Node

### 5.1. Verify the ROS 2 Python Environment


