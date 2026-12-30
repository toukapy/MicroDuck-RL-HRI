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

Open a terminal:

```bash
cd "$MICRODUCK_ROS2"
```
Check the required Python Packages:

```bash
pixi run python -c "import rclpy, numpy, onnxruntime; print('ROS 2 inference dependencies available')"
```
The existing MicroDuck ROS 2 environment should already include ONNX Runtime for the low-level motor policies.

### 5.2. Create the Policy Node

Create:

```bash
touch "$RL_DIR/deployment/ros2_policy_node.py"
```
Add:

```python
import argparse
import hashlib
import json
import time

from pathlib import Path

import numpy as np
import onnxruntime as ort

import rclpy

from rclpy.node import Node

from std_msgs.msg import Float64MultiArray

from geometry_msgs.msg import Twist

from controllers.navigation_skills import (
    NavigationSkill,
    execute_skill,
)

class MicroDuckRLPolicyNode(Node):

    def __init__(self, model_path):

        super().__init__(
            "microduck_rl_policy"
        )

        model_path = Path(model_path)

        with model_path.with_suffix(
            ".json"
        ).open() as file:

            self.metadata = json.load(file)

        actual_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        if (
            actual_hash
            != self.metadata["onnx_sha256"]
        ):

            raise ValueError(
                "ONNX checkpoint checksum mismatch."
            )

        self.session = ort.InferenceSession(

            str(model_path),

            providers=[
                "CPUExecutionProvider"
            ],
        )

        self.kind = self.metadata["kind"]

        self.skill_horizon = (
            self.metadata["skill_horizon"]
        )

        self.action_publisher = (
            self.create_publisher(

                Float64MultiArray,

                "/microduck_hri/action",

                10,
            )
        )

        self.velocity_publisher = (
            self.create_publisher(

                Twist,

                "/microduck_hri/cmd_vel",

                10,
            )
        )

        self.observation_subscription = (
            self.create_subscription(

                Float64MultiArray,

                "/microduck_hri/observation",

                self.observation_callback,

                10,
            )
        )

        self.episode_id = None

        self.last_step = -1

        self.last_observation_time = None

        self.cached_action = None

        self.selected_skill = None

        self.active = False

        self.timeout = 1.0

        self.watchdog_timer = self.create_timer(

            0.05,

            self.watchdog,
        )

        self.get_logger().info(

            f"Loaded {self.kind} policy; "

            f"skill horizon={self.skill_horizon}"
        )

    def predict(self, observation):

        output = self.session.run(

            None,

            {
                "observation": observation[None, :]
            },
        )[0]

        if self.kind == "continuous":

            return np.clip(

                output.reshape(2),

                -1.0,

                1.0,
            ).astype(np.float32)

        skill_id = int(
            output.reshape(-1)[0]
        )

        return NavigationSkill(skill_id)

    def publish_velocity(self, action):

        msg = Twist()

        msg.linear.x = float(

            action[0]

            * self.metadata["max_linear_speed"]
        )

        msg.angular.z = float(

            action[1]

            * self.metadata["max_angular_speed"]
        )

        self.velocity_publisher.publish(msg)

    def publish_action(
        self,
        episode_id,
        step,
        action,
    ):

        msg = Float64MultiArray()

        msg.data = [

            float(episode_id),

            float(step),

            float(action[0]),

            float(action[1]),
        ]

        self.action_publisher.publish(msg)

        self.publish_velocity(action)

    def stop(self):

        self.active = False

        self.cached_action = None

        self.publish_velocity(
            np.zeros(2)
        )

    def watchdog(self):

        if not self.active:

            return

        elapsed = (

            time.monotonic()

            - self.last_observation_time
        )

        if elapsed > self.timeout:

            self.stop()

            self.get_logger().warning(
                "Observation timeout. "
                "Velocity command stopped."
            )

    def observation_callback(self, msg):

        values = np.asarray(
            msg.data,
            dtype=np.float64,
        )

        if values.shape != (15,):

            self.stop()

            return

        if not np.all(np.isfinite(values)):

            self.stop()

            return

        episode_id = int(values[0])

        step = int(values[1])

        terminated = bool(values[2])

        observation = values[3:].astype(
            np.float32
        )

        if np.any(np.abs(observation) > 1.001):

            self.stop()

            return

        # A new episode must begin at step zero.

        if episode_id != self.episode_id:

            if step != 0:

                return

            self.episode_id = episode_id

            self.last_step = -1

            self.cached_action = None

            self.selected_skill = None

        # Ignore older messages.

        if step < self.last_step:

            return

        # A repeated observation may request
        # retransmission of the same action.

        if step == self.last_step:

            if (

                self.active

                and self.cached_action is not None

                and time.monotonic()
                - self.last_observation_time
                <= self.timeout
            ):

                self.publish_action(

                    episode_id,

                    step,

                    self.cached_action,
                )

            return

        if step != self.last_step + 1:

            self.stop()

            return

        self.last_step = step

        self.last_observation_time = (
            time.monotonic()
        )

        if terminated:

            self.stop()

            self.get_logger().info(
                "Episode completed."
            )

            return

        try:

            if self.kind == "continuous":

                action = self.predict(
                    observation
                )

            else:

                # Select a new skill only when
                # its trained execution horizon ends.

                if (

                    self.selected_skill is None

                    or step % self.skill_horizon == 0
                ):

                    self.selected_skill = self.predict(
                        observation
                    )

                    self.get_logger().info(

                        f"Step {step}: "

                        f"{self.selected_skill.name}"
                    )

                # Update the velocity command using
                # the latest visual observation.

                action = execute_skill(

                    self.selected_skill,

                    observation,
                )

            if not np.all(np.isfinite(action)):

                raise ValueError(
                    "Non-finite action."
                )

            self.cached_action = action.copy()

            self.active = True

            self.publish_action(

                episode_id,

                step,

                action,
            )

        except Exception as error:

            self.stop()

            self.get_logger().error(
                f"Inference failed: {error}"
            )

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
    )

    args = parser.parse_args()

    rclpy.init(args=[])

    node = MicroDuckRLPolicyNode(
        args.model
    )

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if rclpy.ok():

            node.stop()

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()

if __name__ == "__main__":

    main()
```

### 5.3. Policy Execution

The node supports both types of high-level policy.

```mermaid
flowchart TD

    A["Visual Observation"]

    A --> B["ONNX Inference"]

    B --> C{"Policy Type"}

    C -->|Continuous| D["Linear and Angular Action"]

    C -->|Discrete| E["Select Navigation Skill"]

    E --> F["Execute Skill Controller"]

    F --> D

    D --> G["Publish ROS 2 Action"]
```
For discrete policies, the selected skill is maintained for the same number of navigation steps used during training.

---

## 6. Connect the MuJoCo Environment to ROS 2

### 6.1. Start ROS Bridge

Check that ROSBridge is installed:

```bash
cd "$MICRODUCK_ROS2"

pixi run ros2 pkg prefix rosbridge_server
```
If the package is missing from the Pixi environment, install it using the ROS 2 Jazzy RoboStack package:

```bash
pixi add ros-jazzy-rosbridge-suite
```
This modifies the Pixi project configuration and lockfile.

> [!NOTE]
> If ROSBridge was already installed during the installation tutorials, this step is unnecessary.

Launch ROSBridge:

```bash
export ROS_DOMAIN_ID=42

pixi run ros2 launch \
    rosbridge_server \
    rosbridge_websocket_launch.xml \
    address:=127.0.0.1 \
    port:=9090
```
The WebSocket endpoint becomes:

```text
ws://127.0.0.1:9090
```
Keep this terminal open.

### 6.2. Implement the Simulation Bridge

The simulation bridge will:

1. Generate visual observations using the existing MuJoCo environment.
2. Publish observations through ROSBridge.
3. Wait for the corresponding policy action.
4. Execute the action using the pretrained motor policy.
5. Update the environment.
6. Repeat until the episode terminates.

This is a synchronized, lockstep simulation. The environment advances only after receiving the action corresponding to the current observation.

Create:

```bash
touch "$RL_DIR/deployment/mujoco_rosbridge.py"
```
Add:

```python
import argparse
import hashlib
import json
import secrets
import time

from pathlib import Path

import numpy as np

from websockets.sync.client import connect

from train_visual_navigation import (
    create_env,
)


OBSERVATION_TOPIC = (
    "/microduck_hri/observation"
)

ACTION_TOPIC = (
    "/microduck_hri/action"
)

STATUS_TOPIC = (
    "/microduck_hri/status"
)


def sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


def send(ws, message):

    ws.send(
        json.dumps(
            message,
            allow_nan=False,
        )
    )


def publish(ws, topic, data):

    send(ws, {

        "op": "publish",

        "topic": topic,

        "msg": data,
    })


def configure_bridge(ws):

    send(ws, {

        "op": "advertise",

        "topic": OBSERVATION_TOPIC,

        "type": "std_msgs/msg/Float64MultiArray",
    })

    send(ws, {

        "op": "advertise",

        "topic": STATUS_TOPIC,

        "type": "std_msgs/msg/String",
    })

    send(ws, {

        "op": "subscribe",

        "topic": ACTION_TOPIC,

        "type": "std_msgs/msg/Float64MultiArray",

        "queue_length": 1,
    })


def publish_observation(
    ws,
    episode_id,
    step,
    observation,
    terminated=False,
):

    data = [

        float(episode_id),

        float(step),

        float(terminated),

        *np.asarray(
            observation,
            dtype=np.float64,
        ).tolist(),
    ]

    publish(

        ws,

        OBSERVATION_TOPIC,

        {
            "data": data
        },
    )


def wait_for_action(
    ws,
    episode_id,
    step,
    observation,
    timeout=2.0,
):

    deadline = (
        time.monotonic() + timeout
    )

    while time.monotonic() < deadline:

        # Retransmit the observation if the
        # first message or action is missed.

        publish_observation(

            ws,

            episode_id,

            step,

            observation,
        )

        retry_deadline = min(

            deadline,

            time.monotonic() + 0.15,
        )

        while time.monotonic() < retry_deadline:

            remaining = (
                retry_deadline - time.monotonic()
            )

            try:

                raw = ws.recv(
                    timeout=max(remaining, 0)
                )

            except TimeoutError:

                break

            message = json.loads(raw)

            if message.get("topic") != ACTION_TOPIC:

                continue

            data = np.asarray(

                message["msg"]["data"],

                dtype=np.float64,
            )

            if data.shape != (4,):

                continue

            if not np.all(np.isfinite(data)):

                continue

            if (

                data[0] != episode_id

                or data[1] != step
            ):

                continue

            action = data[2:].astype(
                np.float32
            )

            if np.any(np.abs(action) > 1.001):

                continue

            return np.clip(
                action,
                -1.0,
                1.0,
            )

    raise TimeoutError(
        "No matching ROS 2 action received."
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scene",
        required=True,
    )

    parser.add_argument(
        "--motor-policy",
        required=True,
    )

    parser.add_argument(
        "--metadata",
        required=True,
    )

    parser.add_argument(
        "--url",
        default="ws://127.0.0.1:9090",
    )

    parser.add_argument(
        "--target-x",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--target-y",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    with Path(args.metadata).open() as file:

        metadata = json.load(file)

    if metadata["scene_sha256"] != sha256(
        args.scene
    ):

        raise ValueError(
            "Scene differs from export configuration."
        )

    if metadata["motor_policy_sha256"] != sha256(
        args.motor_policy
    ):

        raise ValueError(
            "Motor policy differs from export configuration."
        )

    env = create_env(

        args.scene,

        args.motor_policy,

        render_mode="human",
    )

    try:

        with connect(

            args.url,

            open_timeout=10,

        ) as ws:

            configure_bridge(ws)

            # Allow ROS topic discovery.

            time.sleep(1.0)

            episode_id = secrets.randbits(32)

            step = 0

            observation, info = env.reset(

                seed=args.seed,

                options={

                    "target_xy": [

                        args.target_x,

                        args.target_y,
                    ]
                },
            )

            total_reward = 0.0

            completed = False

            print(
                "ROS 2 simulation bridge connected."
            )

            while True:

                start_time = (
                    time.perf_counter()
                )

                try:

                    action = wait_for_action(

                        ws,

                        episode_id,

                        step,

                        observation,
                    )

                except TimeoutError as error:

                    print(error)

                    print(
                        "Simulation paused. "
                        "No further physics steps."
                    )

                    break

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)

                total_reward += float(reward)

                step += 1

                completed = bool(

                    terminated or truncated
                )

                status = {

                    "episode_id": episode_id,

                    "step": step,

                    "distance_to_target": float(
                        info["distance_to_target"]
                    ),

                    "collision": bool(
                        info.get("collision", False)
                    ),

                    "success": bool(
                        info.get("is_success", False)
                    ),

                    "completed": completed,
                }

                publish(

                    ws,

                    STATUS_TOPIC,

                    {
                        "data": json.dumps(status)
                    },
                )

                env.render()

                if completed:

                    break

                # Maintain approximately 5 Hz
                # navigation execution in wall time.

                elapsed = (

                    time.perf_counter()

                    - start_time
                )

                time.sleep(
                    max(0.0, 0.20 - elapsed)
                )

            # Notify the policy node that this
            # episode is no longer active.

            publish_observation(

                ws,

                episode_id,

                step,

                observation,

                terminated=True,
            )

            print("Episode completed:", completed)

            print("Total reward:", total_reward)

            print(
                "Termination reason:",

                info.get(
                    "termination_reason",
                    "communication_timeout",
                )
            )

    finally:

        env.close()


if __name__ == "__main__":

    main()
```

### 6.3. Communication Watchdog

The implementation includes two communication safeguards:

- The ROS 2 node stops publishing non-zero diagnostic velocity commands when observations become stale.
- The MuJoCo bridge stops advancing the simulation when a matching action is not received.

> [!NOTE]
> If ROSBridge disconnects, the simulation process exits and closes the environment. 

These mechanisms are appropriate for this simulation experiment. They are not certified physical robot safety mechanisms.

---

## 7. Execute and Monitor the Complete System

We will use four terminals.

Do not launch the original `pixi run sim` simulation at the same time.

### Terminal 1 - ROSBridge

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run ros2 launch \
    rosbridge_server \
    rosbridge_websocket_launch.xml \
    address:=127.0.0.1 \
    port:=9090
```
Adjust the repository path if it is installed under `external/`.

### Terminal 2 - ROS 2 Reinforcement Learning Node

Define the paths in this terminal:

```bash
export HRI_ROOT="$HOME/RL_HRI"

export RL_DIR="$HRI_ROOT/reinforcement_learning/python_rl"

export DEPLOYMENT_POLICY="$RL_DIR/deployment/policies/navigation_policy.onnx"

export ROS_DOMAIN_ID=42
```
Navigate to the MicroDuck ROS 2 repository:

```bash
cd ~/RL_HRI/microduck_ros2
```
Execute the policy node:

```bash
PYTHONPATH="$RL_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    pixi run python \
    "$RL_DIR/deployment/ros2_policy_node.py" \
    --model "$DEPLOYMENT_POLICY"
```
Expected output:

```text
Loaded skill policy; skill horizon=1
```
Or, for a continuous policy:

```text
Loaded continuous policy; skill horizon=1
```

### Terminal 3 - MuJoCo Simulation

Reuse the variables and `run_rl` function defined in Section 1.

Execute:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/deployment/mujoco_rosbridge.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --metadata "$RL_DIR/deployment/policies/navigation_policy.json"
```
MicroDuck should begin executing the learned navigation policy.

### Terminal 4 - Monitor ROS 2 Topics

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42
```
List the available topics:

```bash
pixi run ros2 topic list
```
Expected deployment topics:

```text
/microduck_hri/observation
/microduck_hri/action
/microduck_hri/cmd_vel
/microduck_hri/status
```
Inspect the policy observations:

```bash
pixi run ros2 topic echo /microduck_hri/observation
```
Inspect the normalized policy actions:

```bash
pixi run ros2 topic echo /microduck_hri/action
```
Inspect the physical velocity commands:

```bash
pixi run ros2 topic echo /microduck_hri/cmd_vel
```
Inspect the simulation status:

```bash
pixi run ros2 topic echo /microduck_hri/status
```

### 7.1. Test different Target Positions

Execute another episode:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/deployment/mujoco_rosbridge.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --metadata "$RL_DIR/deployment/policies/navigation_policy.json" \
    --target-x 0.9 \
    --target-y -0.5
```
Use valid target positions within the arena and outside obstacle geometries.

### 7.2. Visualize the ROS 2 Communication Graph

If ´rqt_graph` is installed:

```bash
pixi run ros2 run rqt_graph rqt_graph
```
The graph should show the policy node exchanging observations and actions through ROSBridge.

---

## 8. Deployment Validation

### 8.1. Compare Local and ROS 2 Policy Execution

The deployment should preserve the behavior of the original trained policy.

Compare:

| Execution Mode | Policy Format | Communication |
| --- | --- | --- |
| Local inference | SB3 ZIP | Direct Python calls |
| ROS 2 deployment | ONNX | ROS 2 topics and ROSBridge |

Use identical:

- Target positions.
- Initial robot states.
- Motor policy.
- Camera configuration.
- Skill horizon.
- Episode duration.

Record success rate, collision rate and final target distance. USe the evaluation methodology developed in Tutorial 10.

### 8.2. Numerical and Behavioural Validation

| Validation Test | Expected Result |
| --- | --- |
| ONNX prediction equivalence | Predictions match SB3 within numerical tolerance |
| Observation publication | 12 visual features plus message identifiers |
| Action publication | Two normalized velocity commands |
| Skill execution | Original trained skill horizon |
| Communication timeout | Simulation stops advancing |
| Episode termination | Policy node stops issuing movement commands |

### 8.3. Test the Watchdog

While MicroDuck is navigating, stop the ROS 2 policy node using:

```text
Ctrl+C
```
The MuJoCo bridge should stop advancing after its action timeout.

For a second test, terminate the simulation bridge while leaving the policy node running.

> [!NOTE]
> The policy node should detect stale observations and publish a zero diagnostic velocity command.

### 8.4. Measure Communication Frequency

```bash
pixi run ros2 topic hz \
    /microduck_hri/action
```
The intended navigation frequency is approximately 5 Hz. The actual frequency may be lower due to rendering, computation and communication latency.

The observation topic may have a higher measured publication frequency because the bridge retransmits observations while waiting for matching actions.

### 8.5. Record a ROS 2 Bag

ROS 2 bags allow the communication data to be inspected after an experiment.

Start recording before launching the simulator:

```bash
pixi run ros2 bag record \
    /microduck_hri/observation \
    /microduck_hri/action \
    /microduck_hri/cmd_vel \
    /microduck_hri/status \
    -o microduck_rl_deployment
```
After the experiment, press `Ctrl+C`. Inspect the recorded bag:

```bash
pixi run ros2 bag info microduck_rl_deployment
```
Recorded bags can be used to analyze observation sequences, policy decisions and communication failures. 

> [!IMPORTANT]
> Avoid replaying command topics into an active robot controller unintentionally.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.
