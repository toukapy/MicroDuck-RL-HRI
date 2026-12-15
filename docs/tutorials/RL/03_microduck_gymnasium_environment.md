# Tutorial 03 - MicroDuck Gymnasium Environment

## Table of Contents

- [1. Overview](#1-overview)
- [2. Implement the MicroDuck Motor Controller](#2-implement-the-microduck-motor-controller)
- [3. Implement the Gymnasium Environment](#3-implement-the-gymnasium-environment)
- [4. Test the Environment](#4-test-the-environment)
- [5. Run an Initial PPO Training Experiment](#5-run-an-initial-ppo-training-experiment)
- [6. Visualize the Learned Policy](#6-visualize-the-learned-policy)

---

## 1. Overview

This tutorial explains how to integrate the MicroDuck robot with Gymnasium and Stable-Baselines3 using MuJoCo directly.

The objective is to create a reusable reinforcement learning environment that allows MicroDuck to learn high-level behaviors while preserving its existing motor capabilities.

Instead of training a new policy to control individual joints, we will reuse a pretrained locomotion policy and train a second policy responsible for selecting velocity commands.

This approach separates:

- Low-level motor control.
- High-level decision-making.
- Physical simulation.
- Task-specific observations and rewards.

No Godot, ROS 2 or ROSBridge installation is required.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/microduck_environment.png"
         alt="MicroDuck Gymnasium environment in MuJoCo"
         width="800">
</p>

<p align="center">
    <i>MicroDuck interacting with a target-reaching environment.</i>
</p>

### Hierarchical Reinforcement Learning Architecture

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

    A["<b>Stable-Baselines3</b><br/>PPO Training"]

    B["<b>High-Level Policy</b><br/>Navigation Decisions"]

    C["<b>Gymnasium Environment</b><br/>Observations · Rewards · Terminations"]

    D["<b>MicroDuck Motor Controller</b><br/>Velocity Commands"]

    E["<b>Frozen ONNX Policy</b><br/>Joint-Level Control"]

    F["<b>BAM Actuators</b><br/>Motor Dynamics · Command Delays"]

    G["<b>MuJoCo</b><br/>MicroDuck Physical Simulation"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G

    G -->|Robot and environment state| C
    C -->|Observations and rewards| A

    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef environment fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef motor fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef simulation fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A,B learning
    class C,D environment
    class E,F motor
    class G simulation
```

### Low-Level vs High-Level Policies

| Property | Low-Level Policy | High-Level Policy |
| :--- | :--- | :--- |
| Objective | Execute locomotion | Select movement commands |
| Training framework | MJLab | Stable-Baselines3 |
| Algorithm | PPO | PPO |
| Input | Robot proprioception | Task observations |
| Output | Motor actions | Linear and angular velocity |
| Frequency | 50 Hz | Initially 5 Hz |
| Policy format | ONNX | SB3 ZIP |
| Training status | Frozen | Trainable |

The pretrained motor policy remains unchanged during
high-level training.

---

## 2. Implement the MicroDuck Motor Controller

The motor controller will reuse the official MicroDuck RL inference implementation.

This avoids duplicating:

- ONNX observation construction.
- Joint ordering.
- Default joint positions.
- Action scaling.
- Projected gravity calculation.
- BAM actuator dynamics.
- Motor command delays.

The official inference script is located at:

```text
external/microduck_rl/scripts/infer_policy.py
```

### 2.1. Control Frequencies

Three different frequencies are used:

| Component | Frequency | Timestep |
| :--- | :--- | :--- |
| MuJoCo physics | 200 Hz | 0.005 s |
| Motor policy | 50 Hz | 0.020 s |
| High-level RL policy | 5 Hz | 0.200 s |

One high-level action therefore produces:

```text
1 high-level action
    └── 10 motor policy evaluations
            └── 4 physics steps per evaluation

Total: 40 physics steps
```
The high-level velocity command remains constant during these ten motor policy evaluations.

```mermaid
flowchart TD

    A["High-level action"]

    B["Set velocity command"]

    C["Execute ONNX motor policy"]

    D["Apply motor targets"]

    E["BAM update + MuJoCo physics"]

    F{"4 physics steps completed?"}

    G{"10 motor updates completed?"}

    H["Return environment state"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    F -->|No| E
    F -->|Yes| G

    G -->|No| C
    G -->|Yes| H
```
These frequencies are initial experimental settings.

The low-level control frequency must remain compatible with the pretrained motor policy.

### 2.2. Create the Motor Controller

Create:

```text
reinforcement_learning/python_rl/controllers/motor_policy.py
```
Add:

```python
from pathlib import Path
import importlib.util
import contextlib
import io

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

MICRODUCK_RL = ROOT / "external" / "microduck_rl"

INFERENCE_SCRIPT = (
    MICRODUCK_RL / "scripts" / "infer_policy.py"
)


def load_inference_module():
    """Import the existing MicroDuck inference implementation."""

    if not INFERENCE_SCRIPT.is_file():
        raise FileNotFoundError(INFERENCE_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "microduck_upstream_inference",
        INFERENCE_SCRIPT
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Unable to import the MicroDuck inference script."
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


upstream = load_inference_module()


class MicroDuckMotorController:

    def __init__(
        self,
        scene_path,
        policy_path,
        physics_dt=0.005,
        control_decimation=4,
        new_cmd_obs=True,
        action_scale=1.0,
        vin=7.4,
        vin_drop_gain=0.1
    ):

        self.scene_path = Path(scene_path).resolve()

        self.policy_path = Path(policy_path).resolve()

        if not self.scene_path.is_file():
            raise FileNotFoundError(self.scene_path)

        if not self.policy_path.is_file():
            raise FileNotFoundError(self.policy_path)

        self.physics_dt = physics_dt

        self.control_decimation = control_decimation

        self.control_dt = (
            physics_dt * control_decimation
        )

        # Reuse the official BAM actuator configuration.
        bam_model = upstream.load_bam_model(
            kp_fw=upstream.BAM_KP_FW,
            vin=vin,
            max_current=None
        )

        (
            self.model,
            self.data,
            self.bam_ctrl,
            self.actuator_names
        ) = upstream.load_mujoco_with_bam(
            str(self.scene_path),
            bam_model,
            physics_dt,
            vin_drop_gain,
            upstream.BAM_VIN_MIN
        )

        # Preserve the initial actuator-related model state.
        self.initial_friction = (
            self.model.dof_frictionloss.copy()
        )

        self.initial_damping = (
            self.model.dof_damping.copy()
        )

        # Load the frozen motor policy.
        self.policy = upstream.PolicyInference(
            model=self.model,
            data=self.data,
            walking_onnx_path=str(self.policy_path),
            action_scale=action_scale,
            bam_ctrl=self.bam_ctrl,
            delay_min_lag=0,
            delay_max_lag=0,
            use_projected_gravity=True,
            new_cmd_obs=new_cmd_obs
        )

        # BAM command delays operate at the physics frequency.
        self.policy.bam_delay = upstream.BamCommandDelay(
            upstream.BAM_DELAY_MIN_LAG,
            upstream.BAM_DELAY_MAX_LAG
        )

        self.robot_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "trunk_base"
        )

        freejoint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "trunk_base_freejoint"
        )

        if self.robot_body_id < 0 or freejoint_id < 0:
            raise RuntimeError(
                "Required MicroDuck body or joint not found."
            )

        self.root_qpos_adr = int(
            self.model.jnt_qposadr[freejoint_id]
        )

    def reset(self, seed=None):

        # Reset the physical simulation.
        mujoco.mj_resetData(
            self.model,
            self.data
        )

        # Restore actuator-related model properties.
        self.model.dof_frictionloss[:] = (
            self.initial_friction
        )

        self.model.dof_damping[:] = (
            self.initial_damping
        )

        adr = self.root_qpos_adr

        # Use the initial walking configuration from
        # the official inference script.
        self.data.qpos[adr:adr + 3] = [
            0.0,
            0.0,
            0.125
        ]

        self.data.qpos[adr + 3:adr + 7] = [
            1.0,
            0.0,
            0.0,
            0.0
        ]

        # Initialize the actuated joints.
        for index, qpos_index in enumerate(
            self.policy.joint_qpos_indices
        ):

            self.data.qpos[qpos_index] = (
                self.policy.default_pose[index]
            )

        # Initialize the mouth when available.
        if hasattr(self.policy, "set_mouth"):

            self.policy.set_mouth(
                upstream.MOUTH_CLOSED
            )

            mouth_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                "mouth"
            )

            if mouth_id >= 0:

                mouth_adr = (
                    self.model.jnt_qposadr[mouth_id]
                )

                self.data.qpos[mouth_adr] = (
                    self.policy.mouth_cmd
                )

        self.data.qvel[:] = 0.0

        self.data.ctrl[:] = 0.0

        # Reset motor-policy observation history.
        self.policy.last_action.fill(0.0)

        self.policy.head_offset.fill(0.0)

        self.policy.body_cmd.fill(0.0)

        self.set_velocity(0.0, 0.0, 0.0)

        # Reset the actuator controller.
        self.bam_ctrl.reset(self.data.qpos)

        # Reset and seed the command delay.
        self.policy.bam_delay.rng = (
            np.random.default_rng(seed)
        )

        initial_targets = self.policy.full_targets(
            self.policy.default_pose
        )

        self.policy.bam_delay.reset(
            initial_targets
        )

        self.policy.set_position_targets(
            self.policy.default_pose
        )

        mujoco.mj_forward(
            self.model,
            self.data
        )

        self.validate_observation_size()

    def validate_observation_size(self):

        observation = self.policy.get_observations()

        model_input = (
            self.policy.ort_session.get_inputs()[0]
        )

        expected_size = model_input.shape[-1]

        if isinstance(expected_size, int):

            if observation.size != expected_size:

                raise ValueError(
                    "Motor observation size mismatch: "
                    f"expected {expected_size}, "
                    f"received {observation.size}"
                )

        if not np.all(np.isfinite(observation)):
            raise RuntimeError(
                "Invalid motor-policy observation."
            )

    def set_velocity(
        self,
        vx,
        vy=0.0,
        wz=0.0
    ):

        command = np.array(
            [vx, vy, wz],
            dtype=np.float32
        )

        if not np.all(np.isfinite(command)):
            raise ValueError("Invalid velocity command.")

        # The upstream function prints every new command.
        # Suppress that output during automatic training.
        with contextlib.redirect_stdout(io.StringIO()):

            self.policy.set_vel_cmd(
                float(vx),
                float(vy),
                float(wz)
            )

    def step_motor(self):
        """Advance one low-level motor control interval."""

        action = self.policy.infer()

        if not np.all(np.isfinite(action)):
            raise RuntimeError(
                "Invalid ONNX motor-policy action."
            )

        self.policy.apply_action(action)

        for _ in range(self.control_decimation):

            previous_time = float(self.data.time)

            # Apply the delayed motor command.
            self.policy.bam_delay.apply(
                self.bam_ctrl
            )

            # Calculate motor torque and friction.
            self.bam_ctrl.update()

            # Advance the physical simulation.
            mujoco.mj_step(
                self.model,
                self.data
            )

            if self.data.time <= previous_time:
                raise RuntimeError(
                    "Unexpected MuJoCo time reset."
                )

            if not np.all(np.isfinite(self.data.qpos)):
                raise RuntimeError(
                    "Non-finite MuJoCo positions."
                )

            if not np.all(np.isfinite(self.data.qvel)):
                raise RuntimeError(
                    "Non-finite MuJoCo velocities."
                )

        # Refresh derived positions, orientations and sensors
        # before querying the task state.
        mujoco.mj_forward(
            self.model,
            self.data
        )

        return action

    def get_base_velocity(self):
        """Return angular and linear velocity in the body frame."""

        velocity = np.zeros(6, dtype=np.float64)

        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.robot_body_id,
            velocity,
            1
        )

        angular_velocity = velocity[:3].copy()

        linear_velocity = velocity[3:].copy()

        return linear_velocity, angular_velocity
```

### 2.3. Important Implementation Details

The motor controller does not create its own neural network or modify the ONNX model.

It imports the existing `PolicyInference` implementation and executes the same motor-control sequence used by the official inference script.

The following operations happen during each motor update:

1. Construct the low-level observations.
2. Execute ONNX inference.
3. Calculate joint position targets.
4. Apply the actuator command delay.
5. Update the BAM actuator model.
6. Advance MuJoCo physics.

> [!WARNING]
> Do not assign the raw ONNX output directly to `data.ctrl`.
>
> The network produces motor actions that must first be converted into appropriate joint targets.
>
> With BAM enabled, the actuator controller then calculated the corresponding motor torques.

This implementation targets the upstream feed-forward walking and standing policy interface.

Check the installed repository revision if any of the imported classes or methods are unavailable.

---

## 3. Implement the Gymnasium Environment

### 3.1. Define the Initial Task

The first environment will contain:

- MicroDuck.
- A flat floor
- A repositionable green target.
- Virtual environment boundaries.
- No physical obstacles.

The goal is to move towards the target without falling or leaving the environment.

Obstacle avoidance will be introduced in Tutorial 05.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/target_environment.png"
         alt="MicroDuck and a navigation target in MuJoCo"
         width="800">
</p>

### 3.2. Gymnasium Interface

A custom Gymnasium environment must implement the following methods:

| Method | Responsibility |
| :--- | :--- |
| `__init__()` | Initialize simulation and spaces |
| `reset()` | Initialize a new episode |
| `step()` | Execute one high-level action |
| `render()` | Visualize the environment |
| `close()` | Release visualization resources |

The reset method returns:

```python
observation, info = env.reset()
```
The step method returns:

```python
observation, reward, terminated, truncated, info = env.step(action)
```
The distinction between `terminated` and `truncated` is important.

| Event | Terminated | Truncated |
| :--- | :---: | :---: |
| Target reached | True | False |
| Robot falls | True | False |
| Robot leaves arena | True | False |
| Maximum episode duration | False | True |
| Normal movement | False | False |

A numerical simulation failure is treated as an implementation error rather than a normal task outcome.

### 3.3. Observation Space




















