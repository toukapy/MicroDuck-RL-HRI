# Tutorial 03 - MicroDuck Gymnasium Environment

## Table of Contents

- [1. Overview](#1-overview)
- [2. Implement the MicroDuck Motor Controller](#2-implement-the-microduck-motor-controller)
- [3. Implement the Gymnasium Environment](#3-implement-the-gymnasium-environment)
- [4. Test the Environment](#4-test-the-environment)
- [5. Run an Initial PPO Training Experiment](#5-run-an-initial-ppo-training-experiment)
- [6. Visualize the Learned Policy](#6-visualize-the-learned-policy)

---

To avoid repeating the same arguments throughout the tutorial,
define the following shell function:

```bash
run_rl() {
    uv run \
        --with gymnasium \
        --with stable-baselines3 \
        --with tensorboard \
        "$@"
}
```

The function is only available in the current terminal.
Define it again when opening another terminal.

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

The high-level policy receives an 11-dimensional observation vector.

| Index | Observation |
| :---: | :--- |
| 0 | Relative target X position |
| 1 | Relative target Y position |
| 2 | Distance to target |
| 3 | Sine of heading error |
| 4 | Cosine of heading error |
| 5 | Robot forward velocity |
| 6 | Robot lateral velocity |
| 7 | Robot angular velocity around its Z axis |
| 8 | Robot uprightness |
| 9 | Previous linear action |
| 10 | Previous angular action |

The relative target position is expressed in a horizontal robot-aligned coordinate frame.

Using sine and cosine avoids a discontinuity when the heading error crosses ±π.

The first three observations are scaled by a reference distance of two meters.

These observations are obtained directly from the simulator. They are privileged observations and do not represent a complete real-world perception system.

### 3.4. Action Space

The high-level policy produces two continuous actions:

```text
action = [linear_velocity, angular_velocity]
```
Both actions belong to the interval `[-1, 1]`.

The actions are converted into velocity commands:

```python
vx = action[0] * 0.20

wz = action[1] * 0.50
```
| Action | Minimum | Maximum |
| :--- | :---: | :---: |
| Forward velocity | -0.20 m/s | 0.20 m/s |
| Angular velocity | -0.50 rad/s | 0.50 rad/s |

These are conservative initial simulation limits.

They must be validated against the capabilities of the selected motor policy.

### 3.5. Reward Function

The initial reward combines:

- Progress towards the target.
- Successful target reaching.
- Penalties for falls.
- Penalties for leaving the environment.
- A small time penalty.

$$
r_t =
2(d_{t-1} - d_t)
+ 5I_{success}
- 5I_{fall}
- 5I_{out}
- 0.01
$$

Where:

 $d_t$ is the current distance.
- $I$ represents a binary event indicator.

| Event | Reward |
| :--- | :--- |
| Progress | `2.0 * distance_reduction` |
| Target reached | `+5.0` |
| Fall | `-5.0` |
| Out of bounds | `-5.0` |
| Each high-level step | `-0.01` |

These values are initial experimental settings,
not optimized reward weights.

### 3.6. Create the Environment Class

Create:

```text
reinforcement_learning/python_rl/environments/microduck_env.py
```
Add:

```python
from pathlib import Path
from contextlib import nullcontext
import os

import gymnasium as gym
from gymnasium import spaces

import mujoco
import numpy as np

from controllers.motor_policy import (
    MicroDuckMotorController
)

from scenes.scene_utils import (
    get_robot_position,
    get_target_position,
    get_target_distance,
    get_target_heading,
    set_target_position,
    is_out_of_bounds
)


ROOT = Path(__file__).resolve().parents[3]

MICRODUCK_RL = ROOT / "external" / "microduck_rl"

DEFAULT_SCENE = (
    MICRODUCK_RL
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
    / "scene_hri_target.xml"
)

DEFAULT_POLICY = (
    MICRODUCK_RL
    / "pretrained_policies"
    / "velstand.onnx"
)


class MicroDuckEnv(gym.Env):

    metadata = {
        "render_modes": ["human"],
        "render_fps": 5
    }

    def __init__(
        self,
        scene_path=None,
        policy_path=None,
        render_mode=None,
        max_episode_steps=100,
        action_repeat=10,
        success_radius=0.12,
        max_linear_speed=0.20,
        max_angular_speed=0.50,
        arena_limit=2.0,
        new_cmd_obs=True
    ):

        super().__init__()

        if render_mode not in (None, "human"):
            raise ValueError(
                f"Unsupported render mode: {render_mode}"
            )

        if action_repeat < 1:
            raise ValueError(
                "action_repeat must be at least one."
            )

        if max_episode_steps < 1:
            raise ValueError(
                "max_episode_steps must be positive."
            )

        self.render_mode = render_mode

        self.viewer = None

        self.max_episode_steps = max_episode_steps

        self.action_repeat = action_repeat

        self.success_radius = success_radius

        self.max_linear_speed = max_linear_speed

        self.max_angular_speed = max_angular_speed

        self.arena_limit = arena_limit

        if policy_path is None:

            policy_path = os.environ.get(
                "MICRODUCK_POLICY",
                str(DEFAULT_POLICY)
            )

        if scene_path is None:

            scene_path = DEFAULT_SCENE

        # Initialize the low-level motor controller.
        self.motor = MicroDuckMotorController(
            scene_path=scene_path,
            policy_path=policy_path,
            new_cmd_obs=new_cmd_obs
        )

        self.model = self.motor.model

        self.data = self.motor.data

        self.high_level_dt = (
            self.motor.control_dt
            * self.action_repeat
        )

        self.metadata = {
            "render_modes": ["human"],
            "render_fps": round(
                1.0 / self.high_level_dt
            )
        }

        # High-level continuous actions.
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        # Actual physical velocities may exceed the
        # requested command limits during disturbances.
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(11,),
            dtype=np.float32
        )

        self.previous_action = np.zeros(
            2,
            dtype=np.float32
        )

        self.previous_distance = 0.0

        self.episode_steps = 0

        self.episode_reward = 0.0

        self.path_length = 0.0

        self.needs_reset = True

    def _viewer_lock(self):

        if (
            self.viewer is not None
            and self.viewer.is_running()
        ):

            return self.viewer.lock()

        return nullcontext()

    def _get_robot_rotation(self):

        body_id = self.motor.robot_body_id

        return self.data.xmat[
            body_id
        ].reshape(3, 3)

    def _get_obs(self):

        distance = get_target_distance(
            self.model,
            self.data
        )

        heading = get_target_heading(
            self.model,
            self.data
        )

        # Horizontal robot-aligned target coordinates.
        relative_x = distance * np.cos(heading)

        relative_y = distance * np.sin(heading)

        linear_velocity, angular_velocity = (
            self.motor.get_base_velocity()
        )

        rotation = self._get_robot_rotation()

        uprightness = rotation[2, 2]

        observation = np.array(
            [
                relative_x / 2.0,
                relative_y / 2.0,
                distance / 2.0,
                np.sin(heading),
                np.cos(heading),
                linear_velocity[0],
                linear_velocity[1],
                angular_velocity[2],
                uprightness,
                self.previous_action[0],
                self.previous_action[1]
            ],
            dtype=np.float32
        )

        if not np.all(np.isfinite(observation)):

            raise RuntimeError(
                "Invalid high-level observation."
            )

        return observation

    def _has_fallen(self):

        position = get_robot_position(
            self.model,
            self.data
        )

        rotation = self._get_robot_rotation()

        uprightness = float(rotation[2, 2])

        # Initial task-specific fall criteria.
        too_low = position[2] < 0.06

        excessive_tilt = uprightness < 0.5

        return bool(
            too_low or excessive_tilt
        )

    def _has_reached_target(self):

        return bool(
            get_target_distance(
                self.model,
                self.data
            ) <= self.success_radius
        )

    def _get_info(self, reason="running"):

        return {
            "distance_to_target": get_target_distance(
                self.model,
                self.data
            ),
            "heading_error": get_target_heading(
                self.model,
                self.data
            ),
            "robot_position": get_robot_position(
                self.model,
                self.data
            ),
            "target_position": get_target_position(
                self.model,
                self.data
            ),
            "is_success": reason == "success",
            "fell_over": reason == "fall",
            "out_of_bounds": reason == "out_of_bounds",
            "termination_reason": reason,
            "episode_steps": self.episode_steps,
            "episode_reward": float(self.episode_reward),
            "path_length": float(self.path_length),
            "simulation_time": float(self.data.time)
        }

    def _sample_target(self):

        # Sample a target in the obstacle-free scene.
        # Start with relatively short navigation distances.
        radius = self.np_random.uniform(
            0.5,
            1.2
        )

        angle = self.np_random.uniform(
            -np.pi,
            np.pi
        )

        robot = get_robot_position(
            self.model,
            self.data
        )

        x = robot[0] + radius * np.cos(angle)

        y = robot[1] + radius * np.sin(angle)

        if (
            abs(x) > self.arena_limit
            or abs(y) > self.arena_limit
        ):

            raise RuntimeError(
                "Sampled target outside the arena."
            )

        return float(x), float(y)

    def reset(self, *, seed=None, options=None):

        # Initialize Gymnasium's random generator.
        super().reset(seed=seed)

        options = options or {}

        with self._viewer_lock():

            # Seed the stochastic motor command delay
            # from the environment's random generator.
            motor_seed = int(
                self.np_random.integers(
                    0,
                    2**32
                )
            )

            self.motor.reset(
                seed=motor_seed
            )

            self.episode_steps = 0

            self.episode_reward = 0.0

            self.path_length = 0.0

            self.previous_action.fill(0.0)

            # Support fixed targets for reproducible tests.
            if "target_xy" in options:

                x, y = options["target_xy"]

                x, y = float(x), float(y)

            else:

                x, y = self._sample_target()

            if not np.all(np.isfinite([x, y])):

                raise ValueError(
                    "Invalid target coordinates."
                )

            if (
                abs(x) > self.arena_limit
                or abs(y) > self.arena_limit
            ):

                raise ValueError(
                    "Target outside the arena."
                )

            set_target_position(
                self.model,
                self.data,
                x,
                y
            )

            self.previous_distance = (
                get_target_distance(
                    self.model,
                    self.data
                )
            )

            if self.previous_distance <= self.success_radius:

                raise ValueError(
                    "Target already reached at reset."
                )

            if self._has_fallen():

                raise RuntimeError(
                    "Invalid initial robot configuration."
                )

            self.needs_reset = False

            observation = self._get_obs()

            info = self._get_info()

        if self.render_mode == "human":

            self.render()

        return observation, info

    def step(self, action):

        if self.needs_reset:

            raise RuntimeError(
                "Call reset() before executing another episode."
            )

        action = np.asarray(
            action,
            dtype=np.float32
        )

        if action.shape != (2,):

            raise ValueError(
                "Expected a two-dimensional action."
            )

        if not np.all(np.isfinite(action)):

            raise ValueError(
                "Non-finite high-level action."
            )

        action = np.clip(
            action,
            -1.0,
            1.0
        )

        vx = float(
            action[0] * self.max_linear_speed
        )

        wz = float(
            action[1] * self.max_angular_speed
        )

        reason = "running"

        with self._viewer_lock():

            self.motor.set_velocity(
                vx,
                0.0,
                wz
            )

            # Hold the high-level command while the
            # pretrained motor policy controls the robot.
            for _ in range(self.action_repeat):

                previous_position = get_robot_position(
                    self.model,
                    self.data
                )

                self.motor.step_motor()

                current_position = get_robot_position(
                    self.model,
                    self.data
                )

                self.path_length += float(
                    np.linalg.norm(
                        current_position[:2]
                        - previous_position[:2]
                    )
                )

                # Check failures before success.
                # A fallen robot must not receive a
                # successful target-reaching reward.
                if self._has_fallen():

                    reason = "fall"

                    break

                if is_out_of_bounds(
                    self.model,
                    self.data,
                    self.arena_limit
                ):

                    reason = "out_of_bounds"

                    break

                if self._has_reached_target():

                    reason = "success"

                    break

            self.episode_steps += 1

            current_distance = get_target_distance(
                self.model,
                self.data
            )

            progress = (
                self.previous_distance
                - current_distance
            )

            reward = (
                2.0 * progress - 0.01
            )

            if reason == "success":

                reward += 5.0

            elif reason in (
                "fall",
                "out_of_bounds"
            ):

                reward -= 5.0

            terminated = reason != "running"

            truncated = bool(
                not terminated
                and self.episode_steps
                >= self.max_episode_steps
            )

            if truncated:

                reason = "time_limit"

            self.previous_distance = current_distance

            self.previous_action = action.copy()

            self.episode_reward += float(reward)

            self.needs_reset = bool(
                terminated or truncated
            )

            observation = self._get_obs()

            info = self._get_info(
                reason=reason
            )

        if self.render_mode == "human":

            self.render()

        return (
            observation,
            float(reward),
            bool(terminated),
            bool(truncated),
            info
        )

    def render(self):

        if self.render_mode != "human":

            return

        if self.viewer is None:

            import mujoco.viewer as viewer_module

            self.viewer = viewer_module.launch_passive(
                self.model,
                self.data
            )

        if self.viewer.is_running():

            self.viewer.sync()

    def close(self):

        if self.viewer is not None:

            self.viewer.close()

            self.viewer = None
```

### 3.7. Episode Duration

The initial environment executes a high-level action every 0.2 seconds.

With a maximum of 100 high-level steps:

$$
T_{episode} = 100 \times 0.2 = 20 \text{ seconds}
$$

An episode can finish earlier if:

- MicroDuck reaches the target.
- MicroDuck falls.
- MicroDuck leaves the arena.

A terminal high-level action may therefore execute fewer than 40 physics steps.

### 3.8. Episode Reset

```mermaid
flowchart TD

    A["reset(seed)"]

    B["Reset MuJoCo physics"]

    C["Initialize robot position and joints"]

    D["Reset previous motor actions"]

    E["Reset BAM actuator controller"]

    F["Reset and seed command delays"]

    G["Generate target position"]

    H["Reset episode counters"]

    I["Return initial observation"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
```
Resetting the motor controller is particularly important.

Otherwise, a new episode may begin with actuator commands or internal controller state remaining from the previous episode.

---

## 4. Test the Environment

Before training a reinforcement learning policy, verify that the environment behaves correctly.

Passing the Gymnasium interface checks is necessary, but it does not guarantee that the robot can walk, turn or reach the target.

### 4.1. Create an Environment Test

Create: 

```text
reinforcement_learning/python_rl/test_environment.py
```
Add:

```python
import numpy as np

from stable_baselines3.common.env_checker import (
    check_env
)

from environments.microduck_env import (
    MicroDuckEnv
)


def main():

    env = MicroDuckEnv()

    try:

        print("\nChecking environment interface...")

        check_env(
            env,
            warn=True
        )

        print("\n[OK] Environment interface validated.")

        # Verify reproducible resets.
        obs1, info1 = env.reset(seed=42)

        obs2, info2 = env.reset(seed=42)

        np.testing.assert_allclose(
            obs1,
            obs2,
            atol=1e-6
        )

        np.testing.assert_allclose(
            info1["target_position"],
            info2["target_position"],
            atol=1e-6
        )

        print("[OK] Seeded resets are reproducible.")

        # Verify a deterministic short rollout.
        def rollout():

            observation, info = env.reset(
                seed=42,
                options={
                    "target_xy": (0.8, 0.0)
                }
            )

            states = [observation.copy()]

            for _ in range(10):

                action = np.array(
                    [0.5, 0.0],
                    dtype=np.float32
                )

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                states.append(
                    observation.copy()
                )

                if terminated or truncated:

                    break

            return np.array(states)

        trajectory1 = rollout()

        trajectory2 = rollout()

        np.testing.assert_allclose(
            trajectory1,
            trajectory2,
            atol=1e-5,
            rtol=1e-5
        )

        print("[OK] Short seeded rollout is reproducible.")

        # Verify several random-action episodes.
        env.action_space.seed(42)

        for episode in range(5):

            observation, info = env.reset(
                seed=episode
            )

            total_reward = 0.0

            done = False

            while not done:

                action = env.action_space.sample()

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                assert env.observation_space.contains(
                    observation
                )

                total_reward += reward

                done = terminated or truncated

            print(
                f"Episode {episode + 1} | "
                f"Reward: {total_reward:.3f} | "
                f"Distance: {info['distance_to_target']:.3f} m | "
                f"Reason: {info['termination_reason']}"
            )

        print("\n[OK] Environment smoke test completed.")

    finally:

        env.close()


if __name__ == "__main__":

    main()
```
Execute from the MicroDuck RL repository:

```bash
run_rl python "$RL_DIR/test_environment.py"
```
Illustrative output:

```text
[OK] Environment interface validated.
[OK] Seeded resets are reproducible.
[OK] Short seeded rollout is reproducible.

Episode 1 | Reward: -5.124 | Reason: fall
Episode 2 | Reward: -0.864 | Reason: time_limit
Episode 3 | Reward: -5.217 | Reason: fall

[OK] Environment smoke test completed.
```
Random actions are not expected to solve the task.

Their purpose is to verify that observations, rewards, termination and resets work correctly.

Small numerical differences may occur between different hardware and library versions. Large differences after identical seeded resets should be investigated.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/environment_check.png"
         alt="Gymnasium environment validation"
         width="800">
</p>

### 4.2. Implement a Classical Controller

Before using PPO, implement a simple controller that moves MicroDuck towards the target using the known distance and heading error.

This provides a useful baseline and helps verify that the task is physically solvable.

Create:

```text
reinforcement_learning/python_rl/evaluation/reactive_controller.py
```
Add:

```python
import numpy as np


def reactive_action(info):

    distance = info["distance_to_target"]

    heading = info["heading_error"]

    # Rotate towards the target.
    angular_action = np.clip(
        2.0 * heading,
        -1.0,
        1.0
    )

    # Reduce forward movement when the robot is
    # not oriented towards the target.
    alignment = max(
        0.0,
        np.cos(heading)
    )

    linear_action = np.clip(
        distance / 0.5,
        0.0,
        1.0
    )

    linear_action *= alignment

    return np.array(
        [
            linear_action,
            angular_action
        ],
        dtype=np.float32
    )
```
The controller is intentionally simple.

It does not learn and does not avoid obstacles.

### 4.3. Visualize the Classical Controller

Create:

```text
reinforcement_learning/python_rl/preview_environment.py
```
Add:

```python
import time

from environments.microduck_env import (
    MicroDuckEnv
)

from evaluation.reactive_controller import (
    reactive_action
)


def main():

    env = MicroDuckEnv(
        render_mode="human"
    )

    try:

        observation, info = env.reset(
            seed=42,
            options={
                "target_xy": (0.8, 0.0)
            }
        )

        while env.viewer.is_running():

            start = time.monotonic()

            action = reactive_action(info)

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            print(
                f"Distance: "
                f"{info['distance_to_target']:.3f} m | "
                f"Reward: {reward:.3f}"
            )

            if terminated or truncated:

                print(
                    "Episode finished:",
                    info["termination_reason"]
                )

                observation, info = env.reset()

            elapsed = time.monotonic() - start

            time.sleep(
                max(
                    0.0,
                    env.high_level_dt - elapsed
                )
            )

    finally:

        env.close()


if __name__ == "__main__":

    main()
```
Execute:

```bash
run_rl python "$RL_DIR/preview_environment.py"
```
A MuJoCo viewer should open.

MicroDuck should attempt to move towards the green target using the reactive controller.

After each episode, a new target will be generated.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/reactive_controller.png"
         alt="MicroDuck moving towards a target using a reactive controller"
         width="850">
</p>

<p align="center">
    <i>MicroDuck navigating using a conventional controller
    before reinforcement learning.</i>
</p>

> [!IMPORTANT]
> Verify that MicroDuck can reach at least a simple target positioned directly in front of it.
>
> Also verify that it can rotate towards a lateral target.
>
> If the robot cannot execute these movements, investigate the motor policy before starting PPO training.

### 4.4 Verify Episode Terminations

Manually test the following situations:

| Test | Expected Result |
| :--- | :--- |
| Target in front of MicroDuck | Robot attempts to reach it |
| Target to the left | Robot rotates left |
| Target to the right | Robot rotates right |
| Target reached | `terminated=True` |
| Robot falls | `terminated=True` |
| Robot leaves arena | `terminated=True` |
| Episode reaches time limit | `truncated=True` |
| Episode reset | Robot and controller return to initial state |

The next tutorial will implement a more systematic evaluation of these conditions.

---

## 5. Run an Initial PPO Training Experiment

This section verifies the complete training pipeline.

It is not intended to produce a fully optimized navigation policy.

### 5.1. Create the Training Script

Create:

```text
reinforcement_learning/python_rl/train_smoke_test.py
```
Add:

```python
from pathlib import Path

from stable_baselines3 import PPO

from stable_baselines3.common.monitor import (
    Monitor
)

from environments.microduck_env import (
    MicroDuckEnv
)


ROOT = Path(__file__).resolve().parent

LOG_DIR = ROOT / "logs" / "smoke_test"

POLICY_DIR = ROOT / "policies"


def main():

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    POLICY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    env = MicroDuckEnv(
        render_mode=None
    )

    env = Monitor(
        env,
        filename=str(LOG_DIR / "monitor.csv"),
        info_keywords=(
            "is_success",
            "fell_over",
            "out_of_bounds",
            "distance_to_target",
            "path_length",
            "termination_reason"
        )
    )

    try:

        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=128,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            verbose=1,
            device="cpu",
            seed=42,
            tensorboard_log=str(LOG_DIR),
            policy_kwargs={
                "net_arch": {
                    "pi": [64, 64],
                    "vf": [64, 64]
                }
            }
        )

        model.learn(
            total_timesteps=1024,
            tb_log_name="PPO"
        )

        output_path = (
            POLICY_DIR
            / "microduck_gymnasium_smoke_test"
        )

        model.save(
            str(output_path)
        )

        print(
            f"\nSaved policy: {output_path}.zip"
        )

    finally:

        env.close()


if __name__ == "__main__":

    main()
```

### 5.2. Execute PPO Training

From the MicroDuck RL repository:

```bash
run_rl python "$RL_DIR/train_smoke_test.py"
```
Expected terminal structure:

```text
Using cpu device

---------------------------------
| rollout/           |          |
|    ep_len_mean     | ...      |
|    ep_rew_mean     | ...      |
| time/              |          |
|    fps             | ...      |
|    iterations      | ...      |
|    total_timesteps | ...      |
---------------------------------
```
The actual numerical values depend on the pretrained motor policy and the behavior of the environment.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/ppo_training.png"
         alt="Training a high-level MicroDuck policy using PPO"
         width="800">
</p>

### 5.3. Monitor Training with TensorBoard

Open another Ubuntu terminal.

Navigate to the upstream repository:

```bash
cd ~/RL_HRI/MicroDuck-HRI/external/microduck_rl
```
Launch TensorBoard:

```bash
uv run --with tensorboard tensorboard \
    --logdir ../../reinforcement_learning/python_rl/logs \
    --host 127.0.0.1 \
    --port 6006
```
Open the following address in the browser:

```text
http://localhost:6006
```
Monitor:

| Metric | Desired Evolution |
| :--- | :--- |
| `rollout/ep_rew_mean` | Generally increase |
| `rollout/success_rate` | Increase |
| `train/value_loss` | Remain controlled |
| `train/approx_kl` | Remain controlled |
| `train/entropy_loss` | Monitor exploration |
| `train/std` | Avoid premature collapse |

The mean episode length does not necessarily need to increase.

For target reaching, a successful agent may complete the task faster, reducing its average episode length.

The `monitor.csv` file also records:

- Falls.
- Final distance to the target.
- Successful episodes.
- Path length.
- Termination reason.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/tensorboard.png"
         alt="Stable-Baselines3 training metrics in TensorBoard"
         width="850">
</p>

> [!NOTE]
> The smoke test uses only 1,024 high-level transitions.
>
> This is sufficient to verify the training interface
> and model saving, but not necessarily sufficient to
> learn a successful navigation policy.

---

## 6. Visualize the Learned Policy

After the initial training experiment, the new policy can be loaded and evaluated inside MuJoCo.

### 6.1. Verify the Saved Model

Execute:

```bash
ls -lh "$RL_DIR/policies"
```

Expected output:

```text
microduck_gymnasium_smoke_test.zip
```
Remember that two different policies are involved:

| File | Function |
| :--- | :--- |
| `velstand.onnx` | Existing low-level motor policy |
| `microduck_gymnasium_smoke_test.zip` | Newly trained high-level policy |

Both policies are required to execute the complete system.

### 6.2. Create the Playback Script

Create:

```text
reinforcement_learning/python_rl/play_policy.py
```

Add:

```python
from pathlib import Path
import argparse
import time

from stable_baselines3 import PPO

from environments.microduck_env import (
    MicroDuckEnv
)


ROOT = Path(__file__).resolve().parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        default=(
            ROOT
            / "policies"
            / "microduck_gymnasium_smoke_test.zip"
        )
    )

    parser.add_argument(
        "--motor-policy",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    env = MicroDuckEnv(
        policy_path=args.motor_policy,
        render_mode="human"
    )

    try:

        model = PPO.load(
            str(args.model),
            env=env,
            device="cpu"
        )

        observation, info = env.reset(
            seed=args.seed
        )

        episode = 1

        total_reward = 0.0

        while env.viewer.is_running():

            start = time.monotonic()

            action, _ = model.predict(
                observation,
                deterministic=True
            )

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            total_reward += reward

            if terminated or truncated:

                print(
                    f"Episode {episode} | "
                    f"Reward: {total_reward:.3f} | "
                    f"Success: {info['is_success']} | "
                    f"Distance: {info['distance_to_target']:.3f} m | "
                    f"Reason: {info['termination_reason']}"
                )

                episode += 1

                total_reward = 0.0

                observation, info = env.reset()

            elapsed = time.monotonic() - start

            time.sleep(
                max(
                    0.0,
                    env.high_level_dt - elapsed
                )
            )

    finally:

        env.close()


if __name__ == "__main__":

    main()
```

### 6.3. Execute the Learned Policy

Run:

```bash
run_rl python "$RL_DIR/play_policy.py"
```
Alternatively, specify both policies explicitly:

```bash
run_rl python "$RL_DIR/play_policy.py" \
    --model "$RL_DIR/policies/microduck_gymnasium_smoke_test.zip" \
    --motor-policy "$MICRODUCK_POLICY"
```

The MuJoCo viewer will display MicroDuck executing the newly trained high-level policy.

No additional learning occurs during this process.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/learned_policy.png"
         alt="MicroDuck executing a learned high-level policy"
         width="850">
</p>

<p align="center">
    <i>Visualization of a high-level reinforcement learning
    policy controlling MicroDuck in MuJoCo.</i>
</p>

### 6.4. Compare the Controllers

The environment now supports three different approaches:

| Controller | Description |
| :--- | :--- |
| Random | Samples random velocity commands |
| Reactive | Uses distance and heading information |
| PPO | Uses a learned navigation policy |

The following tutorial will compare these approaches quantitatively using longer training experiments and previously unseen target positions.

### 6.5. Recommended Evaluation Metrics

| Metric | Description |
| :--- | :--- |
| Success rate | Percentage of targets reached |
| Fall rate | Percentage of episodes ending in a fall |
| Time to target | Simulated time required to reach the target |
| Final distance | Distance when an episode finishes |
| Path length | Total distance travelled by MicroDuck |
| Path efficiency | Direct distance divided by actual path length |
| Episode reward | Accumulated task reward |

A high reward alone is not sufficient to demonstrate successful navigation.

The evaluation must also verify the robot's actual physical behavior.

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
