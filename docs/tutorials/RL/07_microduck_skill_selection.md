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

The other skills generate predefined commands.

These commands represent intended behaviours. They do not guarantee collision-free execution.

---

## 4. Create the Skill Selection Environment

### 4.1. Environment Design

The new environment extends the visual navigation environment implemented in Tutorial 06.

```mermaid
flowchart TD

    A["MicroDuckEnv"]

    A --> B["MicroDuckObstacleEnv"]

    B --> C["MicroDuckVisualEnv"]

    C --> D["MicroDuckSkillEnv"]

    D --> E["Discrete Skill Selection PPO"]
```
The following components are reused:

- Visual perception.
- Motor policy inference.
- Target generation.
- Obstacle collision detection.
- Reward calculation.
- Episode termination.

Only the action interpretation and execution duration are modified.

### 4.2. Implement the Environment

Create:

```bash
touch "$RL_DIR/environments/microduck_skill_env.py"
```
Add:

```python
import time

import gymnasium as gym

from gymnasium import spaces

import numpy as np

from controllers.navigation_skills import (
    NavigationSkill,
    execute_skill,
)


class MicroDuckSkillEnv(gym.Wrapper):

    def __init__(
        self,
        env,
        skill_horizon=3,
    ):

        super().__init__(env)

        if skill_horizon < 1:

            raise ValueError(
                "Skill horizon must be at least one."
            )

        self.skill_horizon = skill_horizon

        self.action_space = spaces.Discrete(
            len(NavigationSkill)
        )

        self.observation_space = (
            env.observation_space
        )

        self.current_observation = None

        self.previous_skill = None

        self.navigation_steps = 0

        self.skill_switches = 0

        self.skill_counts = {
            skill.name: 0
            for skill in NavigationSkill
        }

    @property
    def scenario_env(self):

        # MicroDuckVisualEnv wraps
        # MicroDuckObstacleEnv.

        return self.env.env

    def reset(self, *, seed=None, options=None):

        self.previous_skill = None

        self.navigation_steps = 0

        self.skill_switches = 0

        self.skill_counts = {
            skill.name: 0
            for skill in NavigationSkill
        }

        observation, info = self.env.reset(
            seed=seed,
            options=options,
        )

        self.current_observation = (
            observation.copy()
        )

        info = dict(info)

        info["navigation_steps"] = 0

        info["skill_switches"] = 0

        info["skill_counts"] = (
            self.skill_counts.copy()
        )

        return observation, info

    def step(self, action):

        if self.current_observation is None:

            raise RuntimeError(
                "Call reset() before step()."
            )

        skill_id = int(
            np.asarray(action).item()
        )

        if not self.action_space.contains(skill_id):

            raise ValueError(
                f"Invalid skill ID: {skill_id}"
            )

        skill = NavigationSkill(skill_id)

        if (
            self.previous_skill is not None
            and self.previous_skill != skill
        ):

            self.skill_switches += 1

        self.previous_skill = skill

        self.skill_counts[skill.name] += 1

        total_reward = 0.0

        executed_steps = 0

        terminated = False

        truncated = False

        info = {}

        for _ in range(self.skill_horizon):

            start_time = time.perf_counter()

            # Recalculate the velocity command
            # using the latest visual observation.

            command = execute_skill(
                skill,
                self.current_observation,
            )

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = self.env.step(command)

            self.current_observation = (
                observation.copy()
            )

            total_reward += float(reward)

            executed_steps += 1

            self.navigation_steps += 1

            if self.env.render_mode == "human":

                self.env.render()

                elapsed = (
                    time.perf_counter() - start_time
                )

                time.sleep(
                    max(0.0, 0.20 - elapsed)
                )

            if terminated or truncated:

                break

        info = dict(info)

        info["selected_skill"] = skill.name

        info["skill_duration"] = executed_steps

        info["navigation_steps"] = (
            self.navigation_steps
        )

        info["skill_switches"] = (
            self.skill_switches
        )

        info["skill_counts"] = (
            self.skill_counts.copy()
        )

        return (
            self.current_observation,
            total_reward,
            bool(terminated),
            bool(truncated),
            info,
        )
```

### 4.3. Reward Aggregation

The original navigation reward remains unchanged.

However, a skill may execute several navigation steps before PPO selects another skill.

The reward returned to PPO is the sum of rewards obtained during skill execution.

```python
skill_reward = reward_step_1 + reward_step_2 + reward_step_3
```
For an initial experiment, we approximate the temporal discount using:

```python
gamma_skill = 0.99 ** skill_horizon
```
This preserves approximately the same discount timescale as the previous navigation policy.

The implementation uses a fixed-duration skill selection framework with early episode termination. It is not a full implementation of a variable-duration semi-Markov decision process.

### 4.4. Extend the Shared Evaluation Functions

Open:

```text
reinforcement_learning/python_rl/evaluation/obstacle_avoidance.py
```
Ensure that the observation selection block in `run_episode()` follows Tutorial 06:

```python
if expected_shape == observation.shape:

    model_observation = observation

elif (
    expected_shape == (11,)
    and observation.shape == (20,)
):

    model_observation = observation[:11]

else:

    raise ValueError(
        f"Unsupported observations: "
        f"{observation.shape}"
    )
```
Then add the following fields to the dictionary returned by `run_episode()`:

```python
"navigation_steps": int(
    info.get("navigation_steps", steps)
),

"skill_switches": info.get(
    "skill_switches",
    None,
),

"skill_counts": info.get(
    "skill_counts",
    {},
),
```
The original `steps` field now represents the number of policy decisions.

The new `navigation_steps` field represents the number of underling navigation steps.

This distinction is important when comparing a continuous navigation controller with a skill selection controller.

For visualization, replace the original sleep instruction:

```python
time.sleep(
    max(0.0, 0.20 - elapsed)
)
```
with:

```python
duration = (
    0.20 * info.get("skill_duration", 1)
)

time.sleep(
    max(0.0, duration - elapsed)
)
```

---

## 5. Train the Skill Selection Policy

### 5.1. Create the Training Script

Create:

```bash
touch "$RL_DIR/train_skill_selection.py"
```
Add:

```python
import argparse
import json

from pathlib import Path

from stable_baselines3 import PPO

from stable_baselines3.common.env_checker import (
    check_env,
)

from stable_baselines3.common.monitor import Monitor

from train_visual_navigation import (
    create_env as create_visual_env,
)

from train_obstacle_avoidance import (
    ValidationCallback,
    sha256,
)

from environments.microduck_skill_env import (
    MicroDuckSkillEnv,
)

from controllers.navigation_skills import (
    NavigationSkill,
)

from evaluation.obstacle_avoidance import (
    make_targets,
)


ROOT = Path(__file__).resolve().parent


def create_env(
    scene,
    motor_policy,
    skill_horizon=3,
    render_mode=None,
):

    visual_env = create_visual_env(
        scene,
        motor_policy,
        render_mode=render_mode,
    )

    return MicroDuckSkillEnv(
        visual_env,
        skill_horizon=skill_horizon,
    )


class SkillValidationCallback(
    ValidationCallback
):

    def __init__(
        self,
        eval_env,
        targets,
        run_dir,
    ):

        super().__init__(
            eval_env=eval_env,
            targets=targets,
            run_dir=run_dir,
            eval_freq=5120,
        )

        self.navigation_steps = 0

    def _on_step(self):

        infos = self.locals.get(
            "infos",
            [],
        )

        self.navigation_steps += sum(
            int(
                info.get("skill_duration", 1)
            )
            for info in infos
        )

        self.logger.record(
            "training/navigation_steps",
            self.navigation_steps,
        )

        return super()._on_step()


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
        "--timesteps",
        type=int,
        default=70000,
    )

    parser.add_argument(
        "--skill-horizon",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--run-name",
        default="ppo",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    parser.add_argument(
        "--demo-skill",
        choices=[
            skill.name
            for skill in NavigationSkill
        ],
    )

    args = parser.parse_args()

    train_env = create_env(
        args.scene,
        args.motor_policy,

        skill_horizon=args.skill_horizon,

        render_mode=(
            "human"
            if args.demo_skill
            else None
        ),
    )

    eval_env = None

    try:

        if args.demo_skill:

            observation, info = train_env.reset(
                seed=args.seed,

                options={
                    "target_xy": [0.8, 0.45],
                },
            )

            skill = NavigationSkill[
                args.demo_skill
            ]

            print(
                "Executing skill:",
                skill.name,
            )

            for _ in range(5):

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = train_env.step(skill.value)

                print(
                    "Skill:",
                    info["selected_skill"],
                    "Reward:",
                    reward,
                )

                if terminated or truncated:

                    break

            return

        train_targets = make_targets(
            train_env.scenario_env,
            seed=100,
            n_targets=96,
        )

        train_env.scenario_env.targets = (
            train_targets
        )

        if args.check_only:

            check_env(
                train_env,
                warn=True,
            )

            observation, _ = train_env.reset(
                seed=0
            )

            print(
                "Observation shape:",
                observation.shape,
            )

            print(
                "Action space:",
                train_env.action_space,
            )

            print(
                "Environment validation completed."
            )

            return

        eval_env = create_env(
            args.scene,
            args.motor_policy,
            skill_horizon=args.skill_horizon,
        )

        validation_targets = make_targets(
            eval_env.scenario_env,
            seed=200,
            n_targets=24,
        )

        run_dir = (
            ROOT
            / "runs"
            / "skill_selection"
            / args.run_name
            / f"seed_{args.seed}"
        )

        run_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        config = vars(args).copy()

        config["scene_sha256"] = sha256(
            args.scene
        )

        config["motor_policy_sha256"] = sha256(
            args.motor_policy
        )

        config["train_target_seed"] = 100

        config["validation_target_seed"] = 200

        config["test_target_seed"] = 300

        config["skills"] = {
            skill.name: skill.value
            for skill in NavigationSkill
        }

        config["gamma"] = (
            0.99 ** args.skill_horizon
        )

        model = PPO(
            policy="MlpPolicy",
            env=Monitor(train_env),

            learning_rate=3e-4,

            n_steps=512,
            batch_size=64,
            n_epochs=10,

            gamma=config["gamma"],

            gae_lambda=0.95,

            ent_coef=0.01,

            policy_kwargs={
                "net_arch": [64, 64],
            },

            tensorboard_log=str(
                run_dir / "tensorboard"
            ),

            device="cpu",
            seed=args.seed,
            verbose=1,
        )

        callback = SkillValidationCallback(
            eval_env,
            validation_targets,
            run_dir,
        )

        with (run_dir / "config.json").open("w") as file:

            json.dump(
                config,
                file,
                indent=4,
            )

        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
        )

        model.save(
            run_dir / "final_model"
        )

        config["actual_navigation_steps"] = (
            callback.navigation_steps
        )

        with (run_dir / "config.json").open("w") as file:

            json.dump(
                config,
                file,
                indent=4,
            )

        print(
            "Actual navigation steps:",
            callback.navigation_steps,
        )

    finally:

        train_env.close()

        if eval_env is not None:

            eval_env.close()


if __name__ == "__main__":

    main()
```

### 5.2. Test Individual Skills

Before training, verify that each skill performs its intended behaviour.

For example, execute `SCAN_LEFT`:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --demo-skill SCAN_LEFT
```
Test obstacle bypassing:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --demo-skill BYPASS_RIGHT
```
Test visual target approaching:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --demo-skill APPROACH_TARGET
```
Verify that:

- Left and right rotations have the correct directions.
- MicroDuck moves backwards when executing `RETREAT`.
- MicroDuck stops when executing `WAIT`.
- `APPROACH_TARGET` responds to changes in the visual target position.

If the target is not visible, `APPROACH_TARGET` will generate a zero-velocity command.

### 5.3. Validate the Gymnasium Environment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --check-only
```
Expected output:

```text
Observation shape: (12,)

Action space: Discrete(7)

Environment validation completed.
```
PPO supports both continuous and discrete action spaces, so it remains suitable for the new environment.

### 5.4. Run a Short Training Experiment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 1024 \
    --run-name smoke_test
```
This experiment verifies the skill execution, training loop and validation procedure.

### 5.5. Train the Skill Selection Policy

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 70000 \
    --skill-horizon 3 \
    --seed 0 \
    --run-name ppo
```
Initial configuration:

| Parameter | Value |
| --- | --- |
| Algorithm | PPO |
| Policy | MlpPolicy |
| Observation dimensions | 12 |
| Number of actions | 7 |
| Skill duration | 3 navigation steps |
| Training decisions | 70,000 |
| Learning rate | 0.0003 |
| Rollout length | 512 |
| Batch size | 64 |
| Network architecture | [64, 64] |
| Training targets | 96 |
| Validation targets | 24 |
| Test targets | 32 |

The number of policy timesteps cannot be directly compared with Tutorial 06.

With a skill horizon of three 70,000 skill selections correspond to approximately 210,000 underlying navigation steps at most, excluding additional steps caused by PPO rollout rounding.

Episodes can terminate before completing all three steps. Use the actual navigation step count saved in `config.json` when comparing training budgets.

### 5.6. Monitor Training

Open another termial:

```bash
cd ~/RL_HRI
```
Launch TensorBoard:

```bash
uv run --with tensorboard tensorboard \
    --logdir reinforcement_learning/python_rl/runs/skill_selection \
    --host 127.0.0.1 \
    --port 6006
```
Open:

```text
http://localhost:6006
```

| Metric | Interpretation |
| --- | --- |
| rollout/ep_rew_mean | Mean episode reward |
| validation/success_rate | Successful navigation episodes |
| validation/collision_rate | Episodes containing collisions |
| validation/blocked_success_rate | Success in obstructed scenarios |
| validation/mean_final_distance | Remaining distance to the target |
| training/navigation_steps | Actual underlying navigation steps |

---

## 6. Evaluate and Visualize Skill Selection

### 6.1. Define the Experimental Comparison

We will compare three navigation strategies:

| Controller | Decision Mechanism | Actions |
| --- | --- | --- |
| Continuous Visual PPO | Learned policy | Velocity commands |
| Rule-Based Skill Selection | Manually designed rules | Navigation skills |
| PPO Skill Selection | Learned policy | Navigation skills |

All three controllers use the same visual information and pretrained motor policy.

The rule-based controller provides a useful baseline to determine whether learning skill selection offers an advantage over manually designed decision rules.

### 6.2. Implement the Rule-Based Controller

Create:

```bash
touch "$RL_DIR/evaluation/rule_based_skills.py"
```
Add:

```python
import numpy as np

from controllers.navigation_skills import (
    NavigationSkill,
)

from perception.rgbd_perception import (
    RGBDPerception,
)


class RuleBasedSkillSelector:

    def __init__(self, observation_space):

        self.observation_space = (
            observation_space
        )

        self.obstacle_threshold = (
            0.40 / RGBDPerception.MAX_DEPTH
        )

    def predict(
        self,
        observation,
        deterministic=True,
    ):

        target_visible = (
            observation[0] > 0.5
        )

        left_depth = observation[5]

        centre_visible = (
            observation[6] > 0.5
        )

        centre_depth = observation[7]

        right_depth = observation[9]

        centre_blocked = (
            centre_visible
            and centre_depth < self.obstacle_threshold
        )

        if centre_blocked:

            # Choose the side with the
            # greater estimated clearance.

            if left_depth >= right_depth:

                skill = (
                    NavigationSkill.BYPASS_LEFT
                )

            else:

                skill = (
                    NavigationSkill.BYPASS_RIGHT
                )

        elif target_visible:

            skill = (
                NavigationSkill.APPROACH_TARGET
            )

        else:

            # Search for the target.

            skill = (
                NavigationSkill.SCAN_LEFT
            )

        return (
            np.int64(skill.value),
            None,
        )
```
The rule-based policy implements a simple decision procedure:

```mermaid
flowchart TD

    A["Read Visual Observation"] --> B{"Close obstacle in front?"}

    B -->|Yes| C{"More clearance on left?"}

    C -->|Yes| D["BYPASS_LEFT"]

    C -->|No| E["BYPASS_RIGHT"]

    B -->|No| F{"Target visible?"}

    F -->|Yes| G["APPROACH_TARGET"]

    F -->|No| H["SCAN_LEFT"]
```
The absence of an obstacle detection does not guarantee that the corresponding region is physically unobstructed.

### 6.3. Create the Evaluation Script

Create:

```bash
touch "$RL_DIR/evaluate_skill_selection.py"
```
Add:

```python
import argparse
import json

from collections import Counter

from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

from stable_baselines3 import PPO

from train_skill_selection import (
    create_env as create_skill_env,
)

from train_visual_navigation import (
    create_env as create_visual_env,
)

from evaluation.rule_based_skills import (
    RuleBasedSkillSelector,
)

from evaluation.obstacle_avoidance import (
    make_targets,
    run_episode,
    evaluate_controller,
    summarize_results,
    save_csv,
)


def summarize_skills(results):

    summary = summarize_results(results)

    summary["mean_navigation_steps"] = float(
        np.mean([
            result["navigation_steps"]
            for result in results
        ])
    )

    switches = [
        result["skill_switches"]

        for result in results

        if result["skill_switches"] is not None
    ]

    summary["mean_skill_switches"] = (
        float(np.mean(switches))
        if switches
        else None
    )

    counts = Counter()

    for result in results:

        counts.update(
            result.get("skill_counts", {})
        )

    total = sum(counts.values())

    summary["skill_counts"] = dict(counts)

    summary["skill_distribution"] = {
        name: count / total
        for name, count in counts.items()
    } if total > 0 else {}

    return summary


def plot_results(summaries, output_dir):

    metrics = [
        ("success_rate", "Success Rate"),

        ("collision_rate", "Collision Rate"),

        (
            "blocked_success_rate",
            "Blocked-path Success",
        ),
    ]

    names = list(summaries.keys())

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 5),
    )

    for ax, (metric, title) in zip(
        axes,
        metrics,
    ):

        values = [
            summaries[name][metric] * 100
            for name in names
        ]

        ax.bar(
            names,
            values,
        )

        ax.set_title(title)

        ax.set_ylabel("Percentage (%)")

        ax.set_ylim(
            0,
            100,
        )

        ax.tick_params(
            axis="x",
            labelrotation=25,
        )

    fig.tight_layout()

    fig.savefig(
        output_dir / "controller_comparison.png",
        dpi=200,
    )

    plt.close(fig)

    # Visualize the skill distribution
    # of the learned discrete policy.

    distribution = summaries[
        "PPO Skills"
    ]["skill_distribution"]

    if distribution:

        fig, ax = plt.subplots(
            figsize=(10, 5),
        )

        ax.bar(
            list(distribution.keys()),

            [
                value * 100

                for value in distribution.values()
            ],
        )

        ax.set_ylabel(
            "Skill selections (%)"
        )

        ax.set_title(
            "Learned Skill Distribution"
        )

        ax.tick_params(
            axis="x",
            labelrotation=25,
        )

        fig.tight_layout()

        fig.savefig(
            output_dir
            / "skill_distribution.png",

            dpi=200,
        )

        plt.close(fig)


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
        "--model",
        required=True,
    )

    parser.add_argument(
        "--visual-policy",
        default=None,
    )

    parser.add_argument(
        "--skill-horizon",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--run-dir",
        default="results/skill_selection",
    )

    parser.add_argument(
        "--render",
        action="store_true",
    )

    parser.add_argument(
        "--scenario",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    skill_env = create_skill_env(
        args.scene,

        args.motor_policy,

        skill_horizon=args.skill_horizon,

        render_mode=(
            "human"
            if args.render
            else None
        ),
    )

    visual_env = None

    try:

        targets = make_targets(
            skill_env.scenario_env,
            seed=300,
            n_targets=32,
        )

        model = PPO.load(
            args.model,
            device="cpu",
        )

        if args.render:

            blocked_indices = [
                i

                for i, (_, blocked)
                in enumerate(targets)

                if blocked
            ]

            index = blocked_indices[
                args.scenario
            ]

            target, blocked = targets[index]

            result = run_episode(
                env=skill_env,
                model=model,

                target=target,
                blocked=blocked,

                seed=1000 + index,

                render=True,
            )

            print(
                json.dumps(
                    result,
                    indent=4,
                )
            )

            return

        rule_based = RuleBasedSkillSelector(
            skill_env.observation_space
        )

        controllers = [
            (
                "PPO Skills",
                skill_env,
                model,
            ),

            (
                "Rule-Based Skills",
                skill_env,
                rule_based,
            ),
        ]

        if args.visual_policy:

            visual_env = create_visual_env(
                args.scene,
                args.motor_policy,
            )

            visual_model = PPO.load(
                args.visual_policy,
                device="cpu",
            )

            controllers.append((
                "Continuous PPO",
                visual_env,
                visual_model,
            ))

        output_dir = Path(args.run_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        summaries = {}

        for name, env, controller in controllers:

            results = evaluate_controller(
                env,
                controller,
                targets,
                name,
            )

            summaries[name] = (
                summarize_skills(results)
            )

            filename = (
                name.lower()
                .replace(" ", "_")
                .replace("-", "_")
                + ".csv"
            )

            save_csv(
                results,
                output_dir / filename,
            )

        with (output_dir / "summary.json").open("w") as file:

            json.dump(
                summaries,
                file,
                indent=4,
            )

        print(
            json.dumps(
                summaries,
                indent=4,
            )
        )

        plot_results(
            summaries,
            output_dir,
        )

    finally:

        skill_env.close()

        if visual_env is not None:

            visual_env.close()


if __name__ == "__main__":

    main()
```

### 6.4. Visualize the Learned Policy

Locate the new policy:

```bash
export SKILL_POLICY="$RL_DIR/runs/skill_selection/ppo/seed_0/best_model.zip"
```
Execute it in MuJoCo:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$SKILL_POLICY" \
    --skill-horizon 3 \
    --render
```
Try another blocked-path scenario:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$SKILL_POLICY" \
    --skill-horizon 3 \
    --render \
    --scenario 4
```
The skill horizon used during evaluation should match the horizon used during training.

### 6.5. Compare the Controllers

Locate the continuous visual navigation policy trained in Tutorial 06:

```bash
export VISUAL_POLICY="$RL_DIR/runs/visual_navigation/ppo/seed_0/best_model.zip"
```
Run the evaluation:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$SKILL_POLICY" \
    --visual-policy "$VISUAL_POLICY" \
    --skill-horizon 3 \
    --run-dir "$RL_DIR/results/skill_selection"
```
The following files will be generated:

```text
results/
└── skill_selection/
    ├── ppo_skills.csv
    ├── rule_based_skills.csv
    ├── continuous_ppo.csv
    ├── summary.json
    ├── controller_comparison.png
    └── skill_distribution.png
```

### 6.6. Analyze the Results

Complete the following table:

| Metric | Continuous PPO | Rule-Based Skills | PPO Skills |
| --- | --- | --- | --- |
| Success rate (%) | TBD | TBD | TBD |
| Collision rate (%) | TBD | TBD | TBD |
| Fall rate (%) | TBD | TBD | TBD |
| Blocked-path success (%) | TBD | TBD | TBD |
| Mean final distance (m) | TBD | TBD | TBD |
| Mean navigation steps | TBD | TBD | TBD |
| Mean skill switches | N/A | TBD | TBD |

The main research questions are:

1. Can PPO learn to select appropriate reusable navigation skills?
2. Does learned skill selection improve performance compared with fixed rules?
3. Does hierarchical skill selection offer advantages over continuous velocity control?

### 6.7. Analyze the Learned Skill Distribution

Inspect:

```text
results/skill_selection/skill_distribution.png
```
Possible observations include:

- Frequent use of `APPROACH_TARGET` during successful navigation.
- Increased use of bypassing skills in obstructed scenarios.
- Use of scanning skills when the target is not visible.
- Excessive use of `WAIT`, potentially indicating a stationary policy.
- Frequent switching between turning skills, potentially indicating oscillatory behaviour.

The skill distribution should be interpreted together with the success rate and collision rate. 

A frequently selected skill is not necessarily a useful skill.

---

## 7. Further Experiments and HRI Applications

### Experiment 1 - Skill Execution Duration

Evaluate different skill horizons.

| Experiment | Navigation Steps per Skill | Approximate Duration |
| --- | ---: | ---: |
| A | 1 | 0.20 s |
| B | 3 | 0.60 s |
| C | 5 | 1.00 s |

For example, train a policy with shorter skills:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 204800 \
    --skill-horizon 1 \
    --run-name short_skills
```
Train another policy with longer skills:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 41000 \
    --skill-horizon 5 \
    --run-name long_skills
```
Compare their performance using approximately matched underlying navigation step budgets.

Shorter skills may provide greater responsiveness, while longer skills may reduce unnecessary decision switching.

### Experiment 2 - Skill Library Ablation

Investigate the importance of individual skills b training different skill libraries.

| Experiment | Available Skills |
| --- | --- |
| A | All seven skills |
| B | Without RETREAT |
| C | Without WAIT |
| D | Without BYPASS_LEFT and BYPASS_RIGHT |

Determine which skills contribute to navigation performance.

When modifying the skill library, update the discrete action mapping and retrain the policy.

Previously trained checkpoints must not be used with a different action mapping.

### Experiment 3 - Learn Individual Skills

Replace manually implemented skills with independently learned policies.

For example:

```mermaid
flowchart TD

    A["High-Level Skill Selector"]

    A --> B["Learned Target Approach Policy"]

    A --> C["Learned Obstacle Avoidance Policy"]

    A --> D["Search Controller"]

    A --> E["Standing Controller"]

    B --> F["Shared Motor Policy"]
    C --> F
    D --> F
    E --> F
```
The previous target-reaching and obstacle avoidance policies could serve as starting points.

However, their observation spaces must be supported by the selected architecture. Policies trained with privileged cannot be directly substituted into a visual-only navigation system without supplying compatible observations.

### Experiment 4 - Add Social Interaction Skills

The same architecture can be extended to Human-Robot Interaction.

Possible future skills include:

| Social Skill | Intended Behaviour |
| --- | --- |
| ORIENT_TO_PERSON | Turn towards the interacting person |
| APPROACH_PERSON | Move towards a person while maintaining an appropriate distance |
| LOOK_AT_OBJECT | Orient the head towards an object |
| GREET | Perform a predefined greeting |
| WAIT_FOR_RESPONSE | Wait for a human response |
| RETURN_TO_PERSON | Return to the interaction partner |

These skills require corresponding robot controllers, perception modules and interaction observations.

They are proposed extensions, not implemented behaviours in the current navigation environment.

### Example HRI Scenario

A person asks MicroDuck to approach an object.

```mermaid
flowchart TD

    A["Human Request"] --> B["Identify Requested Object"]

    B --> C["Select SEARCH_OBJECT"]

    C --> D["Select APPROACH_TARGET"]

    D --> E{"Obstacle detected?"}

    E -->|Yes| F["Select OBSTACLE_AVOIDANCE"]

    F --> D

    E -->|No| G{"Object reached?"}

    G -->|No| D

    G -->|Yes| H["Select WAIT"]

    H --> I["Human Interaction Continues"]
```
This architecture separates task-level decisions from motor control.

It can serve as a foundation for future MicroDuck applications involving:

- Human-robot games.
- Joint attention.
- Object navigation.
- Human-guided tasks.
- Adaptive social interaction.

Grasping or collecting objects would require additional manipulation capabilities and controllers.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.
