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

### 3.5. Experimental Reward Configurations

We will compare four configurations.

| Reward Component | Sparse | Dense | Safety | Smooth |
| --- | ---: | ---: | ---: | ---: |
| Target success | +5 | +5 | +5 | +5 |
| Failure penalty | -5 | -5 | -5 | -5 |
| Step cost | -0.01 | -0.01 | -0.01 | -0.01 |
| Progress weight | 0.0 | 2.0 | 2.0 | 2.0 |
| Proximity weight | 0.0 | 0.0 | 0.04 | 0.04 |
| Smoothness weight | 0.0 | 0.0 | 0.0 | 0.01 |

Each experiment introduces one additional reward component.

```mermaid
flowchart LR

    A["A: Sparse"] --> B["B: Dense"]

    B --> C["C: Safety"]

    C --> D["D: Smooth"]

    A -.-> E["Terminal reward and step cost"]

    B -.-> F["Add target progress"]

    C -.-> G["Add obstacle proximity"]

    D -.-> H["Add command smoothness"]
```
The selected weights are initial experimental values and are not assumed to be optimal.

### 3.6. Implement Configurable Reward Functions

Create:

```bash
mkdir -p "$RL_DIR/rewards"

touch "$RL_DIR/rewards/__init__.py"

touch "$RL_DIR/rewards/navigation_rewards.py"
```
Add:

```python
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:

    progress_weight: float = 0.0

    proximity_weight: float = 0.0

    smoothness_weight: float = 0.0

    step_cost: float = 0.01

    success_reward: float = 5.0

    failure_penalty: float = 5.0

    clearance_threshold: float = 0.25


REWARD_CONFIGS = {

    "sparse": RewardConfig(),

    "dense": RewardConfig(
        progress_weight=2.0,
    ),

    "safety": RewardConfig(
        progress_weight=2.0,
        proximity_weight=0.04,
    ),

    "smooth": RewardConfig(
        progress_weight=2.0,
        proximity_weight=0.04,
        smoothness_weight=0.01,
    ),
}


def calculate_reward_terms(
    config,
    previous_distance,
    current_distance,
    clearance,
    action,
    previous_action,
    success=False,
    failure=False,
):

    progress = (
        previous_distance - current_distance
    )

    proximity_risk = np.clip(
        (
            config.clearance_threshold
            - clearance
        ) / config.clearance_threshold,

        0.0,
        1.0,
    )

    action = np.asarray(action)

    previous_action = np.asarray(
        previous_action
    )

    command_change = np.mean(
        (action - previous_action) ** 2
    )

    terminal = 0.0

    if failure:

        terminal = -config.failure_penalty

    elif success:

        terminal = config.success_reward

    return {

        "progress": float(
            config.progress_weight
            * progress
        ),

        "proximity": float(
            -config.proximity_weight
            * proximity_risk
        ),

        "smoothness": float(
            -config.smoothness_weight
            * command_change
        ),

        "time": -config.step_cost,

        "terminal": terminal,
    }
```
Separating the reward calculation from the environment makes it easier to modify, test and compare different reward configurations.

---

## 4. Implement the Reward Environment

### 4.1. Environment Architecture

The reward function will be applied at every navigation step, before rewards are aggregated by the skill selection environment.

```mermaid
flowchart TD

    A["MicroDuckEnv"]

    A --> B["MicroDuckObstacleEnv"]

    B --> C["MicroDuckRewardEnv"]

    C --> D["MicroDuckSkillEnv"]

    D --> E["PPO Policy"]

    F["Visual Navigation Observations"] --> C

    G["Configurable Reward Function"] --> C
```
The PPO agent continues to receive:

- The same 12-dimensional visual observation vector.
- The same seven navigation skills.

Ground-truth positions are used to calculate training rewards and evaluation metrics, but are not added to the policy observations.

### 4.2. Create the Reward Environment

Create:

```bash
touch "$RL_DIR/environments/microduck_reward_env.py"
```
Add:

```python
import numpy as np

from environments.microduck_visual_env import (
    MicroDuckVisualEnv,
)

from rewards.navigation_rewards import (
    REWARD_CONFIGS,
    calculate_reward_terms,
)


class MicroDuckRewardEnv(MicroDuckVisualEnv):

    def __init__(
        self,
        env,
        reward_profile="dense",
    ):

        super().__init__(env)

        if reward_profile not in REWARD_CONFIGS:

            raise ValueError(
                f"Unknown reward profile: "
                f"{reward_profile}"
            )

        self.reward_profile = reward_profile

        self.reward_config = REWARD_CONFIGS[
            reward_profile
        ]

        self.previous_distance = None

        self.last_command = np.zeros(
            2,
            dtype=np.float32,
        )

        self._reset_statistics()

    def _reset_statistics(self):

        self.episode_reward = 0.0

        self.reward_totals = {
            "progress": 0.0,
            "proximity": 0.0,
            "smoothness": 0.0,
            "time": 0.0,
            "terminal": 0.0,
        }

        self.minimum_clearance = np.inf

        self.navigation_steps = 0

        self.near_obstacle_steps = 0

        self.stationary_steps = 0

        self.command_change_sum = 0.0

    def _get_clearance(self):

        robot_xy = self.env.robot_position()

        centres, radii = (
            self.env.obstacle_geometry()
        )

        distances = np.linalg.norm(
            centres - robot_xy,
            axis=1,
        )

        clearances = distances - radii

        return float(
            np.min(clearances)
        )

    def _get_metrics(self):

        denominator = max(
            self.navigation_steps,
            1,
        )

        return {

            "minimum_clearance": float(
                self.minimum_clearance
            ),

            "near_obstacle_fraction": (
                self.near_obstacle_steps
                / denominator
            ),

            "stationary_command_fraction": (
                self.stationary_steps
                / denominator
            ),

            "mean_command_change": (
                self.command_change_sum
                / denominator
            ),
        }

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ):

        observation, info = super().reset(
            seed=seed,
            options=options,
        )

        self._reset_statistics()

        self.previous_distance = float(
            info["distance_to_target"]
        )

        self.last_command.fill(0.0)

        self.minimum_clearance = (
            self._get_clearance()
        )

        info = dict(info)

        info["reward_profile"] = (
            self.reward_profile
        )

        return observation, info

    def step(self, action):

        action = np.clip(
            np.asarray(
                action,
                dtype=np.float32,
            ),

            -1.0,
            1.0,
        )

        (
            observation,
            _,
            terminated,
            truncated,
            info,
        ) = super().step(action)

        info = dict(info)

        distance = float(
            info["distance_to_target"]
        )

        clearance = self._get_clearance()

        if not (
            np.isfinite(distance)
            and np.isfinite(clearance)
        ):

            raise RuntimeError(
                "Invalid simulation state "
                "during reward calculation."
            )

        failure = bool(
            info.get("collision", False)
            or info.get("fell_over", False)
            or info.get("out_of_bounds", False)
        )

        success = bool(
            terminated
            and info.get("is_success", False)
            and not failure
        )

        if terminated and not success:

            failure = True

        info["is_success"] = success

        # Calculate the configurable reward.

        terms = calculate_reward_terms(

            config=self.reward_config,

            previous_distance=(
                self.previous_distance
            ),

            current_distance=distance,

            clearance=clearance,

            action=action,

            previous_action=(
                self.last_command
            ),

            success=success,

            failure=failure,
        )

        reward = float(
            sum(terms.values())
        )

        for name, value in terms.items():

            self.reward_totals[name] += value

        self.episode_reward += reward

        # Collect independent behaviour metrics.

        self.navigation_steps += 1

        self.minimum_clearance = min(
            self.minimum_clearance,
            clearance,
        )

        if (
            clearance
            < self.reward_config.clearance_threshold
        ):

            self.near_obstacle_steps += 1

        if np.all(
            np.abs(action) < 0.05
        ):

            self.stationary_steps += 1

        command_change = np.mean(
            (
                action
                - self.last_command
            ) ** 2
        )

        self.command_change_sum += float(
            command_change
        )

        self.previous_distance = distance

        self.last_command = action.copy()

        # Expose information for logging.

        info["reward_profile"] = (
            self.reward_profile
        )

        info["reward_terms"] = terms

        info["episode_reward_terms"] = (
            self.reward_totals.copy()
        )

        info["reward_metrics"] = (
            self._get_metrics()
        )

        info["episode_reward"] = (
            self.episode_reward
        )

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )
```
All reward components are additive in this tutorial.

Unlike Tutorial 05, the collision penalty does not replace the other reward components on the final step.

This convention is applied consistently to all four experimental configurations.

### 4.3. Extend the Shared Evaluation Functions

Open:

```text
reinforcement_learning/python_rl/evaluation/obstacle_avoidance.py
```
Inside `run_episode()`, add the following fields to the returned results dictionary:

```python
"minimum_clearance": info.get(
    "reward_metrics",
    {},
).get(
    "minimum_clearance"
),

"near_obstacle_fraction": info.get(
    "reward_metrics",
    {},
).get(
    "near_obstacle_fraction"
),

"stationary_command_fraction": info.get(
    "reward_metrics",
    {},
).get(
    "stationary_command_fraction"
),

"mean_command_change": info.get(
    "reward_metrics",
    {},
).get(
    "mean_command_change"
),
```
These metrics will be available when evaluating the new reward environment.

They remain optional for the environments developed in earlier tutorials.

---

## 5. Train and Compare Reward Configurations

### 5.1. Controlled Experimental Design

To isolate the effect of reward design, all experiments must use the same:

- MuJoCo scene.
- Pretrained motor policy.
- Visual perception system.
- Navigation skills.
- Observation and action spaces.
- PPO hyperparameters.
- Training and validation target distributions.
- Evaluation scenarios.
- Training interaction budget.

For this tutorial, we will use a skill horizon of one nevigation step.

This ensures that one PPO decision corresponds to one navigation step and simplifies the comparison of training budgets.

The same seven navigation skillls remain available.

### 5.2. Create the Training Script

Create:

```bash
touch "$RL_DIR/train_reward_design.py"
```
Add:

```python
import argparse
import json

from dataclasses import asdict

from pathlib import Path

from stable_baselines3 import PPO

from stable_baselines3.common.env_checker import (
    check_env,
)

from stable_baselines3.common.monitor import Monitor

from train_obstacle_avoidance import (
    create_env as create_obstacle_env,
    sha256,
)

from train_skill_selection import (
    SkillValidationCallback,
)

from environments.microduck_reward_env import (
    MicroDuckRewardEnv,
)

from environments.microduck_skill_env import (
    MicroDuckSkillEnv,
)

from rewards.navigation_rewards import (
    REWARD_CONFIGS,
)

from evaluation.obstacle_avoidance import (
    make_targets,
)


ROOT = Path(__file__).resolve().parent


def create_env(
    scene,
    motor_policy,
    reward_profile="dense",
    skill_horizon=1,
    render_mode=None,
):

    obstacle_env = create_obstacle_env(
        scene,
        motor_policy,
        render_mode=render_mode,
    )

    reward_env = MicroDuckRewardEnv(
        obstacle_env,
        reward_profile=reward_profile,
    )

    return MicroDuckSkillEnv(
        reward_env,
        skill_horizon=skill_horizon,
    )


class RewardLoggingCallback(
    SkillValidationCallback
):

    def _on_step(self):

        infos = self.locals.get(
            "infos",
            [],
        )

        dones = self.locals.get(
            "dones",
            [],
        )

        for info, done in zip(
            infos,
            dones,
        ):

            if not done:
                continue

            terms = info.get(
                "episode_reward_terms",
                {},
            )

            for name, value in terms.items():

                self.logger.record_mean(
                    f"reward_terms/{name}",
                    float(value),
                )

            metrics = info.get(
                "reward_metrics",
                {},
            )

            for name, value in metrics.items():

                self.logger.record_mean(
                    f"behaviour/{name}",
                    float(value),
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
        "--profile",
        choices=list(REWARD_CONFIGS.keys()),
        required=True,
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=102400,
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

    args = parser.parse_args()

    train_env = create_env(
        args.scene,
        args.motor_policy,
        reward_profile=args.profile,
    )

    eval_env = None

    try:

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
                seed=0,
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
                "Reward configuration:",
                REWARD_CONFIGS[args.profile],
            )

            return

        # All policies are validated using the
        # same reference reward.

        eval_env = create_env(
            args.scene,
            args.motor_policy,
            reward_profile="dense",
        )

        validation_targets = make_targets(
            eval_env.scenario_env,
            seed=200,
            n_targets=24,
        )

        run_dir = (
            ROOT
            / "runs"
            / "reward_design"
            / args.run_name
            / args.profile
            / f"seed_{args.seed}"
        )

        run_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        config = vars(args).copy()

        config["reward_config"] = asdict(
            REWARD_CONFIGS[args.profile]
        )

        config["skill_horizon"] = 1

        config["scene_sha256"] = sha256(
            args.scene
        )

        config["motor_policy_sha256"] = sha256(
            args.motor_policy
        )

        config["train_target_seed"] = 100

        config["validation_target_seed"] = 200

        config["test_target_seed"] = 300

        config["validation_reward"] = "dense"

        with (run_dir / "config.json").open("w") as file:

            json.dump(
                config,
                file,
                indent=4,
            )

        model = PPO(
            policy="MlpPolicy",

            env=Monitor(
                train_env,
                filename=str(
                    run_dir / "monitor.csv"
                ),
            ),

            learning_rate=3e-4,

            n_steps=512,

            batch_size=64,

            n_epochs=10,

            gamma=0.99,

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

        callback = RewardLoggingCallback(
            eval_env,
            validation_targets,
            run_dir,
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

    finally:

        train_env.close()

        if eval_env is not None:

            eval_env.close()


if __name__ == "__main__":

    main()
```

### 5.3. Validate the Environment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_reward_design.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --profile safety \
    --check-only
```
Verify that the observation and action spaces remain unchanged:

```text
Observation shape: (12,)

Action space: Discrete(7)
```

### 5.4. Run a Short Training Experiment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_reward_design.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --profile smooth \
    --timesteps 1024 \
    --run-name smoke_test
```
Do not start the full experimental comparison until this experiment runs successfully.

### 5.5. Train All Reward Configurations

Execute:

```bash
for PROFILE in sparse dense safety smooth; do

    run_rl --project "$MICRODUCK_RL" \
        python "$RL_DIR/train_reward_design.py" \
        --scene "$VISUAL_SCENE" \
        --motor-policy "$MICRODUCK_POLICY" \
        --profile "$PROFILE" \
        --timesteps 102400 \
        --seed 0 \
        --run-name ppo

done
```
The four models will be saved independently:

```text
runs/
└── reward_design/
    └── ppo/
        ├── sparse/
        │   └── seed_0/
        ├── dense/
        │   └── seed_0/
        ├── safety/
        │   └── seed_0/
        └── smooth/
            └── seed_0/
```
Each directory contains:

```text
best_model.zip

final_model.zip

config.json

best_validation_results.csv

monitor.csv

tensorboard/
```

### 5.6. Repeat the Experiments with Multiple Seeds

For a more reliable comparison, use at least three independent training seeds.

If seed 0 has already completed, execute:

```bash
for PROFILE in sparse dense safety smooth; do

    for SEED in 1 2; do

        run_rl --project "$MICRODUCK_RL" \
            python "$RL_DIR/train_reward_design.py" \
            --scene "$VISUAL_SCENE" \
            --motor-policy "$MICRODUCK_POLICY" \
            --profile "$PROFILE" \
            --timesteps 102400 \
            --seed "$SEED" \
            --run-name ppo

    done

done
```
This results in twelve independent training experiments.

For an initial exploratory study, fewer timesteps or a single seed can be uased before running the complete experiment.

### 5.7. Monitor the Individual Reward Components

Launch TensorBoard:

```bash
uv run --with tensorboard tensorboard \
    --logdir "$RL_DIR/runs/reward_design" \
    --host 127.0.0.1 \
    --port 6006
```
Open:

```text
http://localhost:6006
```
The additional reward metrics include:

| TensorBoard Metric | Description |
| --- | --- |
| reward_terms/progress | Accumulated target progress reward |
| reward_terms/proximity | Accumulated obstacle proximity penalty |
| reward_terms/smoothness | Accumulated command change penalty |
| reward_terms/time | Accumulated time cost |
| reward_terms/terminal | Success or failure reward |
| behaviour/minimum_clearance | Minimum approximate obstacle clearance |
| behaviour/stationary_command_fraction | Fraction of near-zero velocity commands |
| behaviour/mean_command_change | Average command change |
| validation/success_rate | Validation success rate |
| validation/collision_rate | Validation collision rate |

Inspect the maginute of the individual components.

A component that is much larger than the others may dominate the optimization process.

---

## 6. Evaluate the Learned Behaviours.

### 6.1. Evaluation Metrics

Different reward configurations produce different numerical reward values.

Consequently, their training rewards should not be directly comapred as if they were the same objective.

Instead, evaluate all policies using common behavioural metrics.

| Metric | Desired Evolution |
| --- | --- |
| Success rate | Increase |
| Collision rate | Decrease |
| Fall rate | Decrease |
| Blocked-path success rate | Increase |
| Mean final distance | Decrease |
| Minimum obstacle clearance | Increase, while maintaining success |
| Near-obstacle fraction | Decrease |
| Mean command change | Decrease, while maintaining success |
| Stationary command fraction | Depends on the task |

A very low collision rate is not useful if MicroDuck achieves it by refusing to move.

### 6.2. Create the Evaluation Script

Create:

```bash
touch "$RL_DIR/evaluate_reward_design.py"
```
Add:

```python
import argparse
import json

from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

from stable_baselines3 import PPO

from train_reward_design import (
    create_env,
)

from rewards.navigation_rewards import (
    REWARD_CONFIGS,
)

from train_obstacle_avoidance import (
    sha256,
)

from evaluation.obstacle_avoidance import (
    make_targets,
    evaluate_controller,
    summarize_results,
    save_csv,
)


EXTRA_METRICS = [

    "minimum_clearance",

    "near_obstacle_fraction",

    "stationary_command_fraction",

    "mean_command_change",
]


def summarize_experiment(results):

    summary = summarize_results(
        results
    )

    for metric in EXTRA_METRICS:

        summary[metric] = float(
            np.mean([
                result[metric]
                for result in results
            ])
        )

    summary["mean_navigation_steps"] = float(
        np.mean([
            result["navigation_steps"]
            for result in results
        ])
    )

    return summary


def aggregate_seeds(seed_results):

    metrics = list(
        seed_results[0].keys()
    )

    aggregated = {}

    for metric in metrics:

        values = [
            result[metric]
            for result in seed_results
            if result[metric] is not None
        ]

        if not values:

            aggregated[metric] = {
                "mean": None,
                "std": None,
            }

            continue

        aggregated[metric] = {

            "mean": float(
                np.mean(values)
            ),

            "std": float(
                np.std(values, ddof=1)
            ) if len(values) > 1 else None,
        }

    return aggregated


def plot_results(
    summaries,
    output_dir,
):

    metrics = [

        (
            "success_rate",
            "Success Rate",
            "%",
            100,
        ),

        (
            "collision_rate",
            "Collision Rate",
            "%",
            100,
        ),

        (
            "minimum_clearance",
            "Minimum Clearance",
            "m",
            1,
        ),

        (
            "mean_command_change",
            "Command Change",
            "Normalized squared difference",
            1,
        ),

        (
            "near_obstacle_fraction",
            "Near-obstacle Steps",
            "%",
            100,
        ),

        (
            "stationary_command_fraction",
            "Stationary Commands",
            "%",
            100,
        ),
    ]

    names = list(
        summaries.keys()
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8),
    )

    for ax, (
        metric,
        title,
        unit,
        scale,
    ) in zip(
        axes.flatten(),
        metrics,
    ):

        means = [

            summaries[name][metric]["mean"]
            * scale

            for name in names
        ]

        stds = [

            (
                summaries[name][metric]["std"]
                or 0.0
            ) * scale

            for name in names
        ]

        ax.bar(
            names,

            means,

            yerr=stds,

            capsize=4,
        )

        ax.set_title(title)

        ax.set_ylabel(unit)

        ax.tick_params(
            axis="x",
            labelrotation=15,
        )

    fig.tight_layout()

    fig.savefig(
        output_dir / "reward_comparison.png",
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
        "--run-dir",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        default="results/reward_design",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
    )

    parser.add_argument(
        "--profiles",

        nargs="+",

        choices=list(
            REWARD_CONFIGS.keys()
        ),

        default=list(
            REWARD_CONFIGS.keys()
        ),
    )

    args = parser.parse_args()

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir = Path(
        args.run_dir
    )

    # Use a common reference reward for
    # every evaluated policy.

    env = create_env(
        args.scene,
        args.motor_policy,
        reward_profile="dense",
        skill_horizon=1,
    )

    try:

        targets = make_targets(
            env.scenario_env,
            seed=300,
            n_targets=32,
        )

        summaries = {}

        individual_results = {}

        for profile in args.profiles:

            seed_summaries = []

            individual_results[profile] = {}

            for seed in args.seeds:

                experiment_dir = (
                    run_dir
                    / profile
                    / f"seed_{seed}"
                )

                with (
                    experiment_dir / "config.json"
                ).open() as file:

                    config = json.load(file)

                if config["skill_horizon"] != 1:

                    raise ValueError(
                        "The evaluation expects "
                        "a skill horizon of one."
                    )

                if (
                    config["scene_sha256"]
                    != sha256(args.scene)
                    or config["motor_policy_sha256"]
                    != sha256(args.motor_policy)
                ):

                    raise ValueError(
                        "Scene or motor policy differs "
                        "from the training configuration."
                    )

                checkpoint = (
                    experiment_dir
                    / "best_model.zip"
                )

                model = PPO.load(
                    checkpoint,
                    device="cpu",
                )

                results = evaluate_controller(

                    env,

                    model,

                    targets,

                    f"{profile}_seed_{seed}",
                )

                for result in results:

                    result["training_profile"] = (
                        profile
                    )

                    result["training_seed"] = seed

                summary = summarize_experiment(
                    results
                )

                seed_summaries.append(
                    summary
                )

                individual_results[profile][
                    str(seed)
                ] = summary

                save_csv(
                    results,

                    output_dir
                    / f"{profile}_seed_{seed}.csv",
                )

            summaries[profile] = (
                aggregate_seeds(seed_summaries)
            )

        with (
            output_dir / "individual_results.json"
        ).open("w") as file:

            json.dump(
                individual_results,
                file,
                indent=4,
            )

        with (
            output_dir / "summary.json"
        ).open("w") as file:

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

        env.close()


if __name__ == "__main__":

    main()
```

### 6.3. Run the Evaluation

For an initial experiment with one training seed:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_reward_design.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --run-dir "$RL_DIR/runs/reward_design/ppo" \
    --output-dir "$RL_DIR/results/reward_design" \
    --seeds 0
```
For the complete experiment using three seeds:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_reward_design.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --run-dir "$RL_DIR/runs/reward_design/ppo" \
    --output-dir "$RL_DIR/results/reward_design" \
    --seeds 0 1 2
```
The script generates:

```text
results/
└── reward_design/
    ├── sparse_seed_0.csv
    ├── dense_seed_0.csv
    ├── safety_seed_0.csv
    ├── smooth_seed_0.csv
    ├── individual_results.json
    ├── summary.json
    └── reward_comparison.png
```
Additional CSV files are generated when more seeds are evaluated.

The summary reports the mean and, when multiple seeds are available, the sample deviation across independent training runs.

### 6.4. Visualize Individual Policies

Reuse the visualization script implemented in Tutorial 07.

For example, visualize the policy trained using the safety-aware reward:

```bash
export SAFETY_POLICY="$RL_DIR/runs/reward_design/ppo/safety/seed_0/best_model.zip"
```

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$SAFETY_POLICY" \
    --skill-horizon 1 \
    --render
```
The visualization script uses the original skill environment. This is sufficient for executing the learned policy, since the reward does not determine actions during inference.

Visualize the other policies using the same scenario.

### 6.5. Compare the Results

Complete the following table:

| Metric | Sparse | Dense | Safety | Smooth |
| --- | --- | --- | --- | --- |
| Success rate (%) | TBD | TBD | TBD | TBD |
| Collision rate (%) | TBD | TBD | TBD | TBD |
| Blocked-path success (%) | TBD | TBD | TBD | TBD |
| Mean final distance (m) | TBD | TBD | TBD | TBD |
| Mean minimum clearance (m) | TBD | TBD | TBD | TBD |
| Near-obstacle steps (%) | TBD | TBD | TBD | TBD |
| Stationary commands (%) | TBD | TBD | TBD | TBD |
| Mean command change | TBD | TBD | TBD | TBD |

The objective is not necessarily to identify a configuration that outperforms all others on every metric.

Instead, we want to understand the trade-offs between task performance, obstacle clearance and command smoothness.

---

## 7. Reward Analysis and Further Experiments

### 7.1. Detect Unintended Behaviours

A reinforcement learning agent optimizes its reward, not necessarily the behaviour intended by the developer.

| Observed Behaviour | Possible Explanation |
| --- | --- |
| MicroDuck refuses to move | Excessive collision or proximity penalties |
| MicroDuck frequently collides | Insufficient cost of unsafe navigation |
| MicroDuck takes unnecessary detours | Excessive proximity penalty |
| MicroDuck oscillates between directions | Insufficient temporal information or unstable navigation decisions |
| MicroDuck stops before reaching the target | Excessive smoothness penalty or inadequate success incentive |
| MicroDuck moves directly towards obstacles | Excessive emphasis on immediate target progress |

These are examples of behaviours to investigate, rather than guaranteed consequences of individual reward weights.

### 7.2. Reward Weight Sensitivity

Modify the reward weights in:

```text
reinforcement_learning/python_rl/rewards/navigation_rewards.py
```
For example, introduce two additional configurations:

```python
"safety_low": RewardConfig(
    progress_weight=2.0,
    proximity_weight=0.01,
),

"safety_high": RewardConfig(
    progress_weight=2.0,
    proximity_weight=0.10,
),
```
Suggested experiment:

| Configuration | Proximity Weight |
| --- | ---: |
| Low | 0.01 |
| Medium | 0.04 |
| High | 0.10 |

Train each configuration while keeping all other parameters unchanged.

Evaluate whether increasing the safety-related penalty improves obstacle clearance without substantially reducing task success.

Reward penalties alone do not provide formal safety guarantees.

### 7.3. Investigate Reward Shaping

The distance-based progress reward used in this tutorial is a simple shaping heuristic.

An alternative is potential-based reward shaping:

```math
F(s_t,s_{t+1}) =
\gamma \Phi(s_{t+1}) - \Phi(s_t)
```
A possible potential function is:

```math
\Phi(s) = -d(s)
```
Where `d(s)` represents the distance to the target.

Under the appropriate assumptions and terminal-state treatment, potential-based shaping can preserve the optimal policy of the original Markov decision process.

This is not automatically guaranteed for arbitrary proximity, smoothness or progress penalties.

### 7.4. Design Rewards for Human-Robot Interaction

The same experimental methodology can be applied to social interaction tasks.

For example, imagine MicroDuck playing an interactive game with a person.

Possible reward components include:

| Objective | Possible Measurement |
| --- | --- |
| Task completion | Correct game response |
| Responsiveness | Time required to react to a person |
| Assistance | Successful task completion after a hint |
| Unnecessary interventions | Number of unsolicited hints |
| Social navigation | Distance and orientation relative to the person |
| Interaction continuity | Successful completion of interaction turns |

```mermaid
flowchart TD

    A["Human-Robot Interaction"]

    A --> B["Task Performance"]
    A --> C["Response Time"]
    A --> D["Interaction Behaviour"]

    B --> E["Reward Function"]
    C --> E
    D --> E

    E --> F["High-Level Policy"]

    F --> G["Select Robot Behaviour"]

    G --> A
```
Unlike conventional navigation rewards, social rewards may depend on human preferences and context.

For example, providing more assistance is not necessarily better if the person wants to complete the task independently.

These future reward functions should be validated against appropriate interaction metrics and, where relevant, human evaluations.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.
