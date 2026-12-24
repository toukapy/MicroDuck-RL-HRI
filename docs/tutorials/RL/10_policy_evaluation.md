# Tutorial 10 - MicroDuck Policy Evaluation 

## Table of Contents

- [1. Overview](#1-overview)
- [2. Experimental Evaluation Protocol](#2-experimental-evaluation-protocol)
- [3. Create an Independent Test Suite](#3-create-an-independent-test-suite)
- [4. Implement the Evaluation Metrics](#4-implement-the-evaluation-metrics)
- [5. Create the Unified Policy Evaluator](#5-create-the-unified-policy-evaluator)
- [6. Run and Visualize the Evaluation](#6-run-and-visualize-the-evaluation)
- [7. Analyze and Report the Results](#7-analyze-and-report-the-results)

---

## 1. Overview

Throughout the previous tutorials, we have developed different reinforcement learning policies for MicroDuck.

These policies address different aspects of robot navigation:

- Target reaching.
- Obstacle avoidance.
- Visual navigation.
- Hierarchical skill selection.
- Reward optimization.
- Curriculum learning.

However, successful training does not necessarily mean tghat a policy performs well on independent scenarios.

In this tutorial, we will implement a unified evaluation framework that allows different MicroDuck polciies to be compare dusing the same experimental conditions.

```mermaid
flowchart TD

    A["Independent Test Scenarios"]

    A --> B["Target Reaching Policy"]
    A --> C["Obstacle Avoidance Policy"]
    A --> D["Visual Navigation Policy"]
    A --> E["Skill Selection Policy"]
    A --> F["Curriculum Learning Policy"]

    B --> G["Common MuJoCo Environment"]
    C --> G
    D --> G
    E --> G
    F --> G

    G --> H["Record Robot Behaviour"]

    H --> I["Navigation Metrics"]
    H --> J["Collision Metrics"]
    H --> K["Robot Trajectories"]
    H --> L["Failure Analysis"]

    I --> M["Experimental Report"]
    J --> M
    K --> M
    L --> M
```

### Learning Objectives

- Understand the difference between training, validation and testing.
- Design reproducible robot navigation experiments.
- Evaluate policies with different observation and action spaces.
- Record and visualize robot trajectories.
- Identify common failure conditions.
- Compare independent training runs.
- Present reinforcement learning results using appropriate metrics.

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

Set the evaluation scene:

```bash
export VISUAL_SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_visual.xml"
```

Reuse the pretrained motor policy:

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

---

## 2. Experimental Evaluation Protocol

### 2.1. Training, Validation and Testing

A complete reinforcement learning experiment should distinguish between three types of scenarios.

| Dataset | Purpose |
| --- | --- |
| Training | Learn policy parameters |
| Validation | Select checkpoints and hyperparameters |
| Testing | Measure final policy performance |

```mermaid
flowchart LR

    A["Training Scenarios"] --> B["Train Policy"]

    B --> C["Validation Scenarios"]

    C --> D["Select Best Checkpoint"]

    D --> E["Independent Test Scenarios"]

    E --> F["Final Results"]
```
Test scenarios should not be used to select the best checkpoint or modify reward weights.

If a policy is modified after examining test results, a new independent test set should be reserved for the final evaluation.

### 2.2. Policies to Evaluate

The previous tutorials introduced different policy interfaces.

| Policy | Observation Dimensions | Action Space |
| --- | ---: | --- |
| Target Reaching | 11 | Continuous |
| Obstacle Avoidance | 20 | Continuous |
| Visual Navigation | 12 | Continuous |
| Skill Selection | 12 | Discrete |
| Reward Design | 12 | Discrete |
| Curriculum Learning | 12 | Discrete |

The evaluator must provide each policy with the observation format used during training. The same pretrained ONNX motor policy is used by all navigation controllers.

### 2.3. Controlled Evaluation Conditions

All policies should use:

- The same evaluation scene.
- The same motor policy.
- Identical target positions.
- Identical initial robot conditions.
- The same maximum episode duration.
- The same collision detection mechanism.

Different policies may have received different amounts of training.

Consequently, a comparison of the available checkpoints is a descriptive performance comparison. To study learning efficiency or isolate a particular algorithmic improvement, matched training budgets and controlled training experiments are required.

### 2.4. Evaluation Scenarios

The independent test set will contain 64 target positions.

| Scenario Type | Number of Targets |
| --- | ---: |
| Approximately unobstructed direct path | 32 |
| Approximately blocked direct path | 32 |
| **Total** | **64** |

The target positions will be generated using a new random seed that has not been used during previous tutorials. This evaluates generalization to new target positions within the existing obstacle layout.

Generalization to entirely new obstacle layouts requires additional experiments.

---

## 3. Create an Independent Test Suite

Instead of randomly generating new scenarios every time a policy is evaluated, we will save a fixed test suite in JSON format.

Create:

```bash
mkdir -p "$RL_DIR/evaluation"

touch "$RL_DIR/evaluation/test_suite.py"
```
Add:

```python
import json

from pathlib import Path

from train_obstacle_avoidance import (
    create_env,
    sha256,
)

from evaluation.obstacle_avoidance import (
    make_targets,
)


def create_test_suite(
    scene,
    motor_policy,
    filename,
    seed=9001,
    n_targets=64,
):

    filename = Path(filename)

    if filename.exists():
        raise FileExistsError(
            f"Test suite already exists: {filename}"
        )

    env = create_env(
        scene,
        motor_policy,
    )

    try:

        targets = make_targets(
            env,
            seed=seed,
            n_targets=n_targets,
        )

        start = env.robot_position()

        centres, radii = env.obstacle_geometry()

        scenarios = []

        for i, (target, blocked) in enumerate(
            targets
        ):

            scenarios.append({

                "id": f"s{i:03d}",

                "target_xy": target.tolist(),

                "blocked": bool(blocked),

                "reset_seed": 20000 + i,
            })

        suite = {

            "suite_seed": seed,

            "number_of_scenarios": (
                len(scenarios)
            ),

            "scene_sha256": sha256(
                scene
            ),

            "motor_policy_sha256": sha256(
                motor_policy
            ),

            "robot_start": start.tolist(),

            "obstacle_centres": (
                centres.tolist()
            ),

            "obstacle_radii": (
                radii.tolist()
            ),

            "scenarios": scenarios,
        }

        filename.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with filename.open("w") as file:

            json.dump(
                suite,
                file,
                indent=4,
            )

        print(
            "Test suite saved:",
            filename,
        )

        return suite

    finally:

        env.close()


def load_test_suite(
    filename,
    scene,
    motor_policy,
):

    with Path(filename).open() as file:

        suite = json.load(file)

    if suite["scene_sha256"] != sha256(scene):

        raise ValueError(
            "The evaluation scene differs "
            "from the test suite scene."
        )

    if (
        suite["motor_policy_sha256"]
        != sha256(motor_policy)
    ):

        raise ValueError(
            "The motor policy differs "
            "from the test suite motor policy."
        )

    return suite
```
The test suite stores:

- Target coordinates.
- Scenario identifiers.
- Scenario types.
- Reset seeds.
- Obstacle bounding circles.
- Scene and motor policy checksums.

Once generated, the same test suite must be reused for all policy comparisons.

---

## 4. Implement the Evaluation Metrics

### 4.1. Task Performance

| Metric | Description |
| --- | --- |
| Success rate | Percentage of episodes in which the target is reached successfully |
| Final target distance | Remaining distance to the target |
| Blocked-path success rate | Success rate on approximately obstructed scenarios |
| Direct-path success rate | Success rate on approximately unobstructed scenarios |

The success rate is calculated as:

```math
SuccessRate =
\frac{N_{successful}}{N_{episodes}}
\times 100
```

### 4.2. Safety and Stability

| Metric | Description |
| --- | --- |
| Collision rate | Percentage of episodes with obstacle collisions |
| Fall rate | Percentage of episodes in which MicroDuck falls |
| Minimum clearance | Minimum approximate horizontal obstacle clearance |
| Near-obstacle fraction | Fraction of navigation steps below the clearance threshold |
| Timeout rate | Percentage of episodes that reach the time limit |

Collision and fall rates are measured independently because both events may occur during the same episode.

### 4.3. Navigation Efficiency

Additional metrics include:

- Distance travelled.
- Number of navigation steps.
- Number of high-level policy decisions.
- Simulated episode duration.
- Mean change in navigation commands.
- Fraction of stationary velocity commands.

Path length and duration should also be analysed separately for successful episodes. Otherwise, a policy that immediately fails could incorrectly appear to be more efficient.

### 4.4. Record Navigation Trajectories

We will introduce an evaluation-only Gymnasium wrapper that records robot behaviour at every underlying navigation step.

Importantly, this wrapper is also compatible with multi-step skill execution.

Create:

```bash
touch "$RL_DIR/evaluation/navigation_audit.py"
```
Add:

```python
import gymnasium as gym

import numpy as np


class NavigationAudit(gym.Wrapper):

    def __init__(
        self,
        env,
        obstacle_env,
    ):

        super().__init__(env)

        self.obstacle_env = obstacle_env

        self.trace = []

        self.previous_position = None

        self.previous_command = None

        self.start_time = 0.0

    def get_clearance(self):

        position = (
            self.obstacle_env.robot_position()
        )

        centres, radii = (
            self.obstacle_env.obstacle_geometry()
        )

        distances = np.linalg.norm(
            centres - position,
            axis=1,
        )

        return float(
            np.min(distances - radii)
        )

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ):

        observation, info = self.env.reset(
            seed=seed,
            options=options,
        )

        position = (
            self.obstacle_env.robot_position()
        )

        self.previous_position = (
            position.copy()
        )

        self.previous_command = np.zeros(
            2,
            dtype=np.float32,
        )

        self.start_time = float(
            self.obstacle_env.data.time
        )

        self.trace = [{

            "navigation_step": 0,

            "time_s": 0.0,

            "robot_x": float(position[0]),

            "robot_y": float(position[1]),

            "distance_to_target": float(
                info["distance_to_target"]
            ),

            "clearance": (
                self.get_clearance()
            ),

            "linear_command": 0.0,

            "angular_command": 0.0,

            "displacement": 0.0,

            "command_change": 0.0,

            "stationary_command": 0,

            "target_visible": info.get(
                "target_visible"
            ),

            "collision": 0,

            "skill": "",
        }]

        return observation, info

    def step(self, action):

        command = np.clip(
            np.asarray(
                action,
                dtype=np.float32,
            ),

            -1.0,
            1.0,
        )

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = self.env.step(command)

        position = (
            self.obstacle_env.robot_position()
        )

        displacement = np.linalg.norm(

            position
            - self.previous_position
        )

        command_change = np.mean(

            (
                command
                - self.previous_command
            ) ** 2
        )

        elapsed_time = (

            float(
                self.obstacle_env.data.time
            )

            - self.start_time
        )

        self.trace.append({

            "navigation_step": len(
                self.trace
            ),

            "time_s": elapsed_time,

            "robot_x": float(position[0]),

            "robot_y": float(position[1]),

            "distance_to_target": float(
                info["distance_to_target"]
            ),

            "clearance": (
                self.get_clearance()
            ),

            "linear_command": float(
                command[0]
            ),

            "angular_command": float(
                command[1]
            ),

            "displacement": float(
                displacement
            ),

            "command_change": float(
                command_change
            ),

            "stationary_command": int(
                np.all(
                    np.abs(command) < 0.05
                )
            ),

            "target_visible": info.get(
                "target_visible"
            ),

            "collision": int(
                info.get("collision", False)
            ),

            "skill": "",
        })

        self.previous_position = (
            position.copy()
        )

        self.previous_command = (
            command.copy()
        )

        return (

            observation,

            reward,

            terminated,

            truncated,

            info,
        )

    def episode_statistics(self):

        steps = self.trace[1:]

        if not steps:
            raise RuntimeError(
                "No navigation steps recorded."
            )

        return {

            "navigation_steps": len(
                steps
            ),

            "duration_s": self.trace[-1][
                "time_s"
            ],

            "path_length_m": float(
                sum(
                    row["displacement"]
                    for row in steps
                )
            ),

            "minimum_clearance_m": float(
                min(
                    row["clearance"]
                    for row in self.trace
                )
            ),

            "near_obstacle_fraction": float(
                np.mean([
                    row["clearance"] < 0.25
                    for row in steps
                ])
            ),

            "mean_command_change": float(
                np.mean([
                    row["command_change"]
                    for row in steps
                ])
            ),

            "stationary_command_fraction": float(
                np.mean([
                    row["stationary_command"]
                    for row in steps
                ])
            ),
        }
```
The audit wrapper does not change policy observations, rewards or termination conditions. It only records additional information.

The clearance metric is an approximate geometric measurement based on obstacle bounding circles. It does not replace physical collision detection.

---

## 5. Create the Unified Policy Evaluator

### 5.1. Define the Policy Manifest

Create a JSON file listing the models that will be evaluated.

```bash
touch "$RL_DIR/policy_manifest.json"
```
Example:

```json
[
    {
        "name": "Target Reaching",
        "seed": 0,
        "kind": "target",
        "model": "runs/target_reaching/ppo/seed_0/best_model.zip"
    },
    {
        "name": "Obstacle Avoidance",
        "seed": 0,
        "kind": "obstacle",
        "model": "runs/obstacle_avoidance/ppo/seed_0/best_model.zip"
    },
    {
        "name": "Visual Navigation",
        "seed": 0,
        "kind": "visual",
        "model": "runs/visual_navigation/ppo/seed_0/best_model.zip"
    },
    {
        "name": "Rule-Based Skills",
        "seed": 0,
        "kind": "rule",
        "skill_horizon": 1
    },
    {
        "name": "PPO Skill Selection",
        "seed": 0,
        "kind": "skill",
        "skill_horizon": 3,
        "model": "runs/skill_selection/ppo/seed_0/best_model.zip"
    },
    {
        "name": "Safety Reward",
        "seed": 0,
        "kind": "skill",
        "skill_horizon": 1,
        "model": "runs/reward_design/ppo/safety/seed_0/best_model.zip"
    },
    {
        "name": "Adaptive Curriculum",
        "seed": 0,
        "kind": "skill",
        "skill_horizon": 1,
        "model": "runs/curriculum/ppo/adaptive/seed_0/best_model.zip"
    }
]
```
Adjust the model paths according to your previous training experiments. You can remove any policy that has not been trained.

> The `kind` field defines how the policy must interact with the simulation.

| Kind | Policy Interface |
| --- | --- |
| target | 11-dimensional ground-truth observations |
| obstacle | 20-dimensional ground-truth observations |
| visual | 12-dimensional visual observations |
| skill | Visual observations and discrete actions |
| rule | Rule-based skill selection |

These paths refer to Stable-Baseline3 high-level policy checkpoints. MJLab locomotion checkpoints are not interchangeable with these `.zip` files.

### 5.2. Create Compatible Evaluation Environments

The different policies cannot directly share the same observation wrapper. However, they can share the same underlying MuJoCo simulation and physical task.

```mermaid
flowchart TD

    A["MicroDuck MuJoCo Environment"]

    A --> B["MicroDuckObstacleEnv"]

    B --> C["Ground-truth Observations"]
    B --> D["MicroDuckVisualEnv"]

    C --> E["Target Reaching PPO"]
    C --> F["Obstacle Avoidance PPO"]

    D --> G["Visual Navigation PPO"]

    D --> H["MicroDuckSkillEnv"]

    H --> I["Skill Selection PPO"]
    H --> J["Reward-Optimized PPO"]
    H --> K["Curriculum PPO"]
```
Create:

```bash
touch "$RL_DIR/evaluation/policy_adapters.py"
```
Add:

```python
import json

from pathlib import Path

import numpy as np

from gymnasium import spaces

from stable_baselines3 import PPO

from train_obstacle_avoidance import (
    create_env as create_obstacle_env,
    sha256,
)

from environments.microduck_visual_env import (
    MicroDuckVisualEnv,
)

from environments.microduck_skill_env import (
    MicroDuckSkillEnv,
)

from controllers.navigation_skills import (
    NavigationSkill,
)

from evaluation.rule_based_skills import (
    RuleBasedSkillSelector,
)

from evaluation.navigation_audit import (
    NavigationAudit,
)


def create_policy_environment(
    kind,
    scene,
    motor_policy,
    skill_horizon=1,
    render_mode=None,
):

    obstacle_env = create_obstacle_env(

        scene,

        motor_policy,

        render_mode=render_mode,
    )

    if kind in (
        "target",
        "obstacle",
    ):

        audit = NavigationAudit(

            obstacle_env,

            obstacle_env,
        )

        return audit, audit

    if kind not in (
        "visual",
        "skill",
        "rule",
    ):

        obstacle_env.close()

        raise ValueError(
            f"Unknown policy kind: {kind}"
        )

    visual_env = MicroDuckVisualEnv(
        obstacle_env
    )

    audit = NavigationAudit(

        visual_env,

        obstacle_env,
    )

    if kind == "visual":

        return audit, audit

    skill_env = MicroDuckSkillEnv(

        audit,

        skill_horizon=skill_horizon,
    )

    return skill_env, audit


def load_controller(
    entry,
    manifest_directory,
    env,
    motor_policy,
):

    kind = entry["kind"]

    if kind == "rule":

        controller = RuleBasedSkillSelector(
            env.observation_space
        )

        return controller, None

    model_path = Path(
        entry["model"]
    )

    if not model_path.is_absolute():

        model_path = (

            manifest_directory

            / model_path
        )

    model_path = model_path.resolve()

    model = PPO.load(

        model_path,

        device="cpu",
    )

    expected_dimensions = {

        "target": 11,

        "obstacle": 20,

        "visual": 12,

        "skill": 12,
    }

    expected_shape = (
        expected_dimensions[kind],
    )

    if model.observation_space.shape != expected_shape:

        raise ValueError(
            f"Unexpected observation shape "
            f"for {model_path}."
        )

    if kind == "skill":

        if not isinstance(
            model.action_space,
            spaces.Discrete,
        ):

            raise ValueError(
                "Expected a discrete skill policy."
            )

        if model.action_space.n != len(
            NavigationSkill
        ):

            raise ValueError(
                "The skill library is incompatible."
            )

    else:

        if not isinstance(
            model.action_space,
            spaces.Box,
        ):

            raise ValueError(
                "Expected a continuous policy."
            )

        if model.action_space.shape != (2,):

            raise ValueError(
                "Expected two velocity commands."
            )

        if not (
            np.allclose(
                model.action_space.low,
                -1.0,
            )

            and np.allclose(
                model.action_space.high,
                1.0,
            )
        ):

            raise ValueError(
                "Unexpected action normalization."
            )

    # Check training metadata when available.

    config_path = (
        model_path.parent / "config.json"
    )

    if config_path.exists():

        with config_path.open() as file:

            config = json.load(file)

        trained_motor_hash = config.get(
            "motor_policy_sha256"
        )

        if (
            trained_motor_hash is not None

            and trained_motor_hash
            != sha256(motor_policy)
        ):

            raise ValueError(
                "The motor policy differs "
                "from the training configuration."
            )

        if kind == "skill":

            trained_horizon = config.get(
                "skill_horizon"
            )

            if (
                trained_horizon is not None

                and trained_horizon
                != entry["skill_horizon"]
            ):

                raise ValueError(
                    "Incorrect skill execution horizon."
                )

            trained_skills = config.get(
                "skills"
            )

            current_skills = {

                skill.name: skill.value

                for skill in NavigationSkill
            }

            if (
                trained_skills is not None

                and trained_skills != current_skills
            ):

                raise ValueError(
                    "Skill mapping has changed."
                )

    return model, model_path


def adapt_observation(
    observation,
    kind,
):

    if kind == "target":

        # Preserve the original observation
        # vector from Tutorial 04.

        return observation[:11]

    return observation
```
A policy trained with a particular observation normalization or skill mapping must be evaluated using that same interface.

Matching the observation dimensions alone is not sufficient if the meaning of the observations has changed.

### 5.3. Implement the Evaluation Script

Create:

```bash
touch "$RL_DIR/evaluate_all_policies.py"
```
Add:

```python
import argparse
import json
import platform
import time

from pathlib import Path

import gymnasium
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import stable_baselines3

from matplotlib.patches import Circle

from train_obstacle_avoidance import sha256

from evaluation.test_suite import (
    create_test_suite,
    load_test_suite,
)

from evaluation.policy_adapters import (
    create_policy_environment,
    load_controller,
    adapt_observation,
)

from evaluation.obstacle_avoidance import (
    save_csv,
)

from evaluate_reward_design import (
    aggregate_seeds,
)


def evaluate_episode(
    env,
    audit,
    controller,
    entry,
    scenario,
    render=False,
):

    observation, _ = env.reset(

        seed=scenario["reset_seed"],

        options={

            "target_xy": np.asarray(
                scenario["target_xy"]
            ),
        },
    )

    decisions = 0

    reference_return = 0.0

    kind = entry["kind"]

    while True:

        start_time = time.perf_counter()

        trace_start = len(
            audit.trace
        )

        model_observation = adapt_observation(

            observation,

            kind,
        )

        action, _ = controller.predict(

            model_observation,

            deterministic=True,
        )

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        decisions += 1

        reference_return += float(
            reward
        )

        # Label every underlying navigation
        # step with the selected skill.

        skill = info.get(
            "selected_skill",
            "",
        )

        for row in audit.trace[trace_start:]:

            row["skill"] = skill

        if (
            render

            and kind not in (
                "skill",
                "rule",
            )
        ):

            env.render()

            elapsed = (

                time.perf_counter()

                - start_time
            )

            time.sleep(
                max(0.0, 0.20 - elapsed)
            )

        if terminated or truncated:

            break

    collision = bool(
        info.get("collision", False)
    )

    fell_over = bool(
        info.get("fell_over", False)
    )

    out_of_bounds = bool(
        info.get("out_of_bounds", False)
    )

    success = bool(

        info.get("is_success", False)

        and not collision

        and not fell_over

        and not out_of_bounds
    )

    timeout = bool(

        truncated

        and not terminated
    )

    # Assign one primary outcome for
    # failure analysis.

    if collision:

        outcome = "collision"

    elif fell_over:

        outcome = "fall"

    elif out_of_bounds:

        outcome = "out_of_bounds"

    elif success:

        outcome = "success"

    elif timeout:

        outcome = "timeout"

    else:

        outcome = "other"

    result = {

        "controller": entry["name"],

        "training_seed": entry["seed"],

        "scenario_id": scenario["id"],

        "blocked_path": int(
            scenario["blocked"]
        ),

        "target_x": scenario["target_xy"][0],

        "target_y": scenario["target_xy"][1],

        "success": int(success),

        "collision": int(collision),

        "fell_over": int(fell_over),

        "out_of_bounds": int(out_of_bounds),

        "timeout": int(timeout),

        "outcome": outcome,

        "decision_steps": decisions,

        "final_distance_m": float(
            info["distance_to_target"]
        ),

        "reference_return": reference_return,

        **audit.episode_statistics(),
    }

    trajectory = []

    for row in audit.trace:

        trajectory.append({

            "controller": entry["name"],

            "training_seed": entry["seed"],

            "scenario_id": scenario["id"],

            **row,
        })

    return result, trajectory


def mean_metric(
    results,
    metric,
):

    if not results:

        return None

    return float(

        np.mean([

            row[metric]

            for row in results
        ])
    )


def summarize(results):

    direct = [

        row

        for row in results

        if not row["blocked_path"]
    ]

    blocked = [

        row

        for row in results

        if row["blocked_path"]
    ]

    successful = [

        row

        for row in results

        if row["success"]
    ]

    return {

        "success_rate": mean_metric(
            results, "success"
        ),

        "collision_rate": mean_metric(
            results, "collision"
        ),

        "fall_rate": mean_metric(
            results, "fell_over"
        ),

        "timeout_rate": mean_metric(
            results, "timeout"
        ),

        "direct_success_rate": mean_metric(
            direct, "success"
        ),

        "blocked_success_rate": mean_metric(
            blocked, "success"
        ),

        "mean_final_distance_m": mean_metric(
            results, "final_distance_m"
        ),

        "mean_success_duration_s": mean_metric(
            successful, "duration_s"
        ),

        "mean_success_path_length_m": mean_metric(
            successful, "path_length_m"
        ),

        "mean_minimum_clearance_m": mean_metric(
            results, "minimum_clearance_m"
        ),

        "mean_near_obstacle_fraction": mean_metric(
            results, "near_obstacle_fraction"
        ),

        "mean_command_change": mean_metric(
            results, "mean_command_change"
        ),

        "mean_stationary_fraction": mean_metric(
            results, "stationary_command_fraction"
        ),

        "mean_reference_return": mean_metric(
            results, "reference_return"
        ),
    }


def plot_comparison(
    summaries,
    output_dir,
):

    metrics = [

        (
            "success_rate",
            "Success Rate",
            100,
            "%",
        ),

        (
            "collision_rate",
            "Collision Rate",
            100,
            "%",
        ),

        (
            "fall_rate",
            "Fall Rate",
            100,
            "%",
        ),

        (
            "mean_final_distance_m",
            "Final Target Distance",
            1,
            "m",
        ),
    ]

    names = list(
        summaries.keys()
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9),
    )

    for ax, (
        metric,
        title,
        scale,
        unit,
    ) in zip(
        axes.flatten(),
        metrics,
    ):

        means = [

            summaries[name]["metrics"][metric]["mean"]
            * scale

            for name in names
        ]

        errors = [

            (
                summaries[name]["metrics"][metric]["std"]
                or 0.0
            ) * scale

            for name in names
        ]

        ax.bar(

            names,

            means,

            yerr=errors,

            capsize=4,
        )

        ax.set_title(title)

        ax.set_ylabel(unit)

        ax.tick_params(
            axis="x",
            labelrotation=25,
        )

        if unit == "%":

            ax.set_ylim(
                0,
                100,
            )

    fig.tight_layout()

    fig.savefig(

        output_dir / "policy_comparison.png",

        dpi=200,
    )

    plt.close(fig)


def plot_trajectories(
    trajectories,
    suite,
    scenario_id,
    output_dir,
):

    scenario = next(

        item

        for item in suite["scenarios"]

        if item["id"] == scenario_id
    )

    matching = [

        row

        for row in trajectories

        if row["scenario_id"] == scenario_id
    ]

    groups = {}

    for row in matching:

        key = (

            row["controller"],

            row["training_seed"],
        )

        groups.setdefault(
            key,
            [],
        ).append(row)

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    for centre, radius in zip(

        suite["obstacle_centres"],

        suite["obstacle_radii"],
    ):

        ax.add_patch(

            Circle(

                centre,

                radius,

                color="gray",

                alpha=0.4,
            )
        )

    target = scenario["target_xy"]

    ax.scatter(

        target[0],

        target[1],

        color="green",

        marker="*",

        s=200,

        label="Target",
    )

    # Plot one trained instance per controller.

    plotted = set()

    for (name, seed), rows in groups.items():

        if name in plotted:
            continue

        plotted.add(name)

        x = [
            row["robot_x"]
            for row in rows
        ]

        y = [
            row["robot_y"]
            for row in rows
        ]

        line, = ax.plot(

            x,

            y,

            label=f"{name} (seed {seed})",
        )

        ax.scatter(

            x[-1],

            y[-1],

            color=line.get_color(),

            marker="x",
        )

    ax.set_xlim(
        -2.0,
        2.0,
    )

    ax.set_ylim(
        -2.0,
        2.0,
    )

    ax.set_aspect("equal")

    ax.set_xlabel("X (m)")

    ax.set_ylabel("Y (m)")

    ax.set_title(
        f"Navigation trajectories: {scenario_id}"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        output_dir
        / f"trajectory_{scenario_id}.png",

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
        "--suite",
        required=True,
    )

    parser.add_argument(
        "--manifest",
    )

    parser.add_argument(
        "--output-dir",
        default="results/policy_evaluation",
    )

    parser.add_argument(
        "--generate-suite",
        action="store_true",
    )

    parser.add_argument(
        "--suite-seed",
        type=int,
        default=9001,
    )

    parser.add_argument(
        "--n-targets",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--scenario-id",
    )

    parser.add_argument(
        "--render",
        action="store_true",
    )

    args = parser.parse_args()

    if args.generate_suite:

        create_test_suite(

            scene=args.scene,

            motor_policy=args.motor_policy,

            filename=args.suite,

            seed=args.suite_seed,

            n_targets=args.n_targets,
        )

        return

    if not args.manifest:

        parser.error(
            "--manifest is required for evaluation."
        )

    if args.render and not args.scenario_id:

        parser.error(
            "Select one scenario when rendering."
        )

    suite = load_test_suite(

        args.suite,

        args.scene,

        args.motor_policy,
    )

    scenarios = suite["scenarios"]

    if args.scenario_id:

        scenarios = [

            scenario

            for scenario in scenarios

            if scenario["id"] == args.scenario_id
        ]

        if not scenarios:

            raise ValueError(
                "Unknown scenario ID."
            )

    manifest_path = Path(
        args.manifest
    ).resolve()

    with manifest_path.open() as file:

        entries = json.load(file)

    if not entries:

        raise ValueError(
            "The policy manifest is empty."
        )

    identifiers = [

        (
            entry["name"],

            entry["seed"],
        )

        for entry in entries
    ]

    if len(set(identifiers)) != len(identifiers):

        raise ValueError(
            "Duplicate controller and seed entries."
        )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=False,
    )

    all_results = []

    all_trajectories = []

    per_seed_results = []

    grouped_summaries = {}

    model_metadata = []

    for entry in entries:

        print(
            "\nEvaluating:",
            entry["name"],
            "| Seed:",
            entry["seed"],
        )

        env, audit = create_policy_environment(

            kind=entry["kind"],

            scene=args.scene,

            motor_policy=args.motor_policy,

            skill_horizon=entry.get(
                "skill_horizon",
                1,
            ),

            render_mode=(
                "human"
                if args.render
                else None
            ),
        )

        results = []

        try:

            controller, model_path = load_controller(

                entry,

                manifest_path.parent,

                env,

                args.motor_policy,
            )

            model_metadata.append({

                **entry,

                "checkpoint_sha256": (

                    sha256(model_path)

                    if model_path is not None

                    else None
                ),
            })

            for scenario in scenarios:

                result, trajectory = evaluate_episode(

                    env,

                    audit,

                    controller,

                    entry,

                    scenario,

                    render=args.render,
                )

                results.append(result)

                all_results.append(result)

                all_trajectories.extend(
                    trajectory
                )

                print(

                    scenario["id"],

                    result["outcome"],
                )

        finally:

            env.close()

        summary = summarize(
            results
        )

        per_seed_results.append({

            "controller": entry["name"],

            "training_seed": entry["seed"],

            **summary,
        })

        grouped_summaries.setdefault(

            entry["name"],

            [],
        ).append(summary)

    summaries = {}

    for name, seed_results in grouped_summaries.items():

        summaries[name] = {

            "number_of_runs": len(
                seed_results
            ),

            "metrics": aggregate_seeds(
                seed_results
            ),
        }

    save_csv(

        all_results,

        output_dir / "episodes.csv",
    )

    save_csv(

        all_trajectories,

        output_dir / "trajectories.csv",
    )

    save_csv(

        per_seed_results,

        output_dir / "per_seed_summary.csv",
    )

    with (
        output_dir / "summary.json"
    ).open("w") as file:

        json.dump(

            summaries,

            file,

            indent=4,
        )

    metadata = {

        "python_version": platform.python_version(),

        "mujoco_version": mujoco.__version__,

        "gymnasium_version": gymnasium.__version__,

        "sb3_version": stable_baselines3.__version__,

        "numpy_version": np.__version__,

        "scene_sha256": sha256(args.scene),

        "motor_policy_sha256": sha256(
            args.motor_policy
        ),

        "test_suite_sha256": sha256(
            args.suite
        ),

        "deterministic_inference": True,

        "evaluated_scenarios": [

            scenario["id"]

            for scenario in scenarios
        ],

        "policies": model_metadata,
    }

    with (
        output_dir / "metadata.json"
    ).open("w") as file:

        json.dump(

            metadata,

            file,

            indent=4,
        )

    plot_comparison(

        summaries,

        output_dir,
    )

    trajectory_scenario = next(

        (
            scenario["id"]

            for scenario in scenarios

            if scenario["blocked"]
        ),

        scenarios[0]["id"],
    )

    plot_trajectories(

        all_trajectories,

        suite,

        trajectory_scenario,

        output_dir,
    )

    print(
        "\nEvaluation completed."
    )

    print(
        json.dumps(
            summaries,
            indent=4,
        )
    )


if __name__ == "__main__":

    main()
```
The evaluator records continuous commands even when a policy uses discrete multi-step skills.

For skill policies, the audit wrapper is placed between the visual navigation environment and the skill execution wrapper. Therefore, a single skill selection can produce several trajectory measurements.

---

## 6. Run and Visualize the Evaluation

### 6.1. Generate the Independent Test Suite

```bash
export TEST_SUITE="$RL_DIR/evaluation/test_suites/final_navigation_test.json"
```
Generate the test scenarios:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_all_policies.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --suite "$TEST_SUITE" \
    --generate-suite \
    --suite-seed 9001 \
    --n-targets 64
```
Expected output:

```text
Test suite saved:
reinforcement_learning/python_rl/evaluation/test_suites/final_navigation_test.json
```
Do not regenerate the test suite between policy evaluations.

### 6.2. Run the Complete Policy Evaluation

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_all_policies.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --suite "$TEST_SUITE" \
    --manifest "$RL_DIR/policy_manifest.json" \
    --output-dir "$RL_DIR/results/policy_evaluation/final_test"
```
The evaluator will execute every policy listed in the manifest on every test scenario. For seven controllers and 64 scenarios the experiment contains:

```text
7 × 64 = 448 evaluation episodes
```

### 6.3. Generated Results

```text
results/
└── policy_evaluation/
    └── final_test/
        ├── episodes.csv
        ├── trajectories.csv
        ├── per_seed_summary.csv
        ├── summary.json
        ├── metadata.json
        ├── policy_comparison.png
        └── trajectory_sXXX.png
```

| File | Description |
| --- | --- |
| episodes.csv | Individual episode results |
| trajectories.csv | Robot positions and commands at every navigation step |
| per_seed_summary.csv | Performance of individual trained policies |
| summary.json | Aggregated performance metrics |
| metadata.json | Experimental configuration and software versions |
| policy_comparison.png | Comparative performance figure |
| trajectory_sXXX.png | Trajectories for a selected scenario |

### 6.4. Visualize an Individual Scenario

To execute all selected controllers on one particular scenario, enable rendering.

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_all_policies.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --suite "$TEST_SUITE" \
    --manifest "$RL_DIR/policy_manifest.json" \
    --scenario-id s000 \
    --render \
    --output-dir "$RL_DIR/results/policy_evaluation/replay_s000"
```
Each controller will execute the same scenario in MuJoCo.

The results from this single-scenario replay should not replace the complete test evaluation.

### 6.5. Analyze Robot Trajectories

Inspect the generated trajectory figure. Trajectory analysis can reveal behaviours that are not visible in aggregate reward values.

For example:

- Direct collisions with obstacles.
- Unnecessary detours.
- Repeated scanning.
- Oscillatory movement.
- Early stopping.
- Successful obstacle avoidance.

### 6.6. Inspect Individual Failures

Open:

```text
episodes.csv
```
Each episode contains a primary outcome:

| Outcome | Meaning |
| --- | --- |
| success | Target reached without a recorded failure |
| collision | Contact with an obstacle |
| fall | Robot loses balance |
| out_of_bounds | Robot leaves the permitted arena |
| timeout | Episode reaches its maximum duration |
| other | Another unsuccessful termination |

The primary outcome uses a fixed priority to avoid counting the same episode more than once in a failure distribution.

The independent collision and fall columns remain available for analyzing simultaneous failure events.

---

## 7. Analyze and Report the Results

### 7.1. Navigation Performance

Complete the following table using the experimental results.

| Policy | Success (%) | Collision (%) | Blocked-path Success (%) | Fall (%) |
| --- | --- | --- | --- | --- |
| Target Reaching | TBD | TBD | TBD | TBD |
| Obstacle Avoidance | TBD | TBD | TBD | TBD |
| Visual Navigation | TBD | TBD | TBD | TBD |
| Rule-Based Skills | TBD | TBD | TBD | TBD |
| PPO Skill Selection | TBD | TBD | TBD | TBD |
| Safety Reward | TBD | TBD | TBD | TBD |
| Adaptive Curriculum | TBD | TBD | TBD | TBD |

The objective is to understand how each architectural improvement affects navigation performance. 

A policy with privileged observations may outperform a visual policy because it receives more information. This does not necessarily mean that it is more suitable for deployment on a physical robot.

### 7.2. Navigation Efficiency

Complete a second table:

| Policy | Final Distance (m) | Successful Path Length (m) | Successful Duration (s) | Minimum Clearance (m) |
| --- | --- | --- | --- | --- |
| Target Reaching | TBD | TBD | TBD | TBD |
| Obstacle Avoidance | TBD | TBD | TBD | TBD |
| Visual Navigation | TBD | TBD | TBD | TBD |
| PPO Skill Selection | TBD | TBD | TBD | TBD |
| Adaptive Curriculum | TBD | TBD | TBD | TBD |

> Path length and duration are reported for successful episodes only. If a policy never reaches the target, these metrics should be reported as unavailable.

### 7.3. Compare Independent Training Seeds

Evaluating one trained checkpoint on many targets measures its performance across those scenarios. It does not measure variability across independent training runs. 

> For a more reliable experiment, train each method with multiple seeds.

For example, extend the policy manifest with:

```json
[
    {
        "name": "Adaptive Curriculum",
        "seed": 0,
        "kind": "skill",
        "skill_horizon": 1,
        "model": "runs/curriculum/ppo/adaptive/seed_0/best_model.zip"
    },
    {
        "name": "Adaptive Curriculum",
        "seed": 1,
        "kind": "skill",
        "skill_horizon": 1,
        "model": "runs/curriculum/ppo/adaptive/seed_1/best_model.zip"
    },
    {
        "name": "Adaptive Curriculum",
        "seed": 2,
        "kind": "skill",
        "skill_horizon": 1,
        "model": "runs/curriculum/ppo/adaptive/seed_2/best_model.zip"
    }
]
```
Use the same controller name for all independent training runs of the same method. The evaluator automatically groups these runs and calculates:

- Mean performance.
- Sample standard deviation.

When only one traine dpolicy is evaluated, no between-seed standard deviation is available.

Three seeds provide a useful starting point for an exploratory student experiment, but uncertainty can remain substantial.

### 7.4. Interpret the Metrics Correctly

| Observation | Interpretation |
| --- | --- |
| High reward but low success | The reward may not represent the desired behaviour |
| Low collision rate and low success | The policy may avoid movement rather than navigate safely |
| High direct-path success but low blocked-path success | Obstacle avoidance remains a limitation |
| High success but long trajectories | The policy may generate inefficient navigation strategies |
| Low command change but high timeout rate | Smoothness may have been over-prioritized |
| Large variation across seeds | The training procedure may be unstable |

Metrics should always be interpreted together. No single metric provides a complete description of navigation performance. 

The reference return recorded by this evaluator uses the common original obstacle avoidance reward. It should not be confused with the different training rewards introduced in Tutorial 08.

### 7.5. Evaluate Generalization

The current test suite evaluates new target positions within a fixed obstacle layout. Possible additional experiments include:

| Experiment | Modified Condition |
| --- | --- |
| Target generalization | Previously unseen target positions |
| Spatial generalization | Different obstacle positions |
| Geometric generalization | Different obstacle shapes and dimensions |
| Visual robustness | Different colours or lighting |
| Sensor robustness | Camera noise or missing detections |
| Motor robustness | Changes in friction or physical parameters |

Each modified environment should have its own saved test suite. 

Do not mix results from different evaluation conditions without identifying the corresponding experiment.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.
