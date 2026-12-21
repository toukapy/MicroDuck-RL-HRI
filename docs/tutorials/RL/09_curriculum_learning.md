# Tutorial 09 - Curriculum Learning with MicroDuck

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Curriculum Learning Design](#2-curriculum-learning-design)
- [3. Generate Progressive Training Scenarios](#3-generate-progressive-training-scenarios)
- [4. Implement the Curriculum Scheduler](#4-implement-the-curriculum-scheduler)
- [5. Train MicroDuck with Curriculum Learning](#5-train-microduck-with-curriculum-learning)
- [6. Evaluation and Experimental Comparison](#6-evaluation-and-experimental-comparison)
- [7. Further Experiments](#7-further-experiments)

## 1. Overview

In previous tutorials, MicroDuck learned to navigate towards targets, avoid obstacles, interpret visual observations and select approrpiate navigation skills.

However, training a reinforcement learning agent directly on complex tasks can make learning difficult, particularly when successful episodes are infrequent during the initial training stages.

Curriculum learning addresses this problem by organizing training experiences according to their difficulty.

The agent initially learns simpler tasks and progressively encounters more challenging scenarios.

```mermaid
flowchart TD

    A["Initialize PPO Policy"]

    A --> B["Stage 1: Basic Visual Navigation"]

    B --> C["Stage 2: Target Search and Reorientation"]

    C --> D["Stage 3: Obstacle Avoidance"]

    D --> E["Final Navigation Policy"]

    E --> F["Independent Evaluation"]
```
Importantly, MicroDuck will continue training the same policy throughout the curriculum.

The neural network is not reinitialized when the dificulty increases.

### Learning Objectives

- Understand curriculum learning in reinforcement learning.
- Define progressive task difficulty.
- Implement automatic curriculum scheduling.
- Compare fixed and adaptive curricula.
- Evaluate learning efficiency and final navigation performance.
- Investigate whether simpler experiences improve learning on more complex tasks.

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

## 2. Curriculum Learning Design

### 2.1. Define Task Difficulty

The curriculum will modify the distribution of target positions while maintaining the same simulation environment.

The obstacle, camera configuration, navigation skills and reward function remain unchanged.

#### Stage 1 - Basic Visual Navigation

MicroDuck must reach targets that are directly visible from its initial position.

Characteristics:

- Targets located approximately 0.60-1.00 m away.
- Targets located within the frontal region.
- Targets visible in the initial camera observation.
- No obstacle blocking the approximate direct path.

#### Stage 2 - Target Search and Reorientation

MicroDuck must navigate towards more distant targets or targets located at wider angles.

Characteristics:

- Targets located up to 1.30 m away.
- Targets may be outside the initial camera field of view.
- MicroDuck may need to execute scanning and turning skills.
- Direct paths remain approximately unobstructed.

Previously introduced easy targets remain available.

#### Stage 3 - Navigation with Obstacles

MicroDuck must reach targets in more challenging scenarios.

Characteristics:

- Targets at different distances and orientations.
- Approximately obstructed direct paths.
- Potential target occlusions.
- Different combination of approaching, scanning and bypassing skills.

Previously introduced targets remain available to reduce the risk of forgetting simpler behaviours.

### 2.2. Curriculum Progression

| Stage | Available Training Targets |
| --- | ---: |
| 1 — Easy | 24 |
| 2 — Intermediate | 48 |
| 3 — Advanced | 96 |

The target sets are cumulative.

```mermaid
flowchart LR

    A["24 Easy Targets"]

    A --> B["24 Easy + 24 Intermediate"]

    B --> C["24 Easy + 24 Intermediate + 48 Blocked-path Targets"]
```

### 2.3. Compare Training Strategies

We will compare three approaches:

| Strategy | Description |
| --- | --- |
| Full | All 96 training targets are available from the beginning. |
| Fixed | New targets are introduced according to a predefined schedule. |
| Adaptive | New targets are introduced according to validation performance, subject to training deadlines. |

#### Fixed Curriculum

| Training Progress | Stage |
| --- | --- |
| 0–25% | Stage 1 |
| 25–55% | Stage 2 |
| 55–100% | Stage 3 |

#### Adaptive Curriculum

The agent advances when it achieves sufficient performance during validation.

| Condition | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| Minimum success rate | 70% | 60% |
| Maximum collision rate | 15% | 15% |
| Consecutive successful evaluations | 2 | 2 |

If the agent does not satisfy the conditions before the corresponding training deadline, it will advance automatically.

This guarantees that the final training stage receives part of the training budget.

Forced transitions must be distinguished from performance-based transitions when analyzing the results.

```mermaid
flowchart TD

    A["Train at Current Stage"]

    A --> B["Validation Evaluation"]

    B --> C{"Performance threshold reached twice?"}

    C -->|Yes| D["Advance to Next Stage"]

    C -->|No| E{"Training deadline reached?"}

    E -->|Yes| D

    E -->|No| A

    D --> F{"Final stage?"}

    F -->|No| A

    F -->|Yes| G["Continue Training on Full Task"]
```

---

## 3. Generate Progressive Training Scenarios

### 3.1. Create the Scenario Generator

We will reuse the target generation functionality implemented in Tutorial 05.

Create:

```bash
touch "$RL_DIR/evaluation/curriculum_scenarios.py"
```
Add:

```python
import numpy as np

from evaluation.obstacle_avoidance import (
    make_targets,
)


def wrap_angle(angle):

    return (
        angle + np.pi
    ) % (2 * np.pi) - np.pi


def make_curriculum(
    env,
    seed,
    n_easy=24,
    n_intermediate=24,
    n_blocked=48,
):

    # Generate candidate targets using the
    # obstacle avoidance scenario generator.

    candidates = make_targets(
        env.scenario_env,
        seed=seed,
        n_targets=1024,
    )

    start = env.scenario_env.robot_position()

    heading = env.scenario_env.robot_heading()

    easy = []

    intermediate = []

    blocked_targets = []

    for target, blocked in candidates:

        relative = target - start

        distance = np.linalg.norm(
            relative
        )

        angle = np.arctan2(
            relative[1],
            relative[0],
        )

        heading_error = abs(
            wrap_angle(angle - heading)
        )

        if blocked:

            if len(blocked_targets) < n_blocked:

                blocked_targets.append(
                    (target.copy(), True)
                )

            continue

        # Stage 1:
        # nearby frontal targets.

        is_easy_candidate = (
            distance <= 1.0
            and heading_error <= np.deg2rad(40)
        )

        if is_easy_candidate:

            if len(easy) >= n_easy:
                continue

            # Confirm that the target is actually
            # detected by the visual perception system.

            observation, _ = env.reset(
                seed=seed,

                options={
                    "target_xy": target.copy(),
                },
            )

            target_visible = (
                observation[0] > 0.5
            )

            if target_visible:

                easy.append(
                    (target.copy(), False)
                )

        # Stage 2:
        # more distant or wider-angle targets.

        else:

            if (
                len(intermediate)
                < n_intermediate
            ):

                intermediate.append(
                    (target.copy(), False)
                )

    if len(easy) != n_easy:

        raise RuntimeError(
            f"Only {len(easy)} easy targets were found. "
            "Check camera visibility and target detection."
        )

    if len(intermediate) != n_intermediate:

        raise RuntimeError(
            "Not enough intermediate targets."
        )

    if len(blocked_targets) != n_blocked:

        raise RuntimeError(
            "Not enough blocked-path targets."
        )

    return [

        easy,

        easy + intermediate,

        easy + intermediate + blocked_targets,
    ]
```
The easy targets are selected using both geometric conditions and actual target visibility.

This prevents the first curriculum stage from containing targets that MicroDuck cannot detect from its initial position.

The more difficult stages retain access to previous targets.

### 3.2. Visualize the Curriculum Scenarios

Add the following function to `curriculum_scenarios.py`:

```python
def plot_curriculum(
    env,
    curriculum,
    filename,
):

    import matplotlib.pyplot as plt

    from matplotlib.patches import Circle

    from pathlib import Path

    filename = Path(filename)

    filename.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = env.scenario_env.robot_position()

    centres, radii = (
        env.scenario_env.obstacle_geometry()
    )

    titles = [
        "Stage 1",
        "Stage 2",
        "Stage 3",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 5),
    )

    for ax, title, scenarios in zip(
        axes,
        titles,
        curriculum,
    ):

        for centre, radius in zip(
            centres,
            radii,
        ):

            obstacle = Circle(
                centre,
                radius,
                color="gray",
                alpha=0.5,
            )

            ax.add_patch(obstacle)

        direct = np.asarray([
            target
            for target, blocked in scenarios
            if not blocked
        ]).reshape(-1, 2)

        blocked = np.asarray([
            target
            for target, blocked_path in scenarios
            if blocked_path
        ]).reshape(-1, 2)

        if len(direct):

            ax.scatter(
                direct[:, 0],
                direct[:, 1],
                color="green",
                label="Direct target",
            )

        if len(blocked):

            ax.scatter(
                blocked[:, 0],
                blocked[:, 1],
                color="orange",
                label="Blocked-path target",
            )

        ax.scatter(
            start[0],
            start[1],
            marker="*",
            color="blue",
            s=150,
            label="Robot start",
        )

        ax.set_title(
            f"{title}: {len(scenarios)} targets"
        )

        ax.set_xlim(-2.0, 2.0)

        ax.set_ylim(-2.0, 2.0)

        ax.set_aspect("equal")

        ax.set_xlabel("X (m)")

        ax.set_ylabel("Y (m)")

        ax.legend()

    fig.tight_layout()

    fig.savefig(
        filename,
        dpi=200,
    )

    plt.close(fig)
```
The generated figure provides a top-down representation of each curriculum stage.

The obstacle circles represent approximate bounding circles, not the exact collision geometries.

---

## 4. Implement the Curriculum Scheduler

### 4.1. Scheduler Functionality

The curriculum scheduler will:

- Select the initial difficulty stage.
- Update the available training targets.
- Evaluate the current policy periodically.
- Advance the curriculum when the corresponding conditions are satisfied.
- Record stage transitions.
- Save the best model according to common validation metrics.

The curriculum modifies the target sampling distribution only.

It does not modify the policy's network architecture, motor controller or observation space.

### 4.2. Create the Curriculum Callback

Create:

```bash
mkdir -p "$RL_DIR/callbacks"

touch "$RL_DIR/callbacks/__init__.py"

touch "$RL_DIR/callbacks/curriculum_callback.py"
```
Add:

```python
from pathlib import Path

from stable_baselines3.common.callbacks import (
    BaseCallback,
)

from evaluation.obstacle_avoidance import (
    evaluate_controller,
    summarize_results,
    save_csv,
)


class CurriculumCallback(BaseCallback):

    def __init__(
        self,
        train_env,
        eval_env,
        train_curriculum,
        eval_curriculum,
        run_dir,
        total_timesteps,
        strategy="adaptive",
        eval_freq=5120,
    ):

        super().__init__()

        self.train_env = train_env

        self.eval_env = eval_env

        self.train_curriculum = train_curriculum

        self.eval_curriculum = eval_curriculum

        self.run_dir = Path(run_dir)

        self.total_timesteps = total_timesteps

        self.strategy = strategy

        self.eval_freq = eval_freq

        self.deadlines = [
            int(0.25 * total_timesteps),
            int(0.55 * total_timesteps),
        ]

        self.success_thresholds = [
            0.70,
            0.60,
        ]

        self.collision_threshold = 0.15

        self.consecutive_required = 2

        self.minimum_stage_steps = eval_freq

        self.consecutive_successes = 0

        self.stage_start = 0

        self.best_score = None

        self.history = []

        self.events = []

        if strategy == "full":

            self.stage = 2

        else:

            self.stage = 0

        self._apply_stage(
            reason="initial"
        )

    def _apply_stage(self, reason):

        self.train_env.scenario_env.targets = (
            self.train_curriculum[self.stage]
        )

        event = {

            "step": int(
                self.num_timesteps
            ),

            "stage": self.stage + 1,

            "available_targets": len(
                self.train_curriculum[self.stage]
            ),

            "reason": reason,
        }

        self.events.append(event)

        save_csv(
            self.events,
            self.run_dir / "stage_events.csv",
        )

        print(
            "\nCurriculum stage:",
            self.stage + 1,

            "| Targets:",
            event["available_targets"],

            "| Reason:",
            reason,
        )

    def _advance_stage(self, reason):

        if self.stage >= 2:
            return

        self.stage += 1

        self.stage_start = (
            self.num_timesteps
        )

        self.consecutive_successes = 0

        self._apply_stage(reason)

    def validate(self):

        # All policies are evaluated on the
        # complete validation distribution.

        full_targets = (
            self.eval_curriculum[2]
        )

        results = evaluate_controller(

            self.eval_env,

            self.model,

            full_targets,

            "PPO",
        )

        full_metrics = summarize_results(
            results
        )

        # Scenario groups are cumulative and
        # maintain the same ordering.

        stage_size = len(
            self.eval_curriculum[self.stage]
        )

        stage_results = results[
            :stage_size
        ]

        stage_metrics = summarize_results(
            stage_results
        )

        print(
            f"\nValidation at {self.num_timesteps}"
        )

        print(
            "Full validation:",
            full_metrics,
        )

        print(
            "Current stage:",
            stage_metrics,
        )

        for name, value in full_metrics.items():

            if value is not None:

                self.logger.record(
                    f"validation/{name}",
                    value,
                )

        for name, value in stage_metrics.items():

            if value is not None:

                self.logger.record(
                    f"curriculum_validation/{name}",
                    value,
                )

        self.logger.record(
            "curriculum/stage",
            self.stage + 1,
        )

        # Checkpoint selection uses the same
        # complete validation task for every strategy.

        score = (

            full_metrics["success_rate"],

            -full_metrics["collision_rate"],

            -full_metrics["mean_final_distance"],
        )

        if (
            self.best_score is None
            or score > self.best_score
        ):

            self.best_score = score

            self.model.save(
                self.run_dir / "best_model"
            )

            save_csv(
                results,

                self.run_dir
                / "best_validation_results.csv",
            )

        row = {

            "step": int(
                self.num_timesteps
            ),

            "stage": self.stage + 1,

            "full_success_rate": (
                full_metrics["success_rate"]
            ),

            "full_collision_rate": (
                full_metrics["collision_rate"]
            ),

            "full_blocked_success_rate": (
                full_metrics["blocked_success_rate"]
            ),

            "stage_success_rate": (
                stage_metrics["success_rate"]
            ),

            "stage_collision_rate": (
                stage_metrics["collision_rate"]
            ),
        }

        # Avoid duplicate entries if the final
        # validation occurs at the same timestep.

        if (
            self.history
            and self.history[-1]["step"] == row["step"]
        ):

            self.history[-1] = row

        else:

            self.history.append(row)

        save_csv(
            self.history,

            self.run_dir
            / "validation_history.csv",
        )

        return stage_metrics

    def _on_step(self):

        if self.n_calls % self.eval_freq == 0:

            metrics = self.validate()

            if (
                self.strategy == "adaptive"
                and self.stage < 2
            ):

                stage_age = (
                    self.num_timesteps
                    - self.stage_start
                )

                success_condition = (

                    metrics["success_rate"]

                    >= self.success_thresholds[
                        self.stage
                    ]
                )

                collision_condition = (

                    metrics["collision_rate"]

                    <= self.collision_threshold
                )

                if (

                    stage_age
                    >= self.minimum_stage_steps

                    and success_condition

                    and collision_condition
                ):

                    self.consecutive_successes += 1

                else:

                    self.consecutive_successes = 0

                if (
                    self.consecutive_successes
                    >= self.consecutive_required
                ):

                    self._advance_stage(
                        reason="performance"
                    )

        # Apply scheduled transitions for the
        # fixed curriculum and deadline-based
        # transitions for the adaptive curriculum.

        if (
            self.strategy in (
                "fixed",
                "adaptive",
            )

            and self.stage < 2

            and self.num_timesteps
            >= self.deadlines[self.stage]
        ):

            reason = (

                "schedule"

                if self.strategy == "fixed"

                else "deadline"
            )

            self._advance_stage(reason)

        self.logger.record(
            "curriculum/stage",
            self.stage + 1,
        )

        self.logger.record(
            "curriculum/available_targets",

            len(
                self.train_curriculum[self.stage]
            ),
        )

        return True

    def _on_training_end(self):

        self.validate()

        self.logger.dump(
            self.num_timesteps
        )
```

### 4.3. Stage Transitions

When a stage transition occurs, the available target set is updated.

The current episode is allowed to finish normally.

The new target distribution is used during subsequent environment resets.

This avoids interrupting an ongoing episode when the difficulty changes.

The policy continues learning from its existing parameters.

---

## 5. Train MicroDuck with Curriculum Learning

### 5.1. Create the Training Script

Create:

```bash
touch "$RL_DIR/train_curriculum.py"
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

from train_reward_design import (
    create_env,
)

from train_obstacle_avoidance import (
    sha256,
)

from rewards.navigation_rewards import (
    REWARD_CONFIGS,
)

from evaluation.curriculum_scenarios import (
    make_curriculum,
    plot_curriculum,
)

from callbacks.curriculum_callback import (
    CurriculumCallback,
)


ROOT = Path(__file__).resolve().parent


def serialize_curriculum(curriculum):

    return [

        [
            {
                "target": target.tolist(),

                "blocked": bool(blocked),
            }

            for target, blocked in stage
        ]

        for stage in curriculum
    ]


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
        "--strategy",

        choices=[
            "full",
            "fixed",
            "adaptive",
        ],

        default="adaptive",
    )

    parser.add_argument(
        "--profile",

        choices=list(
            REWARD_CONFIGS.keys()
        ),

        default="dense",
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

    if (
        args.timesteps <= 0

        or args.timesteps % 512 != 0
    ):

        parser.error(
            "--timesteps must be a positive "
            "multiple of 512."
        )

    train_env = create_env(

        args.scene,

        args.motor_policy,

        reward_profile=args.profile,

        skill_horizon=1,
    )

    eval_env = None

    try:

        train_curriculum = make_curriculum(

            train_env,

            seed=100,

            n_easy=24,

            n_intermediate=24,

            n_blocked=48,
        )

        train_env.scenario_env.targets = (
            train_curriculum[0]
        )

        if args.check_only:

            check_env(
                train_env,
                warn=True,
            )

            print(
                "Observation space:",
                train_env.observation_space,
            )

            print(
                "Action space:",
                train_env.action_space,
            )

            for i, stage in enumerate(
                train_curriculum
            ):

                print(
                    f"Stage {i + 1}:",
                    len(stage),
                    "targets",
                )

            plot_curriculum(

                train_env,

                train_curriculum,

                ROOT / "results"
                / "curriculum"
                / "training_targets.png",
            )

            return

        eval_env = create_env(

            args.scene,

            args.motor_policy,

            reward_profile=args.profile,

            skill_horizon=1,
        )

        eval_curriculum = make_curriculum(

            eval_env,

            seed=200,

            n_easy=8,

            n_intermediate=8,

            n_blocked=16,
        )

        run_dir = (

            ROOT

            / "runs"

            / "curriculum"

            / args.run_name

            / args.strategy

            / f"seed_{args.seed}"
        )

        run_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        config = vars(args).copy()

        config["skill_horizon"] = 1

        config["train_target_seed"] = 100

        config["validation_target_seed"] = 200

        config["test_target_seed"] = 300

        config["scene_sha256"] = sha256(
            args.scene
        )

        config["motor_policy_sha256"] = sha256(
            args.motor_policy
        )

        config["train_curriculum"] = (
            serialize_curriculum(
                train_curriculum
            )
        )

        config["validation_curriculum"] = (
            serialize_curriculum(
                eval_curriculum
            )
        )

        with (run_dir / "config.json").open("w") as file:

            json.dump(
                config,
                file,
                indent=4,
            )

        plot_curriculum(

            train_env,

            train_curriculum,

            run_dir / "training_targets.png",
        )

        callback = CurriculumCallback(

            train_env=train_env,

            eval_env=eval_env,

            train_curriculum=train_curriculum,

            eval_curriculum=eval_curriculum,

            run_dir=run_dir,

            total_timesteps=args.timesteps,

            strategy=args.strategy,
        )

        model = PPO(

            policy="MlpPolicy",

            env=Monitor(
                train_env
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

        model.learn(

            total_timesteps=args.timesteps,

            callback=callback,
        )

        model.save(
            run_dir / "final_model"
        )

        config["actual_timesteps"] = (
            model.num_timesteps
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

### 5.2. Validate the Curriculum

Before training:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --check-only
```
Expected output:

```text
Action space: Discrete(7)

Stage 1: 24 targets

Stage 2: 48 targets

Stage 3: 96 targets
```
The following figure will also be generated:

```text
reinforcement_learning/python_rl/results/
└── curriculum/
    └── training_targets.png
```
Inspect the target distributions before starting training.

If the generator cannot find enough easy targets, verify:

- Camera orientation.
- Target segmentation.
- Obstacle positions.
- Initial robot orientation.
- Target visiblity conditions.

Do not simply remove the visibility requirement without checking why detection fails.

### 5.3. Run a Short Training Experiment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --strategy adaptive \
    --timesteps 1024 \
    --run-name smoke_test
```
This verifies:

- Curriculum generation.
- PPO training.
- Stage transitions.
- Validation.
- Checkpoint saving.

Because the smoke test is shorter than the regular validation interval, stage transitions will occur according to the training deadlines.

### 5.4. Train Without Curriculum Learning

This experiment will serve as the baseline:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --strategy full \
    --profile dense \
    --timesteps 102400 \
    --seed 0 \
    --run-name ppo
```
MicroDuck receives all 96 training targets from the beginning.

### 5.5. Train with a Fixed Curriculum

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --strategy fixed \
    --profile dense \
    --timesteps 102400 \
    --seed 0 \
    --run-name ppo
```
Expected transition scheduler:

| Training Steps | Stage |
| --- | --- |
| 0–25,600 | Stage 1 |
| 25,600–56,320 | Stage 2 |
| 56,320–102,400 | Stage 3 |

The target distribution changes at subsequent episode resets.

### 5.6. Train with an Adaptive Curriculum

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --strategy adaptive \
    --profile dense \
    --timesteps 102400 \
    --seed 0 \
    --run-name ppo
```
Stage transitions may occurs earlier than the fixed schedule if the validation conditions are satisfied. Otherwise, the training deadlines ensure progression.

## 5.7. Training Configuration

| Parameter | Value |
| --- | --- |
| Algorithm | PPO |
| Policy | MlpPolicy |
| Observation dimensions | 12 |
| Number of actions | 7 |
| Skill horizon | 1 |
| Learning rate | 0.0003 |
| Rollout length | 512 |
| Batch size | 64 |
| Network architecture | [64, 64] |
| Training timesteps | 102,400 |
| Validation frequency | 5,120 steps |
| Final training target set | 96 |
| Validation target set | 32 |
| Independent test targets | 32 |

The reward configuration is selected from Tutorial 08.

You may also use the `safety` or `smooth` reward profiles, but the selected profile must remain identical across all curriculum strategies.

### 5.8. Monitor Training

Launch TensorBoard:

```bash
uv run --with tensorboard tensorboard \
    --logdir "$RL_DIR/runs/curriculum" \
    --host 127.0.0.1 \
    --port 6006
```
Open:

```text
http://localhost:6006
```
Monitor:

| Metric | Description |
| --- | --- |
| curriculum/stage | Current difficulty stage |
| curriculum/available_targets | Number of available training scenarios |
| curriculum_validation/success_rate | Success rate on the current stage |
| curriculum_validation/collision_rate | Collision rate on the current stage |
| validation/success_rate | Success rate on the complete validation task |
| validation/blocked_success_rate | Success rate on obstructed scenarios |
| validation/collision_rate | Collision rate on the complete validation task |

The current-stage success rate may decrease when the curriculum advances.

This does not necessarily mean that the policy has become worse, because the task distribution has become more challenging.

---

## 6. Evaluation and Experimental Comparison

### 6.1. Experimental Protocol

All curriculum strategies must be evaluated using:

- Identical test targets.
- Identical initial conditions.
- The same pretrained motor policy.
- The same navigation skills.
- The same observation space.
- The same reward configuration.
- The same training interaction budget.

The independent test targets must not be used to decide when the curriculum advances.

### 6.2. Create the Evaluation Script

Create:

```bash
touch "$RL_DIR/evaluate_curriculum.py"
```
Add:

```python
import argparse
import csv
import json

from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

from stable_baselines3 import PPO

from train_reward_design import (
    create_env,
)

from train_obstacle_avoidance import (
    sha256,
)

from evaluate_reward_design import (
    aggregate_seeds,
)

from evaluation.obstacle_avoidance import (
    make_targets,
    evaluate_controller,
    summarize_results,
    save_csv,
)


def plot_training_curves(
    histories,
    output_dir,
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    metrics = [
        (
            "full_success_rate",
            "Validation Success Rate",
        ),

        (
            "full_collision_rate",
            "Validation Collision Rate",
        ),
    ]

    for strategy, runs in histories.items():

        reference_steps = np.asarray([
            int(row["step"])
            for row in runs[0]
        ])

        for ax, (metric, title) in zip(
            axes,
            metrics,
        ):

            values = []

            for rows in runs:

                steps = np.asarray([
                    int(row["step"])
                    for row in rows
                ])

                if not np.array_equal(
                    reference_steps,
                    steps,
                ):

                    raise ValueError(
                        "Validation timesteps differ "
                        "between training runs."
                    )

                values.append([

                    100 * float(row[metric])

                    for row in rows
                ])

            values = np.asarray(values)

            mean = np.mean(
                values,
                axis=0,
            )

            std = np.std(
                values,
                axis=0,

                ddof=1 if len(values) > 1 else 0,
            )

            ax.plot(

                reference_steps,

                mean,

                label=strategy,
            )

            if len(values) > 1:

                ax.fill_between(

                    reference_steps,

                    np.clip(
                        mean - std,
                        0,
                        100,
                    ),

                    np.clip(
                        mean + std,
                        0,
                        100,
                    ),

                    alpha=0.15,
                )

            ax.set_title(title)

            ax.set_xlabel(
                "Training steps"
            )

            ax.set_ylabel("Percentage (%)")

            ax.set_ylim(0, 100)

            ax.legend()

    fig.tight_layout()

    fig.savefig(

        output_dir
        / "curriculum_learning_curves.png",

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
        default="results/curriculum",
    )

    parser.add_argument(
        "--profile",
        default="dense",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
    )

    parser.add_argument(
        "--strategies",

        nargs="+",

        choices=[
            "full",
            "fixed",
            "adaptive",
        ],

        default=[
            "full",
            "fixed",
            "adaptive",
        ],
    )

    args = parser.parse_args()

    run_dir = Path(
        args.run_dir
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    env = create_env(

        args.scene,

        args.motor_policy,

        reward_profile=args.profile,

        skill_horizon=1,
    )

    try:

        targets = make_targets(

            env.scenario_env,

            seed=300,

            n_targets=32,
        )

        summaries = {}

        histories = {}

        reference_config = None

        for strategy in args.strategies:

            seed_summaries = []

            histories[strategy] = []

            for seed in args.seeds:

                experiment_dir = (

                    run_dir

                    / strategy

                    / f"seed_{seed}"
                )

                with (
                    experiment_dir / "config.json"
                ).open() as file:

                    config = json.load(file)

                if (
                    config["profile"]
                    != args.profile
                ):

                    raise ValueError(
                        "Reward profiles differ."
                    )

                if (
                    config["scene_sha256"]
                    != sha256(args.scene)

                    or config["motor_policy_sha256"]
                    != sha256(args.motor_policy)
                ):

                    raise ValueError(
                        "Scene or motor policy differs."
                    )

                comparison_config = {

                    "timesteps": (
                        config["actual_timesteps"]
                    ),

                    "skill_horizon": (
                        config["skill_horizon"]
                    ),

                    "train_curriculum": (
                        config["train_curriculum"]
                    ),

                    "validation_curriculum": (
                        config["validation_curriculum"]
                    ),
                }

                if reference_config is None:

                    reference_config = (
                        comparison_config
                    )

                elif (
                    comparison_config
                    != reference_config
                ):

                    raise ValueError(
                        "Training or validation "
                        "conditions differ between runs."
                    )

                model = PPO.load(

                    experiment_dir
                    / "best_model.zip",

                    device="cpu",
                )

                results = evaluate_controller(

                    env,

                    model,

                    targets,

                    f"{strategy}_seed_{seed}",
                )

                seed_summaries.append(
                    summarize_results(results)
                )

                save_csv(

                    results,

                    output_dir

                    / f"{strategy}_seed_{seed}.csv",
                )

                with (
                    experiment_dir

                    / "validation_history.csv"
                ).open() as file:

                    histories[strategy].append(
                        list(
                            csv.DictReader(file)
                        )
                    )

            summaries[strategy] = (
                aggregate_seeds(
                    seed_summaries
                )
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

        plot_training_curves(

            histories,

            output_dir,
        )

        # Compare test success and collision rates.

        names = list(
            summaries.keys()
        )

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(10, 4),
        )

        metrics = [
            "success_rate",
            "collision_rate",
        ]

        for ax, metric in zip(
            axes,
            metrics,
        ):

            means = [

                summaries[name][metric]["mean"]
                * 100

                for name in names
            ]

            errors = [

                (
                    summaries[name][metric]["std"]
                    or 0
                ) * 100

                for name in names
            ]

            ax.bar(

                names,

                means,

                yerr=errors,

                capsize=4,
            )

            ax.set_title(metric)

            ax.set_ylim(0, 100)

            ax.set_ylabel(
                "Percentage (%)"
            )

        fig.tight_layout()

        fig.savefig(

            output_dir
            / "curriculum_test_comparison.png",

            dpi=200,
        )

        plt.close(fig)

    finally:

        env.close()


if __name__ == "__main__":

    main()
```

### 6.3. Run the Evaluation

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --profile dense \
    --run-dir "$RL_DIR/runs/curriculum/ppo" \
    --output-dir "$RL_DIR/results/curriculum" \
    --seeds 0
```
The evaluation generates:

```text
results/
└── curriculum/
    ├── training_targets.png
    ├── full_seed_0.csv
    ├── fixed_seed_0.csv
    ├── adaptive_seed_0.csv
    ├── summary.json
    ├── curriculum_learning_curves.png
    └── curriculum_test_comparison.png
```

### 6.4. Compare Learning Efficiency

Inspect:

```text
curriculum_learning_curves.png
```
The main objective is to determine whether curriculum learning improves learning efficiency.

For example, investigate:

- Which strategy reaches a predefined validation success rate first?
- Which strategy experiences fewer collisions during training evaluation?
- Does the adaptive strategy outperform the fixed schedule?
- Does the curriculum improve final test performance?
- Does starting with simpler tasks introduce limitations when learning more difficult navigation behaviours?

A curriculum may improve early learning without improving final performance.

Both aspects should be reported independently.

### 6.5. Analyse Stage Transitions

Inspect the file:

```text
runs/curriculum/ppo/adaptive/seed_0/stage_events.csv
```
For illustration, the file may contain:

```csv
step,stage,available_targets,reason
0,1,24,initial
15360,2,48,performance
56320,3,96,deadline
```
These are hypothetical values.

> A `performance` transition indicates that the validation criteria were satisfied.
> A `deadline` transition indicates that the training deadline was reached before the required performance criteria were satisfied.

### 6.6. Visualize the Learned Policy

Locate the adaptive curriculum checkpoint:

```bash
export CURRICULUM_POLICY="$RL_DIR/runs/curriculum/ppo/adaptive/seed_0/best_model.zip"
```
Reuse the skill selection visualization script from Tutorial 07:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_skill_selection.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$CURRICULUM_POLICY" \
    --skill-horizon 1 \
    --render
```
Visualize the other policies using the same scenario.

### 6.7. Repeat with Multiple Seeds

For a more reliable experimental comparison, repeat each strategy with independent training seeds.

If seed 0 has already completed:

```bash
for STRATEGY in full fixed adaptive; do

    for SEED in 1 2; do

        run_rl --project "$MICRODUCK_RL" \
            python "$RL_DIR/train_curriculum.py" \
            --scene "$VISUAL_SCENE" \
            --motor-policy "$MICRODUCK_POLICY" \
            --strategy "$STRATEGY" \
            --profile dense \
            --timesteps 102400 \
            --seed "$SEED" \
            --run-name ppo

    done

done
```
Evaluate all seeds:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_curriculum.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --profile dense \
    --run-dir "$RL_DIR/runs/curriculum/ppo" \
    --output-dir "$RL_DIR/results/curriculum" \
    --seeds 0 1 2
```

### 6.8. Results Table

Complete the following table:

| Metric | No Curriculum | Fixed Curriculum | Adaptive Curriculum |
| --- | --- | --- | --- |
| Final success rate (%) | TBD | TBD | TBD |
| Collision rate (%) | TBD | TBD | TBD |
| Fall rate (%) | TBD | TBD | TBD |
| Blocked-path success (%) | TBD | TBD | TBD |
| Mean final distance (m) | TBD | TBD | TBD |
| Mean successful path length (m) | TBD | TBD | TBD |
| Steps to reach 60% validation success | TBD | TBD | TBD |

For multiple seeds, report the mean and standard deviation.

If a strategy never reaches the specified validation threshold, report it as "Not reached" rather than assigning an arbitrary timestep value.

---

## 7. Further Experiments

### Experiment 1 - Curriculum Transition Thresholds

Investigate different sccess rate requirements.

| Configuration | Stage 1 Threshold | Stage 2 Threshold |
| --- | ---: | ---: |
| A | 50% | 50% |
| B | 70% | 60% |
| C | 80% | 80% |

Higher thresholds may result in more time spent learning simpler tasks.

However, they may also delay exposure to difficult scenarios.

### Experiment 2 - Curriculum Scheduling

Compare different fixed schedules.

| Schedule | Stage 1 | Stage 2 | Stage 3 |
| --- | ---: | ---: | ---: |
| Fast progression | 10% | 20% | 70% |
| Balanced progression | 25% | 30% | 45% |
| Slow progression | 40% | 30% | 30% |

Keep the total training budget unchanged.

Determine whether MicroDuck benefits from additional time spent learning basic navigation.

### Experiment 3 - Continuous Difficulty Progression

Instead of defining three discrete stages, gradually modify task parameters.

Possible parameters include:

- Maximum target distance.
- Initial target orientation.
- Number of obstacles.
- Obstacle density.
- Probability of target occlusion.
- Camera noise.

This produces a more continuous curriculum instead of abrupt changes between difficulty stages.

A curriculum that changes the obstacle layout requires extending the current scenario generation and reset functionality.

### Experiment 4 - Catastrophic Forgetting

Investigate whether the agent loses previously learned abilities when training on more difficult scenarios.

Compare:

| Strategy | Available Targets After Advancing |
| --- | --- |
| Cumulative curriculum | Previous and current targets |
| Sequential curriculum | Only targets from the current difficulty group |

Evaluate both policies separately on easy, intermediate and advanced scenarios.

This helps determine whether maintaining previous experiences improves the retention of simpler behaviours.

### Experiment 5 - Curriculum Learning for Human-Robot Interaction

The same methodology can be applied to interaction tasks.

For example, MicroDuck could progressively learn to participate in a joint attention game.

```mermaid
flowchart TD

    A["Stage 1: One Visible Object"]

    A --> B["Stage 2: Multiple Objects"]

    B --> C["Stage 3: Human Selects Target"]

    C --> D["Stage 4: Ambiguous or Occluded Target"]

    D --> E["Adaptive Interaction Policy"]
```
Possible curriculum stages:

| Stage | Interaction Task |
| --- | --- |
| 1 | Approach one clearly visible object |
| 2 | Select the correct object among several alternatives |
| 3 | Identify an object indicated by a person |
| 4 | Respond when the object is partially occluded |
| 5 | Adapt behaviour to different human interaction patterns |

These experiments would require additional perception and interaction modules. However, the underlying curriculum scheduling methodology could be reused.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.

