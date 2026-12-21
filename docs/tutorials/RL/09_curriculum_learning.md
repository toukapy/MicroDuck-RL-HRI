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


