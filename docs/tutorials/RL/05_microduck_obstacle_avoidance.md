# Tutorial 05 - MicroDuck Obstacle Avoidance

## Table of Contents

- [1. Overview](#1-overview)
- [2. Task and Experimental Design](#2-task-and-experimental-design)
- [3. Train the PPO Policy](#3-train-the-ppo-policy)
- [4. Monitor and Visualize Training](#4-monitor-and-visualize-training)
- [5. Evaluate and Compare Controllers](#5-evaluate-and-compare-controllers)
- [6. Improve the Learned Policy](#6-improve-the-learned-policy)

---

## 1. Overview

In the previous tutorial, MicroDuck learned to navigate towards a target in an obstacle-free environment.

In this tutorial, we will extend the navigation task by introducing obstacles. MicroDuck must learn to reach the target while avoiding collisions and maintaining its balance.

We will reuse the pretrained locomotion policy and train a new high-level navigation policy using Proximal POlicy Optimization (PPO).

```mermaid
flowchart TD

    A["MuJoCo Environment"] --> B["Robot State"]
    A --> C["Target Position"]
    A --> D["Obstacle Information"]

    B --> E["PPO Navigation Policy"]
    C --> E
    D --> E

    E --> F["Velocity Commands"]
    F --> G["Pretrained Motor Policy"]
    G --> H["Joint Control"]

    H --> A
```
The locomotion policy remains frozen during training.

### Learning Objectives

- Extend an existing Gymnasium environment.
- Obtain obstacle information from MuJoCo.
- Detect physical collisions.
- Design a reward function for obstacle avoidance.
- Train and evaluate a navigation policy using PPO.
- Compare obstacle-aware and obstacle-unaware navigation policies.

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

Set the path to the obstacle scene created in Tutorial 02:

```bash
export SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_obstacles.xml"
```

Reuse the motor policy from the previous tutorials:

```bash
echo "$MICRODUCK_POLICY"
```

If the variable is not defined, locate the ONNX policies:

```bash
find "$MICRODUCK_RL" -name "*.onnx"
```

Define the path to the appropriate motor policy:

```bash
export MICRODUCK_POLICY="/absolute/path/to/velstand.onnx"
```

Verify the required files:

```bash
ls "$SCENE"
ls "$MICRODUCK_POLICY"
```

---

## 2. Task and Experimental Design

### 2.1. Simulation Environment

We will use the obstacle scene create in Tutorial 02.

The environment contains:

- MicroDuck.
- A flat floor.
- A target marker.
- Three physical obstacles.

Visualize the environment:

```bash
run_rl --project "$MICRODUCK_RL" \
    python -m mujoco.viewer \
    --mjcf="$SCENE"
```
Initially, the obstacles will remain in fixed positions, while the target position changes between episodes.

## 2.2. Observation Space

The previous target-reaching environment uses an 11-dimensional observation vector.

We will extend this vector by adding three features for each obstacle:

- Relative X position.
- Relative Y position.
- Approximate distance to the obstacle boundary.

All relative positions are expressed in the robot's coordinate frame.

| Observation | Dimensions |
| --- | ---: |
| Original navigation observations | 11 |
| Obstacle 1 | 3 |
| Obstacle 2 | 3 |
| Obstacle 3 | 3 |
| **Total** | **20** |

The obstacle information is obtained directly from MuJoCo.

In future tutorials, this privileged information may be replaced by camera images, depth measurements or distance sensors.

### 2.3. Action Space

The action space remains unchanged from Tutorial 04.

```python
action = [linear_velocity, angular_velocity]
```

| Action | Normalized Range | Maximum Velocity |
| --- | --- | --- |
| Linear velocity | [-1, 1] | 0.20 m/s |
| Angular velocity | [-1, 1] | 0.50 rad/s |

The high-level policy generates velocity commands, while the pretrained motor policy controls MicroDuck's joints.

### 2.4. Reward Function

The target-reaching reward is extended with a collision penalty.

| Reward Component | Value |
| --- | --- |
| Distance progress | 2.0 × distance reduction |
| Step penalty | -0.01 |
| Target reached | +5.0 |
| Robot falls | -5.0 |
| Robot leaves the arena | -5.0 |
| Obstacle collision | -5.0 |

When a collision occurs, the reward for that step is replaced by the collision penalty.

An episode ends when:

- The target is reached.
- The robot falls.
- The robot collides with an obstacle.
- The robot leaves the arena.
- The maximum episode length is reached.

### 2.5. Implement Collision Detection

Collision detection must be performed during the physics simulation, not only after each high-level navigation action.

Open:

```text
reinforcement_learning/python_rl/controllers/motor_policy.py
```
Inside the constructor of `MicroDuckMotorController`, add:

```python
self.after_physics_step = None
```
Locate the following instruction inside the physics integration loop of `step_motor()`:

```python
mujoco.mj_step(self.model, self.data)
```
Immediately after it add:

```python
if self.after_physics_step is not None:
    self.after_physics_step()
```
This allows the obstacle avoidance environment to detect brief collisions occurring between navigation decisions.

Do not remove the remaining functionality of the original motor controller.

### 2.6. Create the Obstacle Avoidance Environment

Create the following file:

```bash
touch "$RL_DIR/environments/microduck_obstacle_env.py"
```
The new environment will extend the Gymnasium environment implemented in Tutorial 03.

Add the following code:

```python
import gymnasium as gym
from gymnasium import spaces

import mujoco
import numpy as np


class MicroDuckObstacleEnv(gym.Wrapper):

    OBSTACLE_NAMES = [
        "hri_obstacle_01_geom",
        "hri_obstacle_02_geom",
        "hri_obstacle_03_geom",
    ]

    def __init__(self, env):

        super().__init__(env)

        self.base_env = env.unwrapped

        self.model = self.base_env.model
        self.data = self.base_env.data
        self.motor = self.base_env.motor

        self.collision = False
        self.episode_reward = 0.0

        self.targets = []
        self.rng = np.random.default_rng()

        # Identify the robot's main body.

        self.root_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "trunk_base",
        )

        if self.root_id < 0:
            raise ValueError("Robot body not found.")

        # Identify obstacle geometries.

        self.obstacle_ids = []

        for name in self.OBSTACLE_NAMES:

            geom_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                name,
            )

            if geom_id < 0:

                raise ValueError(
                    f"Obstacle not found: {name}"
                )

            self.obstacle_ids.append(geom_id)

        # Identify all geometries belonging to
        # the robot.

        self.robot_geom_ids = set()

        for geom_id in range(self.model.ngeom):

            body_id = int(
                self.model.geom_bodyid[geom_id]
            )

            while body_id != 0:

                if body_id == self.root_id:

                    self.robot_geom_ids.add(geom_id)
                    break

                body_id = int(
                    self.model.body_parentid[body_id]
                )

        # Extend the observation space.

        original_space = env.observation_space

        if original_space.shape != (11,):

            raise ValueError(
                "Expected 11 original observations."
            )

        extra_dimensions = 3 * len(
            self.obstacle_ids
        )

        low = np.concatenate([
            original_space.low,
            np.full(extra_dimensions, -1.0),
        ])

        high = np.concatenate([
            original_space.high,
            np.full(extra_dimensions, 1.0),
        ])

        self.observation_space = spaces.Box(
            low=low.astype(np.float32),
            high=high.astype(np.float32),
            dtype=np.float32,
        )

        # Register collision detection.

        if not hasattr(
            self.motor,
            "after_physics_step",
        ):

            raise RuntimeError(
                "Install the physics-step callback first."
            )

        self.motor.after_physics_step = (
            self._check_collision
        )

    def robot_position(self):

        return self.data.xpos[
            self.root_id, :2
        ].copy()

    def robot_heading(self):

        rotation = self.data.xmat[
            self.root_id
        ].reshape(3, 3)

        return np.arctan2(
            rotation[1, 0],
            rotation[0, 0],
        )

    def obstacle_geometry(self):

        centres = []
        radii = []

        for geom_id in self.obstacle_ids:

            centres.append(
                self.data.geom_xpos[
                    geom_id, :2
                ].copy()
            )

            geom_type = self.model.geom_type[
                geom_id
            ]

            size = self.model.geom_size[
                geom_id
            ]

            # Approximate each obstacle using
            # a conservative bounding circle.

            if geom_type == mujoco.mjtGeom.mjGEOM_BOX:

                radius = np.hypot(
                    size[0],
                    size[1],
                )

            elif geom_type in (
                mujoco.mjtGeom.mjGEOM_SPHERE,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
            ):

                radius = size[0]

            else:

                radius = self.model.geom_rbound[
                    geom_id
                ]

            radii.append(float(radius))

        return (
            np.asarray(centres),
            np.asarray(radii),
        )

    def _get_obstacle_observations(self):

        robot_xy = self.robot_position()
        yaw = self.robot_heading()

        rotation = np.array([
            [np.cos(yaw), np.sin(yaw)],
            [-np.sin(yaw), np.cos(yaw)],
        ])

        centres, radii = self.obstacle_geometry()

        observations = []

        for centre, radius in zip(
            centres,
            radii,
        ):

            relative_world = centre - robot_xy

            relative_robot = (
                rotation @ relative_world
            )

            distance = (
                np.linalg.norm(relative_world)
                - radius
            )

            observations.extend([
                relative_robot[0] / 2.0,
                relative_robot[1] / 2.0,
                distance / 2.0,
            ])

        return np.clip(
            observations,
            -1.0,
            1.0,
        ).astype(np.float32)

    def _augment_observation(self, observation):

        return np.concatenate([
            observation,
            self._get_obstacle_observations(),
        ]).astype(np.float32)

    def _check_collision(self):

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            collision = (
                (
                    geom1 in self.robot_geom_ids
                    and geom2 in self.obstacle_ids
                )
                or
                (
                    geom2 in self.robot_geom_ids
                    and geom1 in self.obstacle_ids
                )
            )

            if collision and contact.dist <= 0.0:

                self.collision = True
                return

    def reset(self, *, seed=None, options=None):

        self.collision = False
        self.episode_reward = 0.0

        options = dict(options or {})

        if seed is not None:

            self.rng = np.random.default_rng(seed)

        if (
            "target_xy" not in options
            and self.targets
        ):

            index = self.rng.integers(
                len(self.targets)
            )

            options["target_xy"] = (
                self.targets[index][0].copy()
            )

        observation, info = self.env.reset(
            seed=seed,
            options=options,
        )

        self._check_collision()

        if self.collision:

            raise RuntimeError(
                "Invalid initial obstacle contact."
            )

        info["collision"] = False

        return (
            self._augment_observation(observation),
            info,
        )

    def step(self, action):

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = self.env.step(action)

        self._check_collision()

        info = dict(info)

        if self.collision:

            reward = -5.0

            terminated = True
            truncated = False

            info["is_success"] = False

            info["termination_reason"] = (
                "obstacle_collision"
            )

        elif info.get("fell_over", False):

            info["is_success"] = False

        self.episode_reward += float(reward)

        info["collision"] = bool(
            self.collision
        )

        info["episode_reward"] = (
            self.episode_reward
        )

        return (
            self._augment_observation(observation),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def close(self):

        self.motor.after_physics_step = None

        super().close()
```
The new environment retains all the functionality of the original navigation environment while introducing obstacle observations and collision termination.

---

## 3. Train the PPO Policy

### 3.1. Create the Experimental Scenarios

We will evaluate two different types of navigation scenarios:

| Scenario | Description |
| --- | --- |
| Direct path | The robot can approach the target without encountering an obstacle. |
| Blocked path | The robot must navigate around one or more obstacles. |

Create:

```bash
touch "$RL_DIR/evaluation/obstacle_avoidance.py"
```
Add:

```python
import csv
import time

from pathlib import Path

import numpy as np


def point_segment_distance(point, start, end):

    direction = end - start

    denominator = np.dot(
        direction,
        direction,
    )

    if denominator < 1e-8:

        return np.linalg.norm(point - start)

    t = np.dot(
        point - start,
        direction,
    ) / denominator

    t = np.clip(t, 0.0, 1.0)

    closest_point = start + t * direction

    return np.linalg.norm(
        point - closest_point
    )


def make_targets(env, seed, n_targets):

    if n_targets % 2 != 0:

        raise ValueError(
            "Use an even number of targets."
        )

    rng = np.random.default_rng(seed)

    env.reset(seed=seed)

    start = env.robot_position()

    centres, radii = env.obstacle_geometry()

    direct = []
    blocked = []

    for _ in range(50000):

        radius = rng.uniform(0.60, 1.30)
        angle = rng.uniform(-np.pi, np.pi)

        target = start + radius * np.array([
            np.cos(angle),
            np.sin(angle),
        ])

        # Reject targets outside the arena.

        if np.any(np.abs(target) > 1.70):
            continue

        # Reject targets too close to obstacles.

        distances = np.linalg.norm(
            centres - target,
            axis=1,
        )

        if np.any(distances < radii + 0.25):
            continue

        # Approximate whether the direct path
        # is obstructed.

        is_blocked = any(
            point_segment_distance(
                centre,
                start,
                target,
            ) < obstacle_radius + 0.12

            for centre, obstacle_radius
            in zip(centres, radii)
        )

        if is_blocked:

            if len(blocked) < n_targets // 2:

                blocked.append((target, True))

        else:

            if len(direct) < n_targets // 2:

                direct.append((target, False))

        if (
            len(direct) == n_targets // 2
            and len(blocked) == n_targets // 2
        ):

            break

    if len(direct) + len(blocked) != n_targets:

        raise RuntimeError(
            "Not enough valid targets were generated."
        )

    targets = direct + blocked

    order = rng.permutation(len(targets))

    return [targets[i] for i in order]


def run_episode(
    env,
    model,
    target,
    blocked,
    seed,
    render=False,
):

    observation, _ = env.reset(
        seed=seed,
        options={
            "target_xy": target.copy(),
        },
    )

    total_reward = 0.0
    steps = 0

    expected_shape = model.observation_space.shape

    while True:

        start_time = time.perf_counter()

        # Support both previous and new policies.

        if expected_shape == (11,):

            model_observation = observation[:11]

        elif expected_shape == (20,):

            model_observation = observation

        else:

            raise ValueError(
                f"Unsupported observations: {expected_shape}"
            )

        action, _ = model.predict(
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

        total_reward += reward
        steps += 1

        if render:

            env.render()

            elapsed = (
                time.perf_counter() - start_time
            )

            time.sleep(
                max(0.0, 0.20 - elapsed)
            )

        if terminated or truncated:
            break

    return {
        "target_x": float(target[0]),
        "target_y": float(target[1]),

        "blocked_path": int(blocked),

        "success": int(
            info.get("is_success", False)
        ),

        "collision": int(
            info.get("collision", False)
        ),

        "fell_over": int(
            info.get("fell_over", False)
        ),

        "final_distance": float(
            info["distance_to_target"]
        ),

        "path_length": float(
            info["path_length"]
        ),

        "reward": float(total_reward),

        "steps": steps,

        "termination_reason": str(
            info.get("termination_reason", "")
        ),
    }


def evaluate_controller(
    env,
    model,
    targets,
    controller_name,
):

    results = []

    for i, (target, blocked) in enumerate(targets):

        result = run_episode(
            env=env,
            model=model,
            target=target,
            blocked=blocked,
            seed=1000 + i,
        )

        result["controller"] = controller_name

        results.append(result)

    return results


def summarize_results(results):

    blocked = [
        r for r in results
        if r["blocked_path"]
    ]

    successful = [
        r for r in results
        if r["success"]
    ]

    return {
        "success_rate": float(
            np.mean([
                r["success"] for r in results
            ])
        ),

        "collision_rate": float(
            np.mean([
                r["collision"] for r in results
            ])
        ),

        "fall_rate": float(
            np.mean([
                r["fell_over"] for r in results
            ])
        ),

        "blocked_success_rate": float(
            np.mean([
                r["success"] for r in blocked
            ])
        ) if blocked else None,

        "mean_final_distance": float(
            np.mean([
                r["final_distance"] for r in results
            ])
        ),

        "mean_reward": float(
            np.mean([
                r["reward"] for r in results
            ])
        ),

        "mean_successful_path_length": float(
            np.mean([
                r["path_length"] for r in successful
            ])
        ) if successful else None,
    }


def save_csv(results, filename):

    filename = Path(filename)

    filename.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with filename.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)
```
Th blocked-path classification is an approximation based on the obstacle bounding circles. Actual collisions are detected using MuJoCo contacts.

### 3.2. Create the Training Script

Create:

```bash
touch "$RL_DIR/train_obstacle_avoidance.py"
```
Add:

```python
import argparse
import hashlib
import json

from pathlib import Path

from stable_baselines3 import PPO

from stable_baselines3.common.callbacks import (
    BaseCallback,
)

from stable_baselines3.common.env_checker import (
    check_env,
)

from stable_baselines3.common.monitor import Monitor

from environments.microduck_env import MicroDuckEnv

from environments.microduck_obstacle_env import (
    MicroDuckObstacleEnv,
)

from evaluation.obstacle_avoidance import (
    make_targets,
    evaluate_controller,
    summarize_results,
    save_csv,
)


ROOT = Path(__file__).resolve().parent


def create_env(scene, motor_policy, render_mode=None):

    base_env = MicroDuckEnv(
        scene_path=scene,
        policy_path=motor_policy,
        render_mode=render_mode,
        max_episode_steps=100,
    )

    return MicroDuckObstacleEnv(base_env)


def sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


class ValidationCallback(BaseCallback):

    def __init__(
        self,
        eval_env,
        targets,
        run_dir,
        eval_freq=10240,
    ):

        super().__init__()

        self.eval_env = eval_env
        self.targets = targets
        self.run_dir = Path(run_dir)

        self.eval_freq = eval_freq
        self.best_score = None

    def validate(self):

        results = evaluate_controller(
            self.eval_env,
            self.model,
            self.targets,
            "PPO",
        )

        metrics = summarize_results(results)

        print(
            f"\nValidation at {self.num_timesteps}:"
        )

        print(metrics)

        for name, value in metrics.items():

            if value is not None:

                self.logger.record(
                    f"validation/{name}",
                    value,
                )

        # Prioritize successful navigation,
        # fewer collisions and lower distance.

        score = (
            metrics["success_rate"],
            -metrics["collision_rate"],
            -metrics["mean_final_distance"],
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

    def _on_step(self):

        if self.n_calls % self.eval_freq == 0:

            self.validate()

        return True

    def _on_training_end(self):

        self.validate()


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
        default=204800,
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
    )

    train_env.targets = make_targets(
        train_env,
        seed=100,
        n_targets=96,
    )

    if args.check_only:

        try:

            check_env(train_env, warn=True)

            observation, _ = train_env.reset(seed=0)

            print(
                "Observation shape:",
                observation.shape,
            )

            print(
                "Action space:",
                train_env.action_space,
            )

            print("Environment validation completed.")

        finally:

            train_env.close()

        return

    eval_env = create_env(
        args.scene,
        args.motor_policy,
    )

    validation_targets = make_targets(
        eval_env,
        seed=200,
        n_targets=24,
    )

    run_dir = (
        ROOT
        / "runs"
        / "obstacle_avoidance"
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

    config["train_targets"] = [
        {
            "position": target.tolist(),
            "blocked": blocked,
        }
        for target, blocked in train_env.targets
    ]

    config["validation_targets"] = [
        {
            "position": target.tolist(),
            "blocked": blocked,
        }
        for target, blocked in validation_targets
    ]

    with (run_dir / "config.json").open("w") as file:

        json.dump(config, file, indent=4)

    model = PPO(
        policy="MlpPolicy",
        env=Monitor(train_env),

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

    callback = ValidationCallback(
        eval_env,
        validation_targets,
        run_dir,
    )

    try:

        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
        )

        model.save(
            run_dir / "final_model"
        )

    finally:

        train_env.close()
        eval_env.close()


if __name__ == "__main__":

    main()
```

### 3.3. Validate the Environment

Before training, execute:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_obstacle_avoidance.py" \
    --scene "$SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --check-only
```
Expected output:

```text
Observation shape: (20,)
Action space: Box(-1.0, 1.0, (2,), float32)
Environment validation completed.
```
Check manually that MicroDuck can move, that the obstacles have collisions enabled and that obstacle contacts are correctly detected.

### 3.4. Run a Short Training Test

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_obstacle_avoidance.py" \
    --scene "$SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 1024 \
    --run-name smoke_test
```
This experiment verifies that:

- The environment can be reset.
- The motor policy executes correctly.
- PPO receives valid observations.
- Training and validation complete.
- Policy checkpoints are generated.

A useful obstacle avoidance policy is not expected after only 1.024 timesteps.

### 3.5. Train the Final Policy

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_obstacle_avoidance.py" \
    --scene "$SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 204800 \
    --seed 0 \
    --run-name ppo
```

### 3.6. Training Parameters

| Parameter | Value |
| --- | --- |
| Algorithm | PPO |
| Policy | MlpPolicy |
| Total timesteps | 204,800 |
| Learning rate | 3 × 10⁻⁴ |
| Rollout length | 512 |
| Batch size | 64 |
| Optimization epochs | 10 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Network architecture | [64, 64] |
| Training targets | 96 |
| Validation targets | 24 |
| Test targets | 32 |

The new PPO policy is trained from scratch because its observation space differs from the previous target-reaching policy.

The pretrained ONNX motor policy is reused without modification.

The number of training timesteps may need to be increased depending on the experimental results.

---

## 4. Monitor and Visualize Training

### 4.1. TensorBoard

Open another terminal:

```bash
cd ~/RL_HRI
```
Launch TensorBoard:

```bash
uv run --with tensorboard tensorboard \
    --logdir reinforcement_learning/python_rl/runs/obstacle_avoidance \
    --host 127.0.0.1 \
    --port 6006
```
Open:

```text
http://localhost:6006
```
Monitor the following metrics:

| Metric | Desired Evolution |
| --- | --- |
| rollout/ep_rew_mean | Increase |
| validation/success_rate | Increase |
| validation/blocked_success_rate | Increase |
| validation/collision_rate | Decrease |
| validation/fall_rate | Decrease |
| validation/mean_final_distance | Decrease |

A higher reward alone does not demonstrate that the robot has learned to avoid obstacles.

The collision rate and blocked-path success rate are particularly important in this experiment. 

### 4.2. Locate the Trained Policy

After training:

```bash
ls "$RL_DIR/runs/obstacle_avoidance/ppo/seed_0"
```
Expected files:

```text
best_model.zip
final_model.zip
config.json
best_validation_results.csv
tensorboard/
```
Define the trained navigation policy:

```bash
export NAV_POLICY="$RL_DIR/runs/obstacle_avoidance/ppo/seed_0/best_model.zip"
```
The visualization commands are provided in the following section, using the evaluation script. 

---

## 5. Evaluate and Compare Controllers

### 5.1. Evaluation Protocol

Compare two high-level navigation policies:

| Controller | Target Information | Obstacle Information |
| --- | --- | --- |
| Target Reaching PPO | Yes | No |
| Obstacle Avoidance PPO | Yes | Yes |

Both controllers will be evaluated using:

- The same obstacle scene.
- The same motor policy.
- Identical target positions.
- Identical initial conditions.
- The same maximum episode length.

The test targets must not be used during training or model selection.

### 5.2. Create the Evaluation Script

Create:

```bash
touch "$RL_DIR/evaluate_obstacle_avoidance.py"
```
Add:

```python
import argparse
import json

from pathlib import Path

import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from train_obstacle_avoidance import create_env

from evaluation.obstacle_avoidance import (
    make_targets,
    run_episode,
    evaluate_controller,
    summarize_results,
    save_csv,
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
        "--model",
        required=True,
    )

    parser.add_argument(
        "--baseline",
        default=None,
    )

    parser.add_argument(
        "--run-dir",
        default="results/obstacle_avoidance",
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

    env = create_env(
        args.scene,
        args.motor_policy,
        render_mode=(
            "human" if args.render else None
        ),
    )

    try:

        targets = make_targets(
            env,
            seed=300,
            n_targets=32,
        )

        model = PPO.load(
            args.model,
            device="cpu",
        )

        if args.render:

            blocked_targets = [
                scenario
                for scenario in targets
                if scenario[1]
            ]

            target, blocked = blocked_targets[
                args.scenario
            ]

            result = run_episode(
                env=env,
                model=model,
                target=target,
                blocked=blocked,
                seed=1000,
                render=True,
            )

            print(result)

            return

        output_dir = Path(args.run_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        models = {
            "Obstacle Avoidance PPO": model,
        }

        if args.baseline:

            models["Target Reaching PPO"] = PPO.load(
                args.baseline,
                device="cpu",
            )

        summaries = {}

        for name, controller in models.items():

            results = evaluate_controller(
                env,
                controller,
                targets,
                name,
            )

            summaries[name] = (
                summarize_results(results)
            )

            filename = (
                name.lower().replace(" ", "_")
                + ".csv"
            )

            save_csv(
                results,
                output_dir / filename,
            )

        print(
            json.dumps(summaries, indent=4)
        )

        with (output_dir / "summary.json").open("w") as file:

            json.dump(
                summaries,
                file,
                indent=4,
            )

        metrics = [
            ("success_rate", "Success Rate"),
            ("collision_rate", "Collision Rate"),
            ("blocked_success_rate", "Blocked-path Success"),
        ]

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(12, 4),
        )

        for ax, (metric, title) in zip(
            axes,
            metrics,
        ):

            names = list(summaries.keys())

            values = [
                summaries[name][metric] * 100
                for name in names
            ]

            ax.bar(names, values)

            ax.set_title(title)
            ax.set_ylabel("Percentage (%)")
            ax.set_ylim(0, 100)

            ax.tick_params(
                axis="x",
                labelrotation=15,
            )

        fig.tight_layout()

        fig.savefig(
            output_dir / "controller_comparison.png",
            dpi=200,
        )

        plt.close(fig)

    finally:

        env.close()


if __name__ == "__main__":

    main()
```

### 5.3. Visualize the Learned Policy

Execute the new obstacle avoidance policy:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_obstacle_avoidance.py" \
    --scene "$SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$NAV_POLICY" \
    --render
```
MicroDuck will attempt to navigate towards a target in a blocked-path scenario.

To visualize a different scenario:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_obstacle_avoidance.py" \
    --scene "$SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$NAV_POLICY" \
    --render \
    --scenario 3
```

### 5.4. Compare Both Policies

Locate the target-reaching policy trained in Tutorial 04:

```bash
find "$RL_DIR/runs/target_reaching" \
    -name "best_model.zip"
```
Define its path:

```bash
export BASELINE_POLICY="/path/to/target_reaching/best_model.zip"
```
Run the evaluation:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_obstacle_avoidance.py" \
    --scene "$SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$NAV_POLICY" \
    --baseline "$BASELINE_POLICY" \
    --run-dir "$RL_DIR/results/obstacle_avoidance"
```

### 5.5. Analyze the Results

The evaluation generates:

```text
results/
└── obstacle_avoidance/
    ├── obstacle_avoidance_ppo.csv
    ├── target_reaching_ppo.csv
    ├── summary.json
    └── controller_comparison.png
```
Complete the following table using your experimental results:

| Metric | Target Reaching PPO | Obstacle Avoidance PPO |
| --- | --- | --- |
| Success rate ↑ | TBD | TBD |
| Collision rate ↓ | TBD | TBD |
| Fall rate ↓ | TBD | TBD |
| Blocked-path success rate ↑ | TBD | TBD |
| Mean final distance ↓ | TBD | TBD |
| Mean successful path length ↓ | TBD | TBD |

The main research question is:

> Does incorporating obstacle information into the observation space improve MicroDuck's ability to reach a target without collisions?

The new policy should ideally achieve a lower collision rate and a higher success rate, particularly in blocked-path scenarios.

---

## 6. Improve the Learned Policy

Once the initial experiment is completed, consider the following modifications.

### Experiment 1 - Collision Penalty

Evaluate different collision penalty values.

| Experiment | Collision Penalty |
| --- | ---: |
| A | -2.0 |
| B | -5.0 |
| C | -10.0 |

Determine whether larger penalties reduce collisions without preventing the robot from approaching the target.

### Experiment 2 - Proximity Penalty

Introduce an additional penalty when MicroDuck gets too close to obstacles.

This may help the robot learn to maintain a larger clearance instead of avoiding collisions at the last moment.

### Experiment 3 - Longer Training

Compare different training durations.

| Experiment | Timesteps |
| --- | ---: |
| A | 100,000 |
| B | 204,800 |
| C | 500,000 |

### Experiment 4 - Multiple Random Seeds

Repeat training using different random seeds:

```bash
for SEED in 0 1 2; do

    run_rl --project "$MICRODUCK_RL" \
        python "$RL_DIR/train_obstacle_avoidance.py" \
        --scene "$SCENE" \
        --motor-policy "$MICRODUCK_POLICY" \
        --timesteps 204800 \
        --run-name ppo_multiseed \
        --seed "$SEED"

done
```
Report the mean and standard deviation of the evaluation metrics across the different runs.

### Experiment 5 - Generalization

Evaluate the learned policy after modifying:

- Obstacle positions.
- Obstacle dimensions.
- Target positions.
- Initial robot orientation.

The current policy has only been trained with a fixed obstacle layout.

Its ability to generalize to unfamiliar environments will be addressed in the next tutorial.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.
