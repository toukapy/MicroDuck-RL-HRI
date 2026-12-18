# Tutorial 06 - MicroDuck Visual Navigation

## Table of Contents

- [1. Overview](#1-overview)
- [2. Create a Visual MuJoCo Environment](#2-create-a-visual-mujoco-environment)
- [3. Implement RGB-D Perception](#3-implement-rgb-d-perception)
- [4. Create the Visual Navigation Environment](#4-create-the-visual-navigation-environment)
- [5. Train the Visual Navigation Policy](#5-train-the-visual-navigation-policy)
- [6. Visualize and Evaluate the Learned Policy](#6-visualize-and-evaluate-the-learned-policy)
- [7. Further Experiments](#7-further-experiments)

---

## 1. Overview

In Tutorial 05, MicroDuck learned to reach a target while avoiding obstacles using information obtained directly from the MuJoCo simulation.

However, a physical robot does not normally have access to the exact positions of every object in its environment.

In this tutorial, we will introduce a simulated onboard RGB-D camera. MicroDuck will use visual information to detect a target and nearby obstacles and generate navigation commands.

```mermaid
flowchart TD

    A["MuJoCo Environment"] --> B["RGB-D Camera"]

    B --> C["RGB Image"]
    B --> D["Depth Image"]

    C --> E["Target Detection"]
    C --> F["Obstacle Detection"]

    D --> G["Depth Estimation"]

    E --> H["Visual Observations"]
    F --> H
    G --> H

    H --> I["PPO Navigation Policy"]

    I --> J["Velocity Commands"]
    J --> K["Pretrained Motor Policy"]

    K --> L["MicroDuck Joint Control"]
    L --> A
```

### Learning Objectives

- Add a virtual camera to MicroDuck.
- Capture RGB and depth images in MuJoCo.
- Detect targets and obstacles using computer vision.
- Convert visual information into reinforcement learning observations.
- Train a visual navigation policy using PPO.
- Compare visual navigation with navigation-based on privileged information.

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

Define the original obstacle scene:

```bash
export OBSTACLE_SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_obstacles.xml"
```

Reuse the same motor policy as in the previous tutorials:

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

## 2. Create a Visual MuJoCo Environment

### 2.1. Scene Design

The new environment will contain:

- MicroDuck.
- A body-mounted RGB-D camera.
- A green target marker.
- Three magenta obstacles.
- A flat floor.

For this initial experiment, distinctive colours will simplify object detection without requiring a pretrained neural network.

The dimensions and physical properties of the obstacles remain unchanged.

### 2.2. Add a Camera to MicroDuck

We will generate a new MuJoCo scene from the obstacle scene created in Tutorial 02.

Create:

```bash
touch "$RL_DIR/scenes/build_visual_scene.py"
```
Add:

```python
import argparse

from pathlib import Path

import mujoco
import numpy as np


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scene",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--camera-x",
        type=float,
        default=0.11,
    )

    parser.add_argument(
        "--camera-z",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--pitch",
        type=float,
        default=20.0,
    )

    args = parser.parse_args()

    source = Path(args.scene).resolve()
    output = Path(args.output).resolve()

    if source == output:

        raise ValueError(
            "Do not overwrite the original scene."
        )

    if source.parent != output.parent:

        raise ValueError(
            "Save the new scene beside the original "
            "scene to preserve relative asset paths."
        )

    original_model = mujoco.MjModel.from_xml_path(
        str(source)
    )

    spec = mujoco.MjSpec.from_file(
        str(source)
    )

    # Locate MicroDuck's main body.

    body = spec.body("trunk_base")

    if body is None:

        raise ValueError(
            "Body trunk_base was not found."
        )

    # Define a forward-facing camera with a
    # downward pitch.
    #
    # Assumption:
    # +X is the robot's forward direction.

    pitch = np.deg2rad(args.pitch)

    right = np.array([
        0.0, -1.0, 0.0
    ])

    up = np.array([
        np.sin(pitch),
        0.0,
        np.cos(pitch),
    ])

    camera_z = np.cross(right, up)

    rotation = np.column_stack([
        right,
        up,
        camera_z,
    ])

    quaternion = np.zeros(4)

    mujoco.mju_mat2Quat(
        quaternion,
        rotation.flatten(),
    )

    body.add_camera(
        name="hri_nav_camera",

        pos=[
            args.camera_x,
            0.0,
            args.camera_z,
        ],

        quat=quaternion,

        fovy=70.0,
    )

    # Modify the visual target.

    target = spec.geom(
        "hri_target_marker"
    )

    if target is None:

        raise ValueError(
            "Target marker was not found."
        )

    target.material = ""

    target.rgba = [
        0.05, 0.95, 0.05, 1.0
    ]

    target.size[0] = 0.045

    target.pos[2] += 0.02

    target.contype = 0
    target.conaffinity = 0

    # Give all obstacles the same distinctive
    # visual colour.

    obstacle_names = [
        "hri_obstacle_01_geom",
        "hri_obstacle_02_geom",
        "hri_obstacle_03_geom",
    ]

    for name in obstacle_names:

        obstacle = spec.geom(name)

        if obstacle is None:

            raise ValueError(
                f"Obstacle not found: {name}"
            )

        obstacle.material = ""

        obstacle.rgba = [
            0.90, 0.05, 0.90, 1.0
        ]

    # Save the new scene.

    output.write_text(
        spec.to_xml(),
        encoding="utf-8",
    )

    # Verify that the scene loads successfully.

    model = mujoco.MjModel.from_xml_path(
        str(output)
    )

    assert model.nq == original_model.nq
    assert model.nv == original_model.nv
    assert model.nu == original_model.nu

    camera_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        "hri_nav_camera",
    )

    assert camera_id >= 0

    print("Visual scene generated:", output)
    print("Camera ID:", camera_id)


if __name__ == "__main__":

    main()
```
Generate the visual navigation scene:


```bash
export VISUAL_SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_visual.xml"
```

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/scenes/build_visual_scene.py" \
    --scene "$OBSTACLE_SCENE" \
    --output "$VISUAL_SCENE"
```

### 2.3. Inspect the New Scene

```bash
run_rl --project "$MICRODUCK_RL" \
    python -m mujoco.viewer \
    --mjcf="$VISUAL_SCENE"
```
Inspect the camera position and orientation using the MuJoCo viewer.

The camera should face forwards and slightly downwards, allowing MicroDuck to observe the floor and nearby objects.

If the robot's body obstructs the camera, adjust its position using:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/scenes/build_visual_scene.py" \
    --scene "$OBSTACLE_SCENE" \
    --output "$VISUAL_SCENE" \
    --camera-x 0.15 \
    --camera-z 0.12 \
    --pitch 20
```
The camera mounting position is an initial simulation configuration, not a calibrated model of MicroDuck's physical camera.

---

## 3. Implement RGB-D Perception

### 3.1. Camera Information

The camera will generate two synchronized images:

| Image | Shape | Information |
| --- | --- | --- |
| RGB | 120 × 160 × 3 | Colour information |
| Depth | 120 × 160 | Camera-axis depth in metres |

The RGB image will be used to identify targets and obstacles.

The depth image will provide approximate information about their distance from the camera.

### 3.2. Visual Target Detection

The green target will be detected through colour segmentation.

From its detected pixels, we can estimate:

- Whether the target is visible.
- Its horizontal image position.
- Its vertical image position.
- Its median depth.

The horizontal image position is particularly useful for determining whether MicroDuck should turn left or right.

### 3.3. Visual Obstacle Detection

The magenta obstacles will also be detected through colour segmentation.

The image will be divided into three horizontal regions:

```text
+----------------+----------------+----------------+
|                |                |                |
|      LEFT      |     CENTRE     |     RIGHT      |
|                |                |                |
+----------------+----------------+----------------+
```
For each region, the perception system estimates:

- Whether an obstacle is visible.
- The approximate depth of the nearest visible obstacle.

Instead of using MuJoCo geometry IDs or exact object positions, detection is performed using the rendered RGB-D images.

### 3.4. Implement the Perception Module

Create:

```bash
mkdir -p "$RL_DIR/perception"

touch "$RL_DIR/perception/__init__.py"

touch "$RL_DIR/perception/rgbd_perception.py"
```
Add:

```python
import mujoco
import numpy as np


class RGBDPerception:

    WIDTH = 160
    HEIGHT = 120

    MAX_DEPTH = 3.0

    def __init__(
        self,
        model,
        data,
        camera="hri_nav_camera",
    ):

        self.data = data
        self.camera = camera

        self.renderer = mujoco.Renderer(
            model,
            height=self.HEIGHT,
            width=self.WIDTH,
        )

        self.last_rgb = None
        self.last_depth = None

        self.target_mask = None
        self.obstacle_mask = None

    def capture(self):

        # RGB rendering.

        self.renderer.disable_depth_rendering()

        self.renderer.update_scene(
            self.data,
            camera=self.camera,
        )

        rgb = self.renderer.render().copy()

        # Depth rendering from the same
        # simulation state.

        self.renderer.enable_depth_rendering()

        depth = self.renderer.render().copy()

        self.renderer.disable_depth_rendering()

        self.last_rgb = rgb
        self.last_depth = depth

        return rgb, depth

    def detect_objects(self, rgb):

        image = rgb.astype(np.float32) / 255.0

        red = image[:, :, 0]
        green = image[:, :, 1]
        blue = image[:, :, 2]

        # Green target detection.

        target_mask = (
            (green > red + 0.15)
            & (green > blue + 0.15)
            & (green > 0.20)
        )

        # Magenta obstacle detection.

        obstacle_mask = (
            (red > green + 0.15)
            & (blue > green + 0.15)
            & (red > 0.20)
            & (blue > 0.20)
        )

        self.target_mask = target_mask
        self.obstacle_mask = obstacle_mask

        return target_mask, obstacle_mask

    def normalize_depth(self, depth):

        return float(
            np.clip(
                depth / self.MAX_DEPTH,
                0.0,
                1.0,
            )
        )

    def target_features(self, mask, depth):

        valid = (
            mask
            & np.isfinite(depth)
            & (depth > 0)
        )

        y, x = np.where(valid)

        if len(x) < 3:

            # Target not visible.

            return [
                0.0,
                0.0,
                0.0,
                1.0,
            ]

        centre_x = np.mean(x)
        centre_y = np.mean(y)

        x_normalized = (
            2.0 * centre_x / (self.WIDTH - 1)
            - 1.0
        )

        y_normalized = (
            2.0 * centre_y / (self.HEIGHT - 1)
            - 1.0
        )

        target_depth = np.median(
            depth[valid]
        )

        return [
            1.0,
            x_normalized,
            y_normalized,

            self.normalize_depth(
                target_depth
            ),
        ]

    def obstacle_features(self, mask, depth):

        features = []

        sectors = np.array_split(
            np.arange(self.WIDTH),
            3,
        )

        for sector in sectors:

            local_mask = mask[:, sector]
            local_depth = depth[:, sector]

            valid = (
                local_mask
                & np.isfinite(local_depth)
                & (local_depth > 0)
            )

            if np.count_nonzero(valid) < 3:

                features.extend([
                    0.0,
                    1.0,
                ])

            else:

                # Use a low percentile instead
                # of the absolute minimum to
                # reduce sensitivity to noise.

                distance = np.percentile(
                    local_depth[valid],
                    10,
                )

                features.extend([
                    1.0,

                    self.normalize_depth(
                        distance
                    ),
                ])

        return features

    def observe(self):

        rgb, depth = self.capture()

        target_mask, obstacle_mask = (
            self.detect_objects(rgb)
        )

        target = self.target_features(
            target_mask,
            depth,
        )

        obstacles = self.obstacle_features(
            obstacle_mask,
            depth,
        )

        return np.asarray(
            target + obstacles,
            dtype=np.float32,
        )

    def close(self):

        self.renderer.close()
```
This module provides a 10-dimensional visual observation vector.

Note that an obstacle that is not detected in the camera image is not necessarily absent from the environment. It may be outside the camera's field of view or occluded.

---

## 4. Create the Visual Navigation Environment

### 4.1. Observation Space

The new navigation policy will receive visual features and its previous action.

| Observation | Dimensions |
| --- | ---: |
| Target visibility | 1 |
| Target horizontal position | 1 |
| Target vertical position | 1 |
| Target depth | 1 |
| Left obstacle visibility and depth | 2 |
| Centre obstacle visibility and depth | 2 |
| Right obstacle visibility and depth | 2 |
| Previous navigation action | 2 |
| **Total** | **12** |

The previous action provides limited temporal context to the policy.

The original 20-dimensional observation vector from Tutorial 05 will not be provided to the visual policy.

### 4.2. Reward and Termination

We will retain the same reward function as Tutorial 05.

| Event | Reward |
| --- | --- |
| Moving closer to the target | +2 × distance reduction |
| Execution step | -0.01 |
| Reaching the target | +5 |
| Falling | -5 |
| Leaving the arena | -5 |
| Obstacle collision | -5 |

MuJoCo still rpovides ground-truth information for calculatin rewards, detecting collisions and evaluating task completion.

However, this information is not included in the visual policy's observations.

This distinction is important:

- **Training environment:** Can access the full simulation state.
- **Navigation policy:** Receives visual features and its previous action.

### 4.3. Implement the Environment

Create:

```bash
touch "$RL_DIR/environments/microduck_visual_env.py"
```
Add:

```python
import gymnasium as gym

from gymnasium import spaces

import numpy as np

from perception.rgbd_perception import (
    RGBDPerception,
)


class MicroDuckVisualEnv(gym.Wrapper):

    def __init__(self, env):

        super().__init__(env)

        self.base_env = env.unwrapped

        self.perception = RGBDPerception(
            model=self.base_env.model,
            data=self.base_env.data,
        )

        self.previous_action = np.zeros(
            2,
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=np.array([
                0, -1, -1, 0,
                0, 0,
                0, 0,
                0, 0,
                -1, -1,
            ], dtype=np.float32),

            high=np.ones(
                12,
                dtype=np.float32,
            ),

            dtype=np.float32,
        )

    def _get_visual_observation(self):

        visual_features = (
            self.perception.observe()
        )

        return np.concatenate([
            visual_features,
            self.previous_action,
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):

        self.previous_action.fill(0.0)

        _, info = self.env.reset(
            seed=seed,
            options=options,
        )

        observation = (
            self._get_visual_observation()
        )

        info = dict(info)

        info["target_visible"] = bool(
            observation[0]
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
            _,
            reward,
            terminated,
            truncated,
            info,
        ) = self.env.step(action)

        self.previous_action = action.copy()

        observation = (
            self._get_visual_observation()
        )

        info = dict(info)

        info["target_visible"] = bool(
            observation[0]
        )

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self):

        try:

            self.perception.close()

        finally:

            self.env.close()
```
The environment architecture is now:

```mermaid
flowchart TD

    A["MicroDuckEnv"] --> B["MicroDuckObstacleEnv"]

    B --> C["MicroDuckVisualEnv"]

    D["RGB-D Perception"] --> C

    C --> E["12-dimensional Observation"]

    E --> F["PPO Navigation Policy"]
```
The previous environment implementations are reused rather than duplicated.

### 4.4. Adapt the Shared Evaluation Functions

Open the following file from Tutorial 05:

```text
reinforcement_learning/python_rl/evaluation/obstacle_avoidance.py
```
Inside the `run_episode()` function, replace the observation selection block with:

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
        f"Unsupported observation shape: "
        f"{observation.shape}"
    )
```
This allows the same evaluation functions to support:

- The original 11-dimensional navigation policy.
- The 20-dimensional obstacle avoidance policy.
- The 12-dimensional visual navigation policy.

The visual policy must be evaluated using `MicroDuckVisualEnv`.

---

## 5. Train the Visual Navigation Policy

### 5.1. Training Script

Create:

```bash
touch "$RL_DIR/train_visual_navigation.py"
```
Add:

```python
import argparse
import json

from pathlib import Path

import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from stable_baselines3.common.env_checker import (
    check_env,
)

from stable_baselines3.common.monitor import Monitor

from train_obstacle_avoidance import (
    create_env as create_obstacle_env,
    ValidationCallback,
    sha256,
)

from environments.microduck_visual_env import (
    MicroDuckVisualEnv,
)

from evaluation.obstacle_avoidance import (
    make_targets,
)


ROOT = Path(__file__).resolve().parent


def create_env(
    scene,
    motor_policy,
    render_mode=None,
):

    obstacle_env = create_obstacle_env(
        scene,
        motor_policy,
        render_mode=render_mode,
    )

    return MicroDuckVisualEnv(
        obstacle_env
    )


def save_camera_preview(env, output):

    perception = env.perception

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 7),
    )

    axes[0, 0].imshow(
        perception.last_rgb
    )

    axes[0, 0].set_title("RGB Camera")

    depth_image = axes[0, 1].imshow(
        perception.last_depth,
        cmap="viridis_r",
        vmin=0,
        vmax=perception.MAX_DEPTH,
    )

    axes[0, 1].set_title("Depth Camera")

    fig.colorbar(
        depth_image,
        ax=axes[0, 1],
        label="Depth (m)",
    )

    axes[1, 0].imshow(
        perception.target_mask,
        cmap="gray",
    )

    axes[1, 0].set_title("Target Detection")

    axes[1, 1].imshow(
        perception.obstacle_mask,
        cmap="gray",
    )

    axes[1, 1].set_title("Obstacle Detection")

    for ax in axes.flatten():

        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=200,
    )

    plt.close(fig)

    print("Camera preview saved:", output)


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

    parser.add_argument(
        "--preview-camera",
        action="store_true",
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

    args = parser.parse_args()

    train_env = create_env(
        args.scene,
        args.motor_policy,
    )

    eval_env = None

    try:

        if args.preview_camera:

            observation, _ = train_env.reset(
                seed=args.seed,

                options={
                    "target_xy": [
                        args.target_x,
                        args.target_y,
                    ],
                },
            )

            print(
                "Visual observation:",
                observation,
            )

            save_camera_preview(
                train_env,

                ROOT / "results"
                / "visual_navigation"
                / "camera_preview.png",
            )

            return

        train_targets = make_targets(
            train_env.env,
            seed=100,
            n_targets=96,
        )

        train_env.env.targets = train_targets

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
        )

        validation_targets = make_targets(
            eval_env.env,
            seed=200,
            n_targets=24,
        )

        run_dir = (
            ROOT
            / "runs"
            / "visual_navigation"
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

        config["observation_dimensions"] = 12

        with (run_dir / "config.json").open("w") as file:

            json.dump(
                config,
                file,
                indent=4,
            )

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

        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
        )

        model.save(
            run_dir / "final_model"
        )

    finally:

        train_env.close()

        if eval_env is not None:

            eval_env.close()


if __name__ == "__main__":

    main()
```

### 5.2. Preview the Camera

Before training, inspect the information provided by the camera.

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --preview-camera
```
The following image will be generated:

```text
reinforcement_learning/python_rl/results/
└── visual_navigation/
    └── camera_preview.png
```
Inspect the four panels:

- RGB camera image.
- Depth camera image.
- Target segmentation mask.
- Obstacle segmentation mask.

Try a different target position:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --preview-camera \
    --target-x 0.9 \
    --target-y -0.3
```
Do not continue until the camera and segmentation masks work correctly.

If the masks fail, inspect the rendered colours and adjust the segmentation thresholds in `rgbd_perception.py`.

### 5.3. Validate the Gymnasium Environment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --check-only
```
Expected output:

```text
Observation shape: (12,)
Action space: Box(-1.0, 1.0, (2,), float32)
Environment validation completed.
```

### 5.4. Run a Short Training Experiment

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 1024 \
    --run-name smoke_test
```
This test verifies that:

- RGB-D images can be rendered during training.
- Visual observations are generated correctly.
- PPO can interact with the environment.
- Evaluation and checkpoint saving work.

### 5.5. Train the Visual Navigation Policy

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/train_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --timesteps 204800 \
    --seed 0 \
    --run-name ppo
```

| Parameter | Value |
| --- | --- |
| Algorithm | PPO |
| Policy | MlpPolicy |
| Observation dimensions | 12 |
| Action dimensions | 2 |
| Learning rate | 0.0003 |
| Rollout length | 512 |
| Batch size | 64 |
| Network architecture | [64, 64] |
| Training targets | 96 |
| Validation targets | 24 |
| Test targets | 32 |
| Initial training budget | 204,800 timesteps |

Unlike an end-to-end CNN-based policy, this implementation receives processed visual features instead of complete images.

Rendering RGB and depth images at each navigation step may make training slower than in Tutorial 05.

### 5.6. Monitor Training

Open another terminal:

```bash
cd ~/RL_HRI
```

```bash
uv run --with tensorboard tensorboard \
    --logdir reinforcement_learning/python_rl/runs/visual_navigation \
    --host 127.0.0.1 \
    --port 6006
```
Open:

```text
http://localhost:6006
```
Monitor:

| Metric | Desired Evolution |
| --- | --- |
| Mean episode reward | Increase |
| Success rate | Increase |
| Blocked-path success rate | Increase |
| Collision rate | Decrease |
| Fall rate | Decrease |
| Mean final distance | Decrease |

The visual navigation task is more difficult than the previous obstacle avoidance task.

The target may be outside the camera's field of view or temporarily occluded by an obstacle. A feedforward policy with limited temporal information may therefore require additional training or architectural improvements.

---

## 6. Visualize and Evaluate the Learned Policy

### 6.1. Evaluation protocol

Compare navigation with different sources of information:

| Controller | Policy Input |
| --- | --- |
| Target Reaching PPO | Ground-truth target information |
| Obstacle Avoidance PPO | Ground-truth target and obstacle information |
| Visual Navigation PPO | Camera-derived information |

All controllers will use the same visual MuJoCo scene, test targets, episode limits and locomotion policy.

The two previous policies provide useful references for understanding how perception limitations affect navigation.

### 6.2. Create the Evaluation Script

Create:

```bash
touch "$RL_DIR/evaluate_visual_navigation.py"
```
Add:

```python
import argparse
import json

from pathlib import Path

import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from train_visual_navigation import (
    create_env,
    save_camera_preview,
)

from train_obstacle_avoidance import (
    create_env as create_obstacle_env,
)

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
        "--obstacle-policy",
        default=None,
    )

    parser.add_argument(
        "--target-policy",
        default=None,
    )

    parser.add_argument(
        "--run-dir",
        default="results/visual_navigation",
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

    visual_env = create_env(
        args.scene,

        args.motor_policy,

        render_mode=(
            "human" if args.render else None
        ),
    )

    obstacle_env = None

    try:

        targets = make_targets(
            visual_env.env,
            seed=300,
            n_targets=32,
        )

        visual_model = PPO.load(
            args.model,
            device="cpu",
        )

        output_dir = Path(args.run_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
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
                env=visual_env,
                model=visual_model,
                target=target,
                blocked=blocked,
                seed=1000 + index,
                render=True,
            )

            print(result)

            save_camera_preview(
                visual_env,

                output_dir
                / "final_camera_frame.png",
            )

            return

        controllers = [
            (
                "Visual Navigation PPO",
                visual_env,
                visual_model,
            ),
        ]

        if args.obstacle_policy or args.target_policy:

            obstacle_env = create_obstacle_env(
                args.scene,
                args.motor_policy,
            )

        if args.obstacle_policy:

            controllers.append((
                "Obstacle Avoidance PPO",

                obstacle_env,

                PPO.load(
                    args.obstacle_policy,
                    device="cpu",
                ),
            ))

        if args.target_policy:

            controllers.append((
                "Target Reaching PPO",

                obstacle_env,

                PPO.load(
                    args.target_policy,
                    device="cpu",
                ),
            ))

        summaries = {}

        for name, env, model in controllers:

            results = evaluate_controller(
                env,
                model,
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

        metrics = [
            ("success_rate", "Success Rate"),

            ("collision_rate", "Collision Rate"),

            (
                "blocked_success_rate",
                "Blocked-path Success",
            ),
        ]

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(13, 5),
        )

        names = list(summaries.keys())

        for ax, (metric, title) in zip(
            axes,
            metrics,
        ):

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
                labelrotation=25,
            )

        fig.tight_layout()

        fig.savefig(
            output_dir
            / "visual_navigation_comparison.png",

            dpi=200,
        )

        plt.close(fig)

    finally:

        visual_env.close()

        if obstacle_env is not None:

            obstacle_env.close()


if __name__ == "__main__":

    main()
```

### 6.3. Locate the Trained Policies

Define the new visual navigation policy:

```bash
export VISUAL_POLICY="$RL_DIR/runs/visual_navigation/ppo/seed_0/best_model.zip"
```
Locate the previous policies:

```bash
find "$RL_DIR/runs" -name "best_model.zip"
```
For example:

```bash
export OBSTACLE_POLICY="$RL_DIR/runs/obstacle_avoidance/ppo/seed_0/best_model.zip"
```

```bash
export TARGET_POLICY="$RL_DIR/runs/target_reaching/ppo/seed_0/best_model.zip"
```
Adjust these paths according to the names of your previous experiments.

### 6.4. Visualize MicroDuck

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$VISUAL_POLICY" \
    --render
```
MicroDuck will attempt to locate the green target while avoiding the magenta obstacles.

Try another scenario:

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$VISUAL_POLICY" \
    --render \
    --scenario 3
```

### 6.5. Run the Experimental Comparison

```bash
run_rl --project "$MICRODUCK_RL" \
    python "$RL_DIR/evaluate_visual_navigation.py" \
    --scene "$VISUAL_SCENE" \
    --motor-policy "$MICRODUCK_POLICY" \
    --model "$VISUAL_POLICY" \
    --obstacle-policy "$OBSTACLE_POLICY" \
    --target-policy "$TARGET_POLICY" \
    --run-dir "$RL_DIR/results/visual_navigation"
```
The script generates:

```text
results/
└── visual_navigation/
    ├── camera_preview.png
    ├── visual_navigation_ppo.csv
    ├── obstacle_avoidance_ppo.csv
    ├── target_reaching_ppo.csv
    ├── summary.json
    └── visual_navigation_comparison.png
```

### 6.6. Analyze the Results

Complete the following table:

| Metric | Target Reaching PPO | Obstacle Avoidance PPO | Visual Navigation PPO |
| --- | --- | --- | --- |
| Success rate (%) | TBD | TBD | TBD |
| Collision rate (%) | TBD | TBD | TBD |
| Fall rate (%) | TBD | TBD | TBD |
| Blocked-path success (%) | TBD | TBD | TBD |
| Mean final distance (m) | TBD | TBD | TBD |
| Successful path length (m) | TBD | TBD | TBD |

The main research question is:

> Can MicroDuck learn to navigate using visually observed targets and obstacles instead of privileged simulation information?

The visual navigation policy is not necessarily expected to outperform the obstacle avoidance policy from Tutorial 05, because the latter has access to more complete information.

Instead, the objective is to determine whether useful navigation behavior can be learned from camera measurements.

---

## 7. Further Experiments

### Experiment 1 - Camera Configuration

Evaluate how camera placement affects navigation performance.

| Configuration | Parameter |
| --- | --- |
| A | Downward pitch: 10° |
| B | Downward pitch: 20° |
| C | Downward pitch: 30° |

Modify the visual scene using `build_visual_Scene.py`.

Rebuild and preview each configuration before training.

### Experiment 2 - Obstacle Perception

Compare different numbers of image regions:

- Three regions: left, centre and right.
- Five regions.
- Seven regions.

Determine whether finer spatial information improves obstacle avoidance.

Changing the number of regions also changes the observation space, so the policy must be retrained.

### Experiment 3 - Partial Observability.

Investigate situations in which:

- The target is outside the camera's field of view.
- An obstacle occludes the target.
- MicroDuck temporarily loses visual contact with the target.

Possible improvements include:

- Stacking observations from several consecutive frames.
- Introducing a target-search behavior.
- Training a recurrent PPO policy.

A more advanced experiment could use `RecurrentPPO` from SB3-Contrib.

### Experiment 4 - End-to-end Visual Reinforcement Learning

Instead of manually extracting observations, train a neural network directly from camera images.

```mermaid
flowchart TD

    A["RGB-D Images"] --> B["CNN Feature Extractor"]

    B --> C["PPO Actor and Critic"]

    C --> D["Velocity Commands"]

    D --> E["MicroDuck Motor Policy"]
```
Possible approaches include:

| Model | Input |
| --- | --- |
| MlpPolicy | Handcrafted visual features |
| CnnPolicy | RGB or encoded RGB-D images |
| MultiInputPolicy | Images and additional robot observations |
| RecurrentPPO | Temporal observations |

This experiment requires modifying the observation space and policy architecture.

### Experiment 5 - Environmental Randomization

Introduce changes in:

- Object colours.
- Lighting conditions.
- Obstacle positions.
- Camera noise.
- Camera orientation.
- Target appearance.

The current colour-based approach is intentionally simple and may not generalize to objects with unfamiliar colours.

### Experiment 6 - Object Detection with YOLO

Replace the colour-based perception module with an object detector.

```mermaid
flowchart TD

    A["MicroDuck RGB Camera"] --> B["YOLO Object Detection"]

    B --> C["Object Bounding Boxes"]

    D["Depth Camera"] --> E["Object Depth Estimation"]

    C --> E

    E --> F["Target and Obstacle Observations"]

    F --> G["PPO Navigation Policy"]

    G --> H["MicroDuck Motor Policy"]
```
YOLO could enable MicroDuck to identify different types of objects instead of searching for a single coloured marker.

This would form the basis of more advanced Human-Robot Interaction tasks, such as approaching an object selected by a person.

Object detection alone does not provide grasping or manipulation capabilities.

---

**MicroDuck-RL-HRI** Open Research and Simulation Framework for Human-Robot Interaction.
