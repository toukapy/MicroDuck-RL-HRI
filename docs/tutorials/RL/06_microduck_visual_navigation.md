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

