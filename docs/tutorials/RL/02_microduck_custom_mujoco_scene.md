# Tutorial 02 - MicroDuck Custom MuJoCo Scenes

## Table of Contents

- [1. Overview](#1-overview)
- [2. Explore the MicroDuck Model](#2-explore-the-microduck-model)
- [3. Create Custom MuJoCo Scenes](#3-create-custom-mujoco-scenes)
- [4. Visualize and Control MicroDuck](#4-visualize-and-control-microduck)
- [5. Access and Modify the Environment from Python](#5-access-and-modify-the-environment-from-python)
- [6. Prepare the Environment for Reinforcement Learning](#6-prepare-the-environment-for-reinforcement-learning)

---

## 1. Overview

This tutorial explains how to create custom MuJoCo environments using the existing MicroDuck robot model.

Instead of modifying the robot itself, we will extend its simulation scene by introducing:

- Navigation targets
- Physical obstacles.
- Configurable object positions.
- Additional cameras.
- Environment boundaries.
- Collision detection.

These environments will subsequently be used to develop reinforcement learning applications such as target reaching, obstacle avoidance and autonomous navigation.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/custom_scene.png"
         alt="MicroDuck in a custom MuJoCo environment"
         width="800">
</p>

<p align="center">
    <i>MicroDuck navigating an environment containing obstacles
    and a target.</i>
</p>

### Simulation Architecture

```mermaid
flowchart TD

    A["<b>MicroDuck Robot Model</b><br/>Joints · Actuators · Sensors"]

    B["<b>Custom Environment</b><br/>Targets · Obstacles · Cameras"]

    C["<b>MuJoCo Scene</b><br/>MJCF"]

    D["<b>Motor Policy</b><br/>ONNX"]

    E["<b>MuJoCo Simulation</b>"]

    F["<b>Environment Information</b><br/>Positions · Contacts · Distances"]

    G["<b>Future Gymnasium Environment</b>"]

    A --> C
    B --> C
    C --> E
    D -->|Motor actions| E
    E -->|Robot observations| D
    E --> F
    F --> G

    classDef robot fill:#263238,color:#ffffff,stroke:#607d8b
    classDef environment fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef policy fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc

    class A robot
    class B,C,E,F environment
    class D policy
    class G learning
```

> [!IMPORTANT]
> The robot's motor policy remains unchanged throughout this tutorial.
>
> We are modifying the environment, not the robot's observation space, actuator configuration or joint structure.
>
> The existing locomotion policy does not automatically learn to avoid obstacles simply because obstacles are added.

---

## 2. Explore the MicroDuck Model

### 2.1. Locate the Robot and Scene Files

The MicroDuck MJCF files are located in:

```text
src/mjlab_microduck/robot/microduck/
```
List the available XML files:

```bash
find src/mjlab_microduck/robot/microduck \
    -maxdepth 1 \
    -name "*.xml"
```
The available files depend on the repository revision.

Recent versions contain files such as:

```text
microduck/
├── assets/
├── robot_groundcontact.xml
├── robot_allcollisions.xml
├── scene.xml
├── scene_allcollisions.xml
└── ...
```
Additional scenes may contain balls, ramps or other environment configuratios.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/model_files.png"
         alt="MicroDuck MJCF model and scene files"
         width="750">
</p>

<p align="center">
    <i>MicroDuck robot description and simulation files.</i>
</p>

### 2.2. Understand the File Structure

The robot description contains the physical model:

- Robot bodies.
- Articulations.
- Visual and collision geometries.
- Inertial properties.
- Actuators.
- Sensors.

The scene file defines the surrounding environment:

- Floor.
- Lighting.
- Visual materials.
- Initial robot configurations.
- Additional objects.

Inspect the original scene:

```bash
cat src/mjlab_microduck/robot/microduck/scene.xml
```
The scene includes the robot description through an MJCF `include` element.

For example:

```xml
<mujoco model="scene">

    <include file="robot_groundcontact.xml"/>

    <!-- Environment configuration -->

</mujoco>
```

> [!WARNING]
> Do not modify the original robot XML files.
>
> Some MicroDuck model files are automatically generated.
> Changes to these files may also be overwritten when updating the upstream repository.

### 2.3. MJCF Elements Used in This Tutorial

| Element | Purpose |
| :--- | :--- |
| `<mujoco>` | Root of the MJCF model |
| `<include>` | Include an existing XML model |
| `<worldbody>` | Define the physical environment |
| `<body>` | Define an object or articulated body |
| `<geom>` | Define geometry and collision properties |
| `<site>` | Define a reference location |
| `<camera>` | Define a simulated camera |
| `<keyframe>` | Define saved simulation configurations |
| `<freejoint>` | Allow a body to move freely |
| `mocap="true"` | Allow a kinematic body to be repositioned |

MuJoCo uses meters for geometric dimensions.

For boxes, the `size` attribute specifies half-extents.

For example:

```xml
<geom type="box" size="0.10 0.15 0.10"/>
```
This represents a box with dimensions:

```text
0.20 × 0.30 × 0.20 meters
```
For spheres, `size` represents the radius.

For cylinders, the two size values represent the radius and half-height.

---

## 3. Create Custom MuJoCo Scenes

### 3.1. Define the Project Structure

Custom scene generation scripts will be stored inside MicroDuck-RL-HRI rather than the upstream MicroDuck RL repository.

```text
MicroDuck-RL-HRI/
├── external/
│   └── microduck_rl/
├── reinforcement_learning/
│   └── python_rl/
│       ├── controllers/
│       ├── environments/
│       ├── scenes/
│       │   ├── build_scenes.py
│       │   ├── inspect_scene.py
│       │   └── scene_utils.py
│       ├── training/
│       └── evaluation/
└── README.md
```
Create the required directory:

```bash
cd ~/RL_HRI/MicroDuck-HRI

mkdir -p reinforcement_learning/python_rl/scenes
```
The generated MJCF files will be placed next to the original MicroDuck scene.

This preserves the existing relative paths to robot XML files and mesh assets.

```text
external/microduck_rl/
└── src/mjlab_microduck/robot/microduck/
    ├── scene.xml
    ├── scene_hri_target.xml
    ├── scene_hri_obstacles.xml
    └── assets/
```
The generated XML files can be recreated using the version-controlled scene generation script.

### 3.2. Design a Target-Reaching Environment

The first environment contains:

- MicroDuck.
- The original flat floor.
- A green navigation target.
- An overhead camera.

The target will be represented by a non-collidable kinematic body.

This allows MicroDuck to reach the target without physically colliding with it.

The following MJCF elements define the target:

```xml
<body name="hri_target"
      pos="1.5 0 0.025"
      mocap="true">

    <geom name="hri_target_marker"
          type="sphere"
          size="0.025"
          rgba="0.1 0.9 0.2 1"
          contype="0"
          conaffinity="0"/>

    <site name="hri_target_site"
          pos="0 0 0"
          size="0.005"
          rgba="1 1 1 1"/>

</body>
```
The target is initially placed 1.5 meters along the world X axis.

| Property | Value |
| :--- | :--- |
| Initial position | `(1.5, 0.0, 0.025)` |
| Radius | 0.025 m |
| Color | Green |
| Collision enabled | No |
| Repositionable | Yes |

Using a mocap body allows the target to be repositioned through Python without adding new robot joints or changing the dimensions of the robot's generalized coordinates.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/target_reaching.png"
         alt="MicroDuck and a green navigation target"
         width="800">
</p>

<p align="center">
    <i>Initial target-reaching environment.</i>
</p>

### 3.3. Design an Obstacle-Avoidance Environment

The second environment adds three physical obstacles.

| Object | Position XYZ (m) | Type | Full Dimensions |
| :--- | :--- | :--- | :--- |
| Obstacle 1 | `(0.65, 0.0, 0.10)` | Box | 0.20 × 0.30 × 0.20 m |
| Obstacle 2 | `(0.95, -0.55, 0.075)` | Box | 0.30 × 0.20 × 0.15 m |
| Obstacle 3 | `(1.15, 0.55, 0.125)` | Cylinder | Diameter 0.24 m, height 0.25 m |
| Target | `(1.70, 0.20, 0.025)` | Sphere | Diameter 0.05 m |

A physical obstacle can be defined as:

```xml
<body name="hri_obstacle_01"
      pos="0.65 0 0.10">

    <geom name="hri_obstacle_01_geom"
          type="box"
          size="0.10 0.15 0.10"
          rgba="0.7 0.2 0.2 1"
          friction="1.0 0.005 0.0001"
          contype="1"
          conaffinity="1"/>

</body>
```
Unlike the navigation target, the obstacle has collision enabled.

Because the obstacle does not contain a joint, it is fixed in the world.

### 3.4. Collision Configuration

MuJoCo uses the `contype` and `conaffinity` attributes to determine which geometries can collide.

| Geometry | `contype` | `conaffinity` |
| :--- | :---: | :---: |
| Visual-only target | 0 | 0 |
| Physical obstacle | 1 | 1 |

A potential collision is enabled when the relevant bitmasks of two geometries are compatible.

The existing MicroDuck model also contains collision geometries with different masks.

Therefore, the actual collision behavior must be tested with the installed robot model.

> [!NOTE]
> The default MicroDuck model distinguishes between visual, ground-contact and self-collision geometries.
>
> Some robot surfaces may not collide with the new obstacles.
> Do not assume that every visible part of the robot has an equivalent environmental collision geometry.
>
> An all-collisions model may be considered later, but it must first be checked for compatibility with the motor policy.

### 3.5. Implement the Scene Generator

Create the following file inside MicroDuck-RL-HRI:

```text
reinforcement_learning/python_rl/scenes/build_scenes.py
```
Add:

```python
from pathlib import Path
import xml.etree.ElementTree as ET


# Locate the MicroDuck-RL-HRI repository.
ROOT = Path(__file__).resolve().parents[3]

# Locate the upstream MicroDuck RL repository.
MICRODUCK_RL = ROOT / "external" / "microduck_rl"

MODEL_DIR = (
    MICRODUCK_RL
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
)

BASE_SCENE = MODEL_DIR / "scene.xml"


def add_target(worldbody, position):
    """Add a repositionable, non-collidable target."""

    body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "hri_target",
            "pos": position,
            "mocap": "true"
        }
    )

    ET.SubElement(
        body,
        "geom",
        {
            "name": "hri_target_marker",
            "type": "sphere",
            "size": "0.025",
            "rgba": "0.1 0.9 0.2 1",
            "contype": "0",
            "conaffinity": "0"
        }
    )

    ET.SubElement(
        body,
        "site",
        {
            "name": "hri_target_site",
            "pos": "0 0 0",
            "size": "0.005",
            "rgba": "1 1 1 1"
        }
    )


def add_obstacle(
    worldbody,
    name,
    position,
    geometry_type,
    size,
    color
):
    """Add a fixed physical obstacle."""

    body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": name,
            "pos": position
        }
    )

    ET.SubElement(
        body,
        "geom",
        {
            "name": f"{name}_geom",
            "type": geometry_type,
            "size": size,
            "rgba": color,
            "friction": "1.0 0.005 0.0001",
            "contype": "1",
            "conaffinity": "1"
        }
    )


def add_camera(worldbody):
    """Add a fixed overhead camera."""

    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "hri_overhead_camera",
            "mode": "fixed",
            "pos": "0.8 0 3.5",
            "xyaxes": "1 0 0 0 1 0",
            "fovy": "50"
        }
    )


def build_scene(output_name, with_obstacles=False):

    if not BASE_SCENE.is_file():
        raise FileNotFoundError(
            f"Original MicroDuck scene not found: {BASE_SCENE}"
        )

    # Always start from the original scene.
    tree = ET.parse(BASE_SCENE)

    root = tree.getroot()

    worldbody = root.find("worldbody")

    if worldbody is None:
        raise RuntimeError(
            "The original scene has no worldbody element."
        )

    root.set(
        "model",
        output_name.removesuffix(".xml")
    )

    if with_obstacles:

        add_target(
            worldbody,
            position="1.70 0.20 0.025"
        )

        add_obstacle(
            worldbody,
            name="hri_obstacle_01",
            position="0.65 0 0.10",
            geometry_type="box",
            size="0.10 0.15 0.10",
            color="0.7 0.2 0.2 1"
        )

        add_obstacle(
            worldbody,
            name="hri_obstacle_02",
            position="0.95 -0.55 0.075",
            geometry_type="box",
            size="0.15 0.10 0.075",
            color="0.2 0.3 0.8 1"
        )

        add_obstacle(
            worldbody,
            name="hri_obstacle_03",
            position="1.15 0.55 0.125",
            geometry_type="cylinder",
            size="0.12 0.125",
            color="0.8 0.6 0.2 1"
        )

    else:

        add_target(
            worldbody,
            position="1.5 0 0.025"
        )

    add_camera(worldbody)

    # Keep the generated scene next to the original XML
    # so relative include and mesh paths remain valid.
    output_path = MODEL_DIR / output_name

    ET.indent(tree, space="    ")

    tree.write(
        output_path,
        encoding="utf-8",
        xml_declaration=True
    )

    print(f"[OK] Generated: {output_path}")

    return output_path


def main():

    build_scene(
        "scene_hri_target.xml",
        with_obstacles=False
    )

    build_scene(
        "scene_hri_obstacles.xml",
        with_obstacles=True
    )

    print("\nCustom MicroDuck scenes generated.")


if __name__ == "__main__":
    main()
```

### 3.6. Generate the Scenes

From the MicroDuck-RL-HRI repository root:

```bash
python3 reinforcement_learning/python_rl/scenes/build_scenes.py
```
Expected output:

```text
[OK] Generated: .../scene_hri_target.xml
[OK] Generated: .../scene_hri_obstacles.xml

Custom MicroDuck scenes generated.
```
Verify the generated files:

```bash
cd external/microduck_rl
```

```bash
ls -lh src/mjlab_microduck/robot/microduck/scene_hri_*.xml
```
The generated files can be inspected with:

```bash
cat src/mjlab_microduck/robot/microduck/scene_hri_obstacles.xml
```

> [!IMPORTANT]
> Modify `build_scenes.py` when introducing new environment configurations.
>
> Running the generator again replaces the generated scenes, but does not modify the original `scene.xml`.

---

## 4. Visualize and Control MicroDuck

### 4.1. Verify the Mode Dimensions

Before executing a learned policy, verify that introducing objects has not changed the robot's joint or actuator layout.

Create:

```text
reinforcement_learning/python_rl/scenes/inspect_scene.py
```
Add:

```python
from pathlib import Path

import mujoco


ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    ROOT
    / "external"
    / "microduck_rl"
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
)


def get_names(model, object_type, count):

    return [
        mujoco.mj_id2name(model, object_type, i)
        for i in range(count)
    ]


def inspect_model(path):

    model = mujoco.MjModel.from_xml_path(str(path))

    print(f"\nScene: {path.name}")
    print(f"Position dimensions: {model.nq}")
    print(f"Velocity dimensions: {model.nv}")
    print(f"Actuators: {model.nu}")
    print(f"Joints: {model.njnt}")
    print(f"Bodies: {model.nbody}")
    print(f"Geometries: {model.ngeom}")
    print(f"Sensors: {model.nsensor}")
    print(f"Cameras: {model.ncam}")
    print(f"Mocap bodies: {model.nmocap}")

    return model


def check_compatibility(original, custom):

    assert original.nq == custom.nq, \
        "Position dimensions changed."

    assert original.nv == custom.nv, \
        "Velocity dimensions changed."

    assert original.nu == custom.nu, \
        "Actuator dimensions changed."

    assert original.njnt == custom.njnt, \
        "Joint count changed."

    assert original.nsensordata == custom.nsensordata, \
        "Sensor data dimensions changed."

    joint_names_original = get_names(
        original,
        mujoco.mjtObj.mjOBJ_JOINT,
        original.njnt
    )

    joint_names_custom = get_names(
        custom,
        mujoco.mjtObj.mjOBJ_JOINT,
        custom.njnt
    )

    assert joint_names_original == joint_names_custom, \
        "Joint order changed."

    actuator_names_original = get_names(
        original,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        original.nu
    )

    actuator_names_custom = get_names(
        custom,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        custom.nu
    )

    assert actuator_names_original == actuator_names_custom, \
        "Actuator order changed."

    assert original.opt.timestep == custom.opt.timestep, \
        "Physics timestep changed."

    print("[OK] Basic robot model compatibility verified.")


def main():

    original = inspect_model(
        MODEL_DIR / "scene.xml"
    )

    for filename in [
        "scene_hri_target.xml",
        "scene_hri_obstacles.xml"
    ]:

        custom = inspect_model(
            MODEL_DIR / filename
        )

        check_compatibility(
            original,
            custom
        )


if __name__ == "__main__":
    main()
```
Execute the script using the MicroDuck RL Python environment:

```bash
cd ~/RL_HRI/MicroDuck-HRI/external/microduck_rl
```

```bash
uv run python \
    ../../reinforcement_learning/python_rl/scenes/inspect_scene.py
```
The following values should remain unchanged:

| Property | Original vs Custom Scene |
| :--- | :--- |
| `nq` | Same |
| `nv` | Same |
| `nu` | Same |
| Number of robot joints | Same |
| Joint ordering | Same |
| Actuator ordering | Same |
| Sensor data dimensions | Same |
| Physics timestep | Same |

The following values may increase:

- Number of bodies.
- Number of geometries.
- Number of cameras.
- Number of mocap bodies.

> [!NOTE]
> These checks verify basic structural compatibility.
> They do not prove that the motor policy will behave
> correctly in the modified environment.
>
> Actual inference must also be tested.

### 4.2. Select a Locomotion Policy

Use a compatible pretrained policy downloaded in Tutorial 01:

```bash
POLICY="pretrained_policies/velstand.onnx"
```
Alternatively, use your own trained policy:

```bash
POLICY="exported_policies/microduck_walking.onnx"
```
Verify that the selected file exists:

```bash
ls -lh "$POLICY"
```
All subsequent examples assume a compatible unified-command policy that uses the `--new-cmd-obs` argument.

For older policies, follow the observation-layout instructions described in Tutorial 01.

### 4.3. Execute the Target-Reaching Scene

Define the model directory:

```bash
SCENE_DIR="src/mjlab_microduck/robot/microduck"
```
Execute:

```bash
uv run scripts/infer_policy.py \
    --scene "$SCENE_DIR/scene_hri_target.xml" \
    --walking "$POLICY" \
    --new-cmd-obs \
    --lin-vel-x 0.0
```
MicroDuck should appear inside MuJoCo with the green navigation target.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/target_inference.png"
         alt="MicroDuck executing a policy in the target-reaching scene"
         width="800">
</p>

<p align="center">
    <i>Motor policy inference in the custom target-reaching scene.</i>
</p>

Use the keyboard controls introduced in Tutorial 01 to move towards the target.

The current upstream inference implementation captures movement commands from the terminal.

### 4.4. Execute the Obstacle-Avoidance Scene

Stop the previous simulation.

Execute:

```bash
uv run scripts/infer_policy.py \
    --scene "$SCENE_DIR/scene_hri_obstacles.xml" \
    --walking "$POLICY" \
    --new-cmd-obs \
    --lin-vel-x 0.0
```
MicroDuck should appear together with the target and three obstacles.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/obstacle_inference.png"
         alt="MicroDuck surrounded by physical obstacles in MuJoCo"
         width="850">
</p>

<p align="center">
    <i>MicroDuck executing a locomotion policy in the
    obstacle-avoidance environment.</i>
</p>

Manually control the robot and attempt to:

1. Walk towards the target
2. Rotate around an obstacle
3. Approach an obstacle slowly
4. Observe physical contacts
5. Reach the target without falling

### 4.5. Verify the Camera

The generated scenes contain a fixed overhead camera called:

```text
hri_overhead_camera
```
Select it from the available cameras in the MuJoCo viewer.

The overhead camera is useful for:

- Recording navigation trajectories.
- Visualizing obstacle positions.
- Evaluating target-reaching behavior.
- Generating experimental figures.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/overhead_camera.png"
         alt="Overhead view of the MicroDuck navigation environment"
         width="800">
</p>

<p align="center">
    <i>Overhead camera showing the robot, obstacles and target.</i>
</p>

> [!IMPORTANT]
> The pretrained motor policy controls locomotion.
>
> It does not currently receive the target position or
> obstacle information as task observations.
>
> Autonomous navigation will be implemented in the
> following reinforcement learning tutorials.

---

## 5. Access and Modify the Environment from Python

MuJoCo exposes the compiled simulation model through `MjModel` and the current simulation state through `MjData`.

We will use these interfaces to retrieve environment information and modify the target position.

### 5.1. Create Environment Utility Functions

Create:

```text
reinforcement_learning/python_rl/scenes/scene_utils.py
```
Add:

```python
import mujoco
import numpy as np


ROBOT_BODY = "trunk_base"

TARGET_BODY = "hri_target"

OBSTACLE_GEOMS = (
    "hri_obstacle_01_geom",
    "hri_obstacle_02_geom",
    "hri_obstacle_03_geom"
)


def get_object_id(model, object_type, name):
    """Retrieve a MuJoCo object ID by name."""

    object_id = mujoco.mj_name2id(
        model,
        object_type,
        name
    )

    if object_id < 0:
        raise ValueError(
            f"MuJoCo object not found: {name}"
        )

    return object_id


def get_robot_position(model, data):
    """Return the robot trunk position in world coordinates."""

    body_id = get_object_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        ROBOT_BODY
    )

    return data.xpos[body_id].copy()


def get_target_position(model, data):
    """Return the navigation target position."""

    body_id = get_object_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        TARGET_BODY
    )

    return data.xpos[body_id].copy()


def get_target_distance(model, data):
    """Calculate horizontal distance to the target."""

    robot = get_robot_position(model, data)

    target = get_target_position(model, data)

    return float(
        np.linalg.norm(
            target[:2] - robot[:2]
        )
    )


def get_relative_target(model, data):
    """Express the target position in the robot body frame."""

    body_id = get_object_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        ROBOT_BODY
    )

    robot_position = data.xpos[body_id]

    robot_rotation = data.xmat[body_id].reshape(3, 3)

    target_position = get_target_position(
        model,
        data
    )

    relative_world = (
        target_position - robot_position
    )

    relative_robot = (
        robot_rotation.T @ relative_world
    )

    return relative_robot


def get_target_heading(model, data):
    """Calculate horizontal heading error in radians."""

    body_id = get_object_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        ROBOT_BODY
    )

    rotation = data.xmat[body_id].reshape(3, 3)

    robot_yaw = np.arctan2(
        rotation[1, 0],
        rotation[0, 0]
    )

    displacement = (
        get_target_position(model, data)
        - get_robot_position(model, data)
    )

    target_yaw = np.arctan2(
        displacement[1],
        displacement[0]
    )

    error = target_yaw - robot_yaw

    # Normalize to [-pi, pi].
    return float(
        np.arctan2(
            np.sin(error),
            np.cos(error)
        )
    )


def set_target_position(model, data, x, y, z=0.025):
    """Move the target without modifying robot coordinates."""

    body_id = get_object_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        TARGET_BODY
    )

    mocap_id = model.body_mocapid[body_id]

    if mocap_id < 0:
        raise RuntimeError(
            "The target is not a mocap body."
        )

    data.mocap_pos[mocap_id] = np.array(
        [x, y, z],
        dtype=np.float64
    )

    # Update derived body positions and geometry information.
    mujoco.mj_forward(model, data)
```

### 5.2. Retrieve Robot and Target Positions

Create a temporary test script:

```text
reinforcement_learning/python_rl/scenes/test_scene.py
```
Add:

```python
from pathlib import Path

import mujoco

from scene_utils import (
    get_robot_position,
    get_target_position,
    get_target_distance,
    get_relative_target,
    get_target_heading,
    set_target_position
)


ROOT = Path(__file__).resolve().parents[3]

SCENE = (
    ROOT
    / "external"
    / "microduck_rl"
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
    / "scene_hri_target.xml"
)


model = mujoco.MjModel.from_xml_path(str(SCENE))

data = mujoco.MjData(model)

stand_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "STAND"
)

if stand_id >= 0:
    mujoco.mj_resetDataKeyframe(
        model,
        data,
        stand_id
    )
else:
    mujoco.mj_resetData(model, data)

set_target_position(
    model,
    data,
    x=1.5,
    y=0.0
)

print("Robot position:")
print(get_robot_position(model, data))

print("\nTarget position:")
print(get_target_position(model, data))

print("\nDistance to target:")
print(get_target_distance(model, data))

print("\nTarget position in robot coordinates:")
print(get_relative_target(model, data))

print("\nHeading error in radians:")
print(get_target_heading(model, data))
```
Execute from the MicroDuck RL repository:

```bash
uv run python ../../reinforcement_learning/python_rl/scenes/test_scene.py
```
Example output:

```text
Robot position:
[0.   0.   0.12]

Target position:
[1.5   0.    0.025]

Distance to target:
1.5

Target position in robot coordinates:
[ 1.5    0.    -0.095]

Heading error in radians:
0.0
```
The exact values depend on the robot's initial pose.

### 5.3. World and Robot Coordinates

The target position is initially expressed in the MuJoCo world coordinate system.

For navigation, the target should normally be expressed relative to the robot.

```mermaid
flowchart TD

    A["Target position in world coordinates"]

    B["Robot position and orientation"]

    C["Coordinate transformation"]

    D["Relative target position"]

    E["Distance and heading error"]

    A --> C
    B --> C
    C --> D
    D --> E
```
The relative target position is calculated as:

$$
p_{relative} =
R_{robot}^{T}
\left(p_{target} - p_{robot}\right)
$$

Where: 

- $p_{target}$ is the target position.
- $p_{robot}$ is the robot position.
- $R_{robot}$ is the robot orientation matrix.

This information will subsequently be included in the
observation space of the reinforcement learning agent.

> [!NOTE]
> The relative XYZ position uses the full robot body frame.
>
> For horizontal navigation, heading error is calculated
> separately using the projected forward direction.

### 5.4. Randomize the Target Position

The target must appear in different positions during reinforcement learning.

For the obstacle-free scene, a simple approach is to sample random target coordinates.

Add the following function to `scene_utils.py`:

```python
def randomize_target(
    model,
    data,
    rng,
    arena_limit=1.8,
    min_distance=0.5
):
    """Sample a navigation target in the obstacle-free arena."""

    robot = get_robot_position(model, data)

    for _ in range(1000):

        x = rng.uniform(
            -arena_limit,
            arena_limit
        )

        y = rng.uniform(
            -arena_limit,
            arena_limit
        )

        distance = np.linalg.norm(
            np.array([x, y]) - robot[:2]
        )

        if distance >= min_distance:

            set_target_position(
                model,
                data,
                x,
                y
            )

            return np.array(
                [x, y],
                dtype=np.float64
            )

    raise RuntimeError(
        "Unable to sample a valid target."
    )
```
Using a NumPy random generator allows experiments to be reproduced using a fixed seed.

Example:

```python
import numpy as np

from scene_utils import randomize_target

rng = np.random.default_rng(seed=42)

position = randomize_target(
    model,
    data,
    rng
)

print("New target:", position)
```

> [!IMPORTANT]
> This sampling function is intended for the obstacle-free scene.
>
> In the obstacle-avoidance environment, targets must also
> be checked against obstacle geometry and navigable space.
>
> A target should not be placed inside an obstacle or in
> an unreachable location.

### 5.5. Visualize Randomized Targets

Create:

```text
reinforcement_learning/python_rl/scenes/preview_targets.py
```
Add:

```python
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from scene_utils import randomize_target


ROOT = Path(__file__).resolve().parents[3]

SCENE = (
    ROOT
    / "external"
    / "microduck_rl"
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
    / "scene_hri_target.xml"
)


model = mujoco.MjModel.from_xml_path(str(SCENE))

data = mujoco.MjData(model)

stand_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "STAND"
)

if stand_id >= 0:

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        stand_id
    )

mujoco.mj_forward(model, data)

rng = np.random.default_rng(seed=42)

last_update = time.monotonic() - 3.0


with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        now = time.monotonic()

        if now - last_update >= 3.0:

            with viewer.lock():

                position = randomize_target(
                    model,
                    data,
                    rng
                )

            print("Target:", position)

            last_update = now

        viewer.sync()

        time.sleep(0.02)
```
Execute:

```bash
uv run python ../../reinforcement_learning/python_rl/scenes/preview_targets.py
```
The green target should chenge position every three seconds.

<p align="center">
    <img src="../../images/tutorials/rl/02_custom_scenes/random_targets.png"
         alt="Different randomized target locations around MicroDuck"
         width="800">
</p>

<p align="center">
    <i>Random target positions generated using a reproducible seed.</i>
</p>

> [!NOTE]
> This script only visualizes environment states.
>
> It intentionally does not advance physics or execute
> the MicroDuck motor policy.
>
> The objective is to verify scene manipulation independently
> of motor control.

### 5.6. Detect Collisions with Obstacles

MuJoCo provides information about physical contacts through:

```python
data.ncon
data.contact
```
The navigation agent must distinguish between:

- Normal foot-ground contacts.
- Robot self-collision
- Robot-obstacle collisions.

Only the third category will be used as the obstacle collision signal in our initial navigation task.  

Add the following functions to `scene_utils.py`:

```python
def get_robot_geom_ids(model):
    """Find geometries belonging to the robot subtree."""

    trunk_id = get_object_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        ROBOT_BODY
    )

    robot_body_ids = set()

    for body_id in range(1, model.nbody):

        current = body_id

        while current != 0:

            if current == trunk_id:

                robot_body_ids.add(body_id)

                break

            current = int(
                model.body_parentid[current]
            )

    return {
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id])
        in robot_body_ids
    }


def get_obstacle_geom_ids(model):
    """Find available obstacle geometries."""

    obstacle_ids = set()

    for name in OBSTACLE_GEOMS:

        geom_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            name
        )

        if geom_id >= 0:
            obstacle_ids.add(geom_id)

    return obstacle_ids


def detect_obstacle_contacts(
    data,
    robot_geom_ids,
    obstacle_geom_ids
):
    """Return active robot-obstacle contact pairs."""

    collisions = set()

    for i in range(data.ncon):

        contact = data.contact[i]

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        # Ignore separated or inactive contact pairs.
        if contact.dist > 0.0:
            continue

        if contact.efc_address < 0:
            continue

        if (
            geom1 in robot_geom_ids
            and geom2 in obstacle_geom_ids
        ):

            collisions.add(
                (geom1, geom2)
            )

        elif (
            geom2 in robot_geom_ids
            and geom1 in obstacle_geom_ids
        ):

            collisions.add(
                (geom2, geom1)
            )

    return collisions
```
The geometry IDs should be cached when the simulation model is loaded.

Example:

```python
robot_geoms = get_robot_geom_ids(model)

obstacle_geoms = get_obstacle_geom_ids(model)
```
During the simulation, after updating the physics:

```python
collisions = detect_obstacle_contacts(
    data,
    robot_geoms,
    obstacle_geoms
)

if collisions:
    print("Robot-obstacle contact detected.")
```
This contact signal will later be used to calculate collision penalties.

> [!NOTE]
> A continuous collision can persist for several physics steps.
>
> Do not interpret every contact point or every physics step with a contact as a separate collision event.
>
> For evaluation, define whether you are counting episodes with collisions, collision durations or new collision events.

### 5.7. Define Environment Boundaries

The original MuJoCo scene contains an effectively unbounded floor.

For reinforcement learning, we will introduce virtual boundaries rather than physical walls.

Add:

```python
def is_out_of_bounds(
    model,
    data,
    arena_limit=2.0
):

    position = get_robot_position(
        model,
        data
    )

    return bool(
        abs(position[0]) > arena_limit
        or abs(position[1]) > arena_limit
    )
```
The initial task region is:

```text
X: [-2.0, 2.0] meters
Y: [-2.0, 2.0] meters
```
This gives a virtual arena of 4 x 4 meters.

An episode will eventually terminate when MicroDuck leaves this region.

The boundaries are logical condition; they do not physically stop the robot.

---

## 6. Prepare the Environment for Reinforcement Learning

### 6.1. Define the Environment State

The custom scene now provides information that can be used to construct a high-level reinforcement learning environment.

| Observation | Source |
| :--- | :--- |
| Robot position | `data.xpos` |
| Robot orientation | `data.xmat` |
| Target position | Target mocap body |
| Target distance | Euclidean horizontal distance |
| Target heading | Relative horizontal heading |
| Obstacle contacts | `data.contact` |
| Environment boundary | Robot world position |

This information represents privileged simulator state.

It is useful for initial experiments, but it does not necessarily correspond to information available on the physical robot.

Future tutorials will introduce visual observations and simulated distance sensors.

### 6.2. Define the Initial Observation Space

For target reaching, a possible observation vector is:

```python
observation = [
    relative_target_x,
    relative_target_y,
    distance_to_target,
    np.sin(heading_error),
    np.cos(heading_error)
]
```
This produces a five-dimensional observation vector.

For obstacle avoidance, additional observations will be required:

```python
observation = [
    relative_target_x,
    relative_target_y,
    distance_to_target,
    np.sin(heading_error),
    np.cos(heading_error),
    obstacle_distance_1,
    obstacle_distance_2,
    obstacle_distance_3
]
```
The obstacle distances are proposed future observations.

They have not yet been implemented in this tutorial.

> [!IMPORTANT]
> Collision detection alone is insufficient for effective obstacle avoidance.
>
> The agent should also receive information about obstacles before a collision occurs.
>
> This could be obtained through MuJoCo ray casting, simulated range sensors or depth images.

### 6.3. Define the High-Level Action Space

The high-level agent will produce two continuous actions:

```text
action = [forward_velocity, angular_velocity]
```
The actions will be normalized between -1 and 1.

For example:

```python
vx = action[0] * 0.20

wz = action[1] * 0.50
```
These are initial experimental velocity limits.

The actual limits must be compatible with the pretrained motor policy.

The commands will be passed to the existing MicroDuck motor controller.

```mermaid
flowchart TD

    A["High-level PPO agent"]

    B["Normalized action"]

    C["Velocity command"]

    D["Frozen MicroDuck motor policy"]

    E["Joint-level actions"]

    F["MuJoCo physics"]

    G["New robot and environment state"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> A
```
No direct joint-level learning is required for the initial navigation task.

### 6.4. Define Target-Reaching Success

An episode can be considered successful when the robot reaches a configurable distance from the target.

```python
def has_reached_target(
    model,
    data,
    success_radius=0.12
):

    distance = get_target_distance(
        model,
        data
    )

    return distance <= success_radius
```
The initial success radius is 0.12 meters.

This value should be adjusted according to the physical dimensions of MicroDuck and the task requirements.

Reaching the navigation target does not imply physical contact or object grasping.

### 6.5. Proposed Reward Function

The target-reaching reward will primarily depend on progress towards the target.

$$
r_{progress} = d_{previous} - d_{current}
$$

The complete obstacle-avoidance reward could be:

$$
r_t =
w_p r_{progress}
+ w_s r_{success}
- w_c r_{collision}
- w_f r_{fall}
- w_t
$$

Example initial configuration:

| Component | Initial Reward |
| :--- | :---: |
| Distance reduction | `2.0 * progress` |
| Target reached | `+5.0` |
| Obstacle collision | `-1.0` |
| Robot falls | `-5.0` |
| Each agent decision | `-0.01` |

These values are initial design proposals.

They will be evaluated and adjusted in the corresponding reinforcement learning tutorials.

The fall-detection condition must still be implemented and validated.

### 6.6. Environment Reset

A complete reinforcement learning environment requires a reproducible reset procedure.

The physical simulation can be reset using:

```python
mujoco.mj_resetDataKeyframe(
    model,
    data,
    stand_id
)
```
Or, when no compatible keyframe exists:

```python
mujoco.mj_resetData(model, data)
```
The target can then be repositioned:

```python
randomize_target(
    model,
    data,
    rng
)
```
Finally, update the simulation state:

```python
mujoco.mj_forward(
    model,
    data
)
```
However, resetting MuJoCo alone is not sufficient when using a pretrained motor controller.

The complete reset must also handle:

- Motor policy observation history.
- Previous motor actions.
- Actuator controller state.
- BAM command delay buffers.
- Recurrent network state, if applicable.
- High-level action commands.
- Episode counters.
- Reward accumulation.
- Contact and termination information.

These components will be incorporated into the `MicroDuckEnv` class in Tutorial 03.

### 6.7. Proposed Environment Progression

The difficulty of the environment will increase gradually.

```mermaid
flowchart TD

    A["<b>Level 1</b><br/>Fixed target"]

    B["<b>Level 2</b><br/>Random target positions"]

    C["<b>Level 3</b><br/>Fixed obstacles"]

    D["<b>Level 4</b><br/>Random obstacle configurations"]

    E["<b>Level 5</b><br/>Visual observations"]

    F["<b>Level 6</b><br/>Interactive HRI tasks"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    classDef basic fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef navigation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef advanced fill:#6b21a8,color:#ffffff,stroke:#c084fc

    class A,B basic
    class C,D navigation
    class E,F advanced
```
Once target reaching works, obstacle avoidance will be introduced.

### 6.8. Extension: Physical Objects

Future environments may require movable objects such as:

- Footballs.
- Toys.
- Cubes.
- Objects to be approached or manipulated.

Unlike the navigation marker, a physically movable object requires dynamic properties and a joint.

For example, the following MJCF fragment defines a movable ball:

```xml
<body name="hri_ball" pos="0.8 0.3 0.035">

    <freejoint name="hri_ball_joint"/>

    <geom name="hri_ball_geom"
          type="sphere"
          size="0.035"
          mass="0.020"
          rgba="1 0.3 0.1 1"
          contype="1"
          conaffinity="1"/>

</body>
```

> [!WARNING]
> Do not insert this fragment into the generated scenes without adapting their initialization code.
>
> A freejoint adds seven position coordinates and six velocity coordinates to the simulation model.
>
> Existing keyframes and inference scripts may require modifications to support these additional coordinates.

If the installed MicroDuck RL repository contains a
compatible `scene_ball.xml`, inspect that implementation
before creating a new dynamic-object scene.

```bash
find src/mjlab_microduck/robot/microduck -name "*ball*.xml"
```

Physical-object manipulation and football environments
will be developed separately.

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.



