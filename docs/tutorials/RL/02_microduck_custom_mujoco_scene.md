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




