# Tutorial 01 - MicroDuck Policy Inference

## Table of Contents

- [1. Overview](#1-overview)
- [2. Visualize a Trained Policy](#2-visualize-a-trained-policy)
- [3. Export a Policy to ONNX](#3-export-a-policy-to-onnx)
- [4. Execute Policies Directly in MuJoCo](#4-execute-policies-directly-in-mujoco)
- [5. Control MicroDuck from Python](#5-control-microduck-from-python)
- [6. Evaluate and Compare Policies](#6-evaluate-and-compare-policies)

---

## 1. Overview

This tutorial explains how to execute reinforcement learning policies using the MicroDuck robot in MuJoCo.

The objective is to reuse existing motor policies before developing new reinforcement learning environments.

By completing this tutorial, students will be able to:

- Visualize policies trained with MJLab.
- Load local training checkpoints.
- Export trained policies to ONNX.
- Download and execute pretrained policies.
- Control MicroDuck using keyboard commands.
- Generate velocity commands programmatically.
- Compare the behavior of different policies.

No Godot, ROS 2 or ROSBridge installation is required.

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/microduck_mujoco.png"
         alt="MicroDuck executing a learned policy in MuJoCo"
         width="750">
</p>

<p align="center">
    <i>MicroDuck executing a locomotion policy inside MuJoCo.</i>
</p>

### Policy Inference Architecture

```mermaid
flowchart TD

    A["<b>PPO Training</b><br/>MJLab · RSL-RL"]

    B["<b>Training Checkpoint</b><br/>model_N.pt"]

    C["<b>MJLab Playback</b><br/>Native Viewer"]

    D["<b>ONNX Export</b><br/>Motor Policy"]

    E["<b>Velocity Commands</b><br/>Keyboard or Python"]

    F["<b>Policy Inference</b><br/>ONNX Runtime"]

    G["<b>MicroDuck</b><br/>MuJoCo Physics"]

    A --> B
    B --> C
    B --> D
    D --> F
    E --> F
    F -->|Motor actions| G
    G -->|Robot observations| F

    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef policy fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef input fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A learning
    class B,D,F policy
    class C,G simulation
    class E input
```
Two different approaches will be used:

| Approach | Policy format | Purpose |
| :--- | :--- | :--- |
| MJLab playback | `.pt` | 

