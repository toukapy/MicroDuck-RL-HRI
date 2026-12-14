# Tutorial 03 - MicroDuck Gymnasium Environment

## Table of Contents

- [1. Overview](#1-overview)
- [2. Implement the MicroDuck Motor Controller](#2-implement-the-microduck-motor-controller)
- [3. Implement the Gymnasium Environment](#3-implement-the-gymnasium-environment)
- [4. Test the Environment](#4-test-the-environment)
- [5. Run an Initial PPO Training Experiment](#5-run-an-initial-ppo-training-experiment)
- [6. Visualize the Learned Policy](#6-visualize-the-learned-policy)

---

## 1. Overview

This tutorial explains how to integrate the MicroDuck robot with Gymnasium and Stable-Baselines3 using MuJoCo directly.

The objective is to create a reusable reinforcement learning environment that allows MicroDuck to learn high-level behaviors while preserving its existing motor capabilities.

Instead of training a new policy to control individual joints, we will reuse a pretrained locomotion policy and train a second policy responsible for selecting velocity commands.

This approach separates:

- Low-level motor control.
- High-level decision-making.
- Physical simulation.
- Task-specific observations and rewards.

No Godot, ROS 2 or ROSBridge installation is required.

<p align="center">
    <img src="../../images/tutorials/rl/03_gymnasium/microduck_environment.png"
         alt="MicroDuck Gymnasium environment in MuJoCo"
         width="800">
</p>

<p align="center">
    <i>MicroDuck interacting with a target-reaching environment.</i>
</p>

### Hierarchical Reinforcement Learning Architecture

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 400
    padding: 20
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD

    A["<b>Stable-Baselines3</b><br/>PPO Training"]

    B["<b>High-Level Policy</b><br/>Navigation Decisions"]

    C["<b>Gymnasium Environment</b><br/>Observations · Rewards · Terminations"]

    D["<b>MicroDuck Motor Controller</b><br/>Velocity Commands"]

    E["<b>Frozen ONNX Policy</b><br/>Joint-Level Control"]

    F["<b>BAM Actuators</b><br/>Motor Dynamics · Command Delays"]

    G["<b>MuJoCo</b><br/>MicroDuck Physical Simulation"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G

    G -->|Robot and environment state| C
    C -->|Observations and rewards| A

    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef environment fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef motor fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef simulation fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A,B learning
    class C,D environment
    class E,F motor
    class G simulation
```


