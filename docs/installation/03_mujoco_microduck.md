
# Step 03 — MicroDuck and MuJoCo Installation

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Simulation Architecture](#2-simulation-architecture)
- [4. Install System Dependencies](#4-install-system-dependencies)
- [5. Install UV](#5-install-uv)
- [6. Configure Python 3.12](#6-configure-python-312)
- [7. Download MicroDuck RL](#7-download-microduck-rl)
- [8. Install MicroDuck RL and MuJoCo](#8-install-microduck-rl-and-mujoco)
- [9. Verify the Installation](#9-verify-the-installation)
- [10. Understand the Repository Structure](#10-understand-the-repository-structure)
- [11. Available MicroDuck Environments](#11-available-microduck-environments)
- [12. Launch the MicroDuck Simulation](#12-launch-the-microduck-simulation)
- [13. Understanding the Simulation Agents](#13-understanding-the-simulation-agents)
- [14. Inspecting the MuJoCo Simulation](#14-inspecting-the-mujoco-simulation)
- [15. Automated Installation](#15-automated-installation)
- [16. Development Environment](#16-development-environment)
- [17. Reproducibility and Version Management](#17-reproducibility-and-version-management)
- [18. Troubleshooting](#18-troubleshooting)
- [19. Completion Checklist](#19-completion-checklist)
- [20. References](#20-references)
- [21. Next Step](#21-next-step)

## 1. Overview

This tutorial explains how to install the MicroDuck robot simulation and its reinfrocement learning infrastructure inside Ubuntu running under Windows Subsystem for Linux 2 (WSL2).

MicroDuck is a small bipedal robotic platform developed by [Pollen Robotics](https://www.pollen-robotics.com/).

Its reinforcement learning repository provides a physics-based simulation environment built on MuJoCo, MuJoCo warp and MJLab.

The **MicroDuck-RL-HRI** framework uses this infrastructure as the foundation for developing, training and evaluating robotic behaviors for Human-Robot Interaction (HRI) and Social Robotics.

At the end of this tutorial, users should be able to:

- Install the official MicroDuck RL repository.
- Configure an isolated Python environment.
- Execute MuJoCo.
- Access GPU acceleration through PyTorch and NVIDIA Warp.
- List the available MicroDuck environments.
- Visualize MicroDuck in simulation.
- Execute zero-action and random-action agents.

> [!IMPORTANT]
> Complete the following tutorials before continuing:
>
> - [Step 01 - Windows and WSL2 Setup](01_windows_wsl2.md)
> - [Step 02 - NVIDIA GPU and CUDA Configuration](02_cuda_setup.md)

> [!NOTE]
> This tutorial focuses on installing and verifying the simulation infrastructure. Training reinforcement learning policies will be covered in Step 04.

---

## 2. Simulation Architecture

MicroDuck-RL-HRI uses several interconnected technologies to perform physics-based simulation and reinforcement learning.

### 3.1. Main Components

| Component | Purpose |
| :--- | :--- |
| MuJoCo | Physics simulation and robot dynamics |
| NVIDIA Warp | GPU-accelerated numerical computation |
| MuJoCo Warp | Parallel GPU physics simulation |
| MJLab | Reinforcement learning environments for robotics |
| MicroDuck RL | Robot-specific models, tasks and configurations |
| PyTorch | Neural network training |
| RSL-RL | Reinforcement learning algorithms |
| PPO | Motor policy optimization |
| BAM | Actuator dynamics modeling |
| ONNX Runtime | Execution of exported neural network policies |
| UV | Python environment and dependency management |

### 3.2. System Architecture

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

    A["<b>MicroDuck RL</b><br/>Robot Models and Tasks"]

    A --> B["<b>MJLab</b><br/>Reinforcement Learning Environments"]

    B --> C["<b>MuJoCo</b><br/>Physics and Robot Dynamics"]
    B --> D["<b>PyTorch / RSL-RL</b><br/>Policy Learning"]

    C --> E["<b>MuJoCo Warp</b><br/>Parallel Physics Simulation"]

    E --> F["<b>NVIDIA Warp</b><br/>GPU Computation"]
    D --> G["<b>PPO</b><br/>Policy Optimization"]

    F --> H["<b>NVIDIA GPU</b><br/>CUDA Acceleration"]
    G --> H

    classDef framework fill:#263238,color:#ffffff,stroke:#607d8b,stroke-width:1.5px
    classDef learning fill:#1e40af,color:#ffffff,stroke:#60a5fa,stroke-width:1.5px
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4,stroke-width:1.5px
    classDef compute fill:#6b21a8,color:#ffffff,stroke:#c084fc,stroke-width:1.5px
    classDef hardware fill:#b45309,color:#ffffff,stroke:#fbbf24,stroke-width:1.5px

    class A framework
    class B,D,G learning
    class C,E simulation
    class F compute
    class H hardware
```

### 3.3. MuJoCo

MuJoCo stands for Multi-Joint dynamics with Contact.

It is a physics engine designed for applications involving articulated bodies, contacts, control and physical interaction.

In MicroDuck-RL-HRI MuJoCo is responsible for:

- Robot rigid-body dynamics.
- Articulated joint simulation.
- Contact and collision detection.
- Gravity and external forces.
- Actuator behavior.
- Sensor simulation.
- Physical interaction with the environment.

### 3.4. MuJoCo Warp

MuJoCo Warp provides a GPU-oriented implementation of MuJoCo physics simulation using NVIDIA Warp.

Its main advantage for reinforcement learning is the ability to execute many simulation environments concurrently.

This allows the learning algorithm to collect experience from multiple simulated robots instead of relying on a single environment.

### 3.5. MJLab

MJLab provides infrastructure for developing robotic reinformcement learning environments using MuJoCo Warp.

It organizes components such as:

- Robot configurations.
- Simulation scenes.
- Observations.
- Actions.
- Reward functions.
- Commands.
- Events.
- Termination conditions.
- Reinforcement learning configurations.

### 3.6. MicroDuck RL

MicroDuck RL 

## 3. Installation

## 4. Configuration

## 5. Verification

## 6. Expected Output

## 7. Troubleshooting

## 8. References

---

[Next Step: Reinforcement Learning with MJLab →](04_reinforcement_learning.md)
