
# Step 03 — MicroDuck and MuJoCo Installation

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Simulation Architecture](#2-simulation-architecture)
- [3. Automated Installation (Recommended)](#3-automated-installation-recommended)
- [4. Manual Installation (Alternative)](#4-manual-installation-alternative)
- [5. Verify the Installation](#5-verify-the-installation)
- [6. Available MicroDuck Environments](#6-davailable-microduck-environments)
- [7. Launch the MicroDuck Simulation](#7-launch-the-microduck-simulation)
- [8. Understanding Simulation Agents](#8-understanding-simulation-agents)
- [9. Repository Structure](#9-repository-sructure)
- [10. Development Environment](#10-development-environment)
- [11. Reproducibility and Version Management](#11-reproducibility-and-version-management)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Completion Checklist](#13-completion-checklist)
- [14. References](#14-references)

## 1. Overview

This tutorial explains how to install the MicroDuck robot simulation and its reinfrocement learning infrastructure inside Ubuntu running under Windows Subsystem for Linux 2 (WSL2).

MicroDuck is a small bipedal robotic platform developed by [Pollen Robotics](https://www.pollen-robotics.com/).

Its reinforcement learning repository provides a physics-based simulation environment built on MuJoCo, MuJoCo warp and MJLab.

The **MicroDuck-RL-HRI** framework uses this infrastructure as the foundation for developing, training and evaluating robotic behaviors for Human-Robot Interaction (HRI) and Social Robotics.

The simulation infrastructure will serve as the foundation for:

- Robot locomotion.
- Balance and posture control.
- Motor skill acquisition.
- Reinforcement learning.
- Human-Robot interaction.
- Joint and shared attention.
- Collaborative human-robot games.
- Social behavior generation.
- Hierarchical reinforcement learning.
- Simulation-to-reality transfer.

### Installation Methods

MicroDuck-RL-HRI provides two installation methods:

| Method | Description | Recommended for |
| :--- | :--- | :--- |
| Automated installation | Executes the provided installation script | Most users |
| Manual installation | Installs each component individually | Developers, researchers and troubleshooting |

Both methods aim to produce the same MicroDuck RL environment.

> [!IMPORTANT]
> Choose only one installation method.
>
> If the automated installation completes successfully, skip the manual installation section and proceed directly to Section 5.

> [!NOTE]
> This tutorial focuses on installing and verifying the simulation infrastrcture. Reinforcement learning training will be covered in Step 04.

---

## 2. Simulation Architecture

MicroDuck-RL-HRI uses several interconnected technologies to perform physics-based simulation and reinforcement learning.

### 2.1. Main Components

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

### 2.2. System Architecture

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

### 2.3. MuJoCo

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

### 2.4. MuJoCo Warp

MuJoCo Warp provides a GPU-oriented implementation of MuJoCo physics simulation using NVIDIA Warp.

Its main advantage for reinforcement learning is the ability to execute many simulation environments concurrently.

This allows the learning algorithm to collect experience from multiple simulated robots instead of relying on a single environment.

### 2.5. MJLab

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
- Training configurations.

### 2.6. MicroDuck RL

MicroDuck RL is the official robot-specific reinforcement learning repository developed by Pollen Robotics.

It integrates MicroDuck models and robot-specific learning tasks with MJLab.

The original repository is available at:

[Official MicroDuck RL Repository](https://github.com/pollen-robotics/microduck_rl)

> [!NOTE]
> MicroDuck-RL-HRI builds upon the existing MicroDuck RL infrastructure.
> It does not replace or reimplement the official robot simulation and motor learning framework.

---

## 3. Automated Installation (Recommended)

MicroDuck-RL-HRI provides an automated installation script that configures the MicroDuck RL simulation environment.

The script is available at:

[`scripts/linux/install_microduck_rl.sh`](../../scripts/linux/install_microduck_rl.sh)

### 3.1. Enter de MicroDuck-RL-HRI Repository

The following instructions assume that MicroDuck-RL-HRI was downloaded during Step 01.

Open Ubuntu and navigate to the repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```

If the repository was downloaded to a different directory, navigate to that directory instead.

Verify the current location:

```bash
pwd
```
Verify that the installation script is available:

```bash
ls scripts/linux/install_microduck_rl.sh
```

### 3.2. Execute the Installation Script

From the MicroDuck-RL-HRI repository root, execute:

```bash
bash scripts/linux/install_microduck_rl.sh
```
The script may request your Ubuntu password when installing system dependencies.

> [!NOTE]
> The password will not be displayed while typing.
> This is normal behavior in Linux terminals.

### 3.3. What does the script install?

The automated installation script performs the following operations:

| Step | Operation |
| :---: | :--- |
| 1 | Update the Ubuntu package index |
| 2 | Install essential system dependencies |
| 3 | Install UV if it is not already available |
| 4 | Install Python 3.12 using UV |
| 5 | Create the `external/` directory |
| 6 | Download the official MicroDuck RL repository if necessary |
| 7 | Configure the UV download timeout |
| 8 | Synchronize the MicroDuck RL Python environment |
| 9 | Verify that MuJoCo can be imported |
| 10 | List the registered reinforcement learning environments |

The installation workflow is represented below:

```mermaid
flowchart TD

    A["Start Installation"]

    A --> B["Install System Dependencies"]

    B --> C{"UV Available?"}

    C -->|No| D["Install UV"]
    C -->|Yes| E["Install Python 3.12"]

    D --> E

    E --> F{"MicroDuck RL Exists?"}

    F -->|No| G["Clone Repository"]
    F -->|Yes| H["Use Existing Directory"]

    G --> I["Synchronize Python Dependencies"]
    H --> I

    I --> J["Verify MuJoCo Import"]

    J --> K["List Available Environments"]

    K --> L["Installation Completed"]

    classDef process fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef decision fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef complete fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A,B,D,E,G,H,I,J,K process
    class C,F decision
    class L complete
```

### 3.4. Expected Installation Output

During installation, the terminal may display output similar to:

```text
Installing MicroDuck RL...

Updating package lists...

Installing system dependencies...

Installing Python 3.12...

Cloning into 'microduck_rl'...

Creating virtual environment at: .venv

Resolving dependencies...

Installing packages...

Checking installation...

<installed-mujoco-version>

<list of available reinforcement learning environments>

MicroDuck RL installation completed
```
The exact output depends on the system configuration and the installed upstream repository version.

The installation may download several gigabytes of Python packages, including GPU-accelerated dependencies.

### 3.5. Installation Directory

After installation, the external repository should be located at:

```text
MicroDuck-RL-HRI/external/microduck_rl/
```
The resulting directory structure should resemble:

```text
MicroDuck-HRI/
├── README.md
├── docs/
├── scripts/
│   └── linux/
│       ├── install_microduck_rl.sh
│       ├── install_microduck_ros2.sh
│       ├── install_rosbridge.sh
│       └── check_dependencies.sh
└── external/
    └── microduck_rl/
        ├── .venv/
        ├── docs/
        ├── scripts/
        ├── src/
        ├── tests/
        ├── pyproject.toml
        ├── uv.lock
        └── README.md
```

### 3.6. Verify the Installed Repository

Execute:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_rl
```
Verify the repository:

```bash
git status
```
Verify the Python environment:

```bash
uv run python --version
```
Verify MuJoCo:

```bash
uv run python -c "import mujoco; print(mujoco.__version__)"
```
List available environments:

```bash
source "$HOME/.local/bin/env"
```
Alternatively, close and reopen Ubuntu.

> [!IMPORTANT]
> The automated script verifies that MuJoCo can be imported and that the reinforcement learning environments can be listed.
>
> It does not independently verify PyTorch CUDA computation, NVIDIA Warp initialization or graphical visualization.
> These additional checks are described in Section 5.

### 3.7. Running the Installation Script Again

The script checks whether the `microduck_rl` directory already exists before attempting to clone the repository.

Running it again will normally reuse the existing directory and synchronize its Python dependencies.

However, it does not automatically verify that an existing directory contains a valid or complete Git repository.

If a previous installation was interrupted, inspect the directory before running the script again.

```bash
git -C external/microduck_rl status
```

> [!WARNING]
> The automated installation script is currently under development.
> It has not been independently validated on every supported Windows and Ubuntu configuration.
>
> If installation fails, inspect the error and follow the relevant manual installation or troubleshooting instructions.

If the automated installation completes successfully, continue directly to [Section 5 — Verify the Installation](#5-verify-the-installation).

---

## 4. Manual Installation (Alternative)

This section explains how to reproduce the automated installation process manually.

It is intended for users who:

- Want to understand each installation step.
- Need to troubleshoot an installation problem.
- Already have some of the required components installed.
- Want to customize their development environment.
- Prefer to manage dependencies manually.

### 4.1. Install System Dependencies

Update the Ubuntu package index:

```bash
sudo apt update
```
Install the required system dependencies:

```bash
sudo apt install -y \
  git \
  curl \
  build-essential \
  libgl1 \
  libglfw3 \
  libegl1 \
  mesa-utils
```
These are the same system packages installed by `install_microduck_rl.sh`.

| Package | Purpose |
| :--- | :--- |
| `git` | Download and manage source repositories |
| `curl` | Download installation scripts and external resources |
| `build-essential` | Compile native software dependencies |
| `libgl1` | OpenGL runtime support |
| `libglfw3` | Window creation and graphical context support |
| `libegl1` | EGL 


## 5. Verification

## 6. Expected Output

## 7. Troubleshooting

## 8. References

---

[Next Step: Reinforcement Learning with MJLab →](04_reinforcement_learning.md)
