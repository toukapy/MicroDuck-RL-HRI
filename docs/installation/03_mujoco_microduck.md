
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
| `libegl1` | EGL graphical context support |
| `mesa-utils` | OpenGL diagnostic tools |

The following packages may also be useful if they are not already installed:

```bash
sudo apt install -y \
  ca-certificates \
  libgl1-mesa-dev
```

### 4.2. Install UV

UV is a Python package and project management tool developed by Astral.

It provides functionality for:

- Installing Python interpreters.
- Creating isolated virtual environments.
- Installing Python packages.
- Resolving depenencies.
- Managing dependency lock files.
- Executing project commands.

The MicroDuck RL repository uses UV to manage its Python environment.

Check whether UV is already available:

```bash
uv --version
```
If UV is not installed, execute:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Reload the environment:

```bash
source "$HOME/.local/bin/env"
```
Alternatively, close and reopen Ubuntu.

Verify the installation:

```bash
uv --version
```
Expected output:

```text
uv <version>
```
The exact version depends on the installed UV release.

### 4.3. Install Python 3.12

MicroDuck RL specifies Python 3.12 in its project configuration.

Install Python 3.12 using UV:

```bash
uv python install 3.12
```
Verify the interpreter:

```bash
uv python find 3.12
```
Example output:

```text
/home/username/.local/share/uv/python/.../bin/python3.12
```
The exact installation path may differ.

Check the Ubuntu system Python version:

```bash
python3 --version
```
It is not necessary for the system Python version to match the MicroDuck RL interpreter.

UV manages the project-specific Python version independently.

> [!CAUTION]
> Do not remove or replace the Ubuntu system Python interpreter.
> Operating system utilities may depend on it.

### 4.4. Prepare the External Repository Directory

Naviagte to MicroDuck-RL-HRI:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```
Create the external repository directory:

```bash
mkdir -p external
```

Enter directory:

```bash
cd external
```

### 4.5. Download MicroDuck RL

Clone the official repository:

```bash
git clone https://github.com/pollen-robotics/microduck_rl.git
```
Enter the repository:

```bash
cd microduck_rl
```
Verify its contents:

```bash
ls -la
```
The repository should contain files such as:

```text
README.md
pyproject.toml
uv.lock
src/
scripts/
```
if the repository has already been downloaded, do not clone it again.

Instead, navigate to the existing repository.

### 4.6. Configure the UV Download Timeout

Large GPU-enabled Python dependencies may require additional download time.

Configure the HTTP timeout:

```bash
export UV_HTTP_TIMEOUT=600
```
This is the same timeout used by the automated installation script.

### 4.7. Install MicroDuck RL Dependencies

From the MicroDuck RL repository, execute:

```bash
uv sync --python 3.12
```
This command creates an isolated Python environment and installs the dependencies defined by the project.

The environment is normally created at:

```text
microduck_rl/.venv/
```
The project dependency configuration installs the required simulation, learning and inference libraries.

These include components such as:

- MuJoCo.
- MuJoCo Warp.
- NVIDIA Warp.
- MJLab.
- PyTorch.
- RSL-RL.
- Actuator modeling libraries.
- ONNX Runtime.

The exact dependency versions are determined by the upstream project configuration.

> [!IMPORTANT]
> Do not install arbitrary versions of MuJoCo, PyTorch, NVIDIA Warp or MJLab into this environment.
>
> The dependencies are selected by the official MicroDuck RL repository to maintain compatibility between components.

### 4.8. Optional Locked Dependency Installation

For reproducible research environments, UV can be instructed to use the existing dependecy lock file without updating it:

```bash
uv sync --python 3.12 --locked
```
The `--locked` option checks whether the lock file is consistent with the project configuration.

If the lock file requires changes, the command fails instead of silently modifying it.

> [!NOTE]
> The current MicroDuck-RL-HRI automated installation script uses `uv sync --python 3.12` without the `--locked` option.
>
> Locked installation is provided here as an optional method for users who require stricter dependency reproducibility.

### 4.9. Verify the Python Environment

Execute:

```bash
uv run python --version
```
Expected output:

```text
Python 3.12.x
```
Display the interpreter location:

```bash
uv run python -c "import sys; print(sys.executable)"
```
Example:

```text
/home/username/RL_HRI/MicroDuck-RL-HRI/external/microduck_rl/.venv/bin/python
```

### 4.10. Verify MuJoCo and Registered Environments

Execute:

```bash
uv run python -c "import mujoco; print(mujoco.__version__)"
```
List the available environments:

```bash
uv run list-envs
```
The manual installation is complete if both commands execute successfully.

Continue to Section 5 for additional verification.

---

## 5. Verify the Installation

Regardless of the selected installation method, the following tests should be performed before starting reinforcement learning.

### 5.1. Enter te MicroDuck RL Repository

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_rl
```
All commands in this section must be executed from this directory.

### 5.2. Verify Python

```bash
uv run python --version
```
Expected output:

```text
Python 3.12.x
```

### 5.3. Verify MuJoCo

```bash
uv run python -c "import mujoco; print('MuJoCo:', mujoco.__version_)"
```
Expected output:

```text
MuJoCo: <version>
```
A successful import confirms that MuJoCo is available in the project environment.

### 5.4. Verify Pytorch

```bash
uv run python -c "import torch; print('PyTorch:', torch.__version__)"
```
Expected output:

```text
PyTorch: <version>
```

### 5.5. Verify CUDA Access

Execute:

```bash
uv run python - <<'PY'
import torch

print("PyTorch version:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

print("GPU:", torch.cuda.get_device_name(0))
print("GPU count:", torch.cuda.device_count())
PY
```

Expected example:

```text
PyTorch version: <version>
CUDA build: <version>
CUDA available: True
GPU: NVIDIA GeForce RTX 4070 Ti
GPU count: 1
```

The GPU name and software versions depend on the installed system.

### 5.6. Verify GPU Computation

GPU detection alone does not guarantee that computational operations can be executed successfully.

Run a small matrix multiplication:

```bash
uv run python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

device = torch.device("cuda:0")

a = torch.randn(1024, 1024, device=device)
b = torch.randn(1024, 1024, device=device)

result = a @ b

torch.cuda.synchronize()

print("GPU:", torch.cuda.get_device_name(0))
print("Result shape:", result.shape)
print("Result device:", result.device)
print("[OK] GPU computation completed.")
PY
```

Expected output:

```text
GPU: NVIDIA GeForce ...
Result shape: torch.Size([1024, 1024])
Result device: cuda:0
[OK] GPU computation completed.
```

### 5.7. Verify NVIDIA Warp

Execute:

```bash
uv run python - <<'PY'
import warp as wp

wp.init()

print("Available devices:")
print(wp.get_devices())

if not wp.is_cuda_available():
    raise RuntimeError("Warp CUDA support is unavailable.")

print("[OK] NVIDIA Warp can access CUDA.")
PY
```

The output should include a CUDA device, such as:

```text
cuda:0
```

This verifies GPU availability through NVIDIA Warp.

### 5.8. Verify MuJoCo Warp

```bash
uv run python -c "import mujoco_warp; print('[OK] MuJoCo Warp is available.')"
```

### 5.9. Verify MJLab

```bash
uv run python -c "import mjlab; print('[OK] MJLab is available.')"
```

### 5.10. Verify MicroDuck RL

```bash
uv run python -c "import mjlab_microduck; print('[OK] MicroDuck RL is available.')"
```

### 5.11. Verify ONNX Runtime

ONNX Runtime will be useful when deploying trained motor policies.

Execute:

```bash
uv run python - <<'PY'
import onnxruntime as ort

print("ONNX Runtime:", ort.__version__)
print("Available execution providers:")
print(ort.get_available_providers())
PY
```

Example output:

```text
ONNX Runtime: <version>
Available execution providers:
['CPUExecutionProvider']
```

The available execution providers depend on the installed package.

CPU inference support is sufficient for many policy deployment
and simulation tests.

### 5.12. Verify Registered Environments

Execute:

```bash
uv run list-envs
```

The command should display the available reinforcement learning
environments.

The following environment will be used throughout the initial
MicroDuck-HRI tutorials:

```text
Mjlab-Velocity-Flat-MicroDuck
```

### 5.13. Verify Linux Dependencies Automatically

MicroDuck-HRI also provides a dependency verification script:

[`scripts/linux/check_dependencies.sh`](../../scripts/linux/check_dependencies.sh)

Return to the main repository:

```bash
cd ~/RL_HRI/MicroDuck-HRI
```

Execute:

```bash
bash scripts/linux/check_dependencies.sh
```

The script checks components such as:

- Linux and WSL.
- System development tools.
- NVIDIA GPU availability.
- UV.
- MicroDuck RL.
- Python virtual environment.
- MuJoCo.
- MuJoCo Warp.
- PyTorch.
- CUDA.
- NVIDIA Warp.
- MJLab.
- Pixi.
- ROS 2.
- ROSBridge.
- Graphical support.

> [!NOTE]
> ROS 2, Pixi and ROSBridge will be installed during later tutorials.
>
> Consequently, the complete dependency checker may report failures
> related to components that have not yet been installed and return
> a non-zero exit status.
>
> At this stage, focus on the GPU and MicroDuck RL verification
> results.

### 5.14. Verify an Existing Installation

Users who installed MicroDuck RL outside the default
`external/` directory can specify their installation path:

```bash
MICRODUCK_RL_DIR="$HOME/RL_HRI/microduck_rl" \
bash scripts/linux/check_dependencies.sh
```

Execute this command from the MicroDuck-HRI repository root.

> [!IMPORTANT]
> Do not proceed to GPU-accelerated reinforcement learning
> experiments if PyTorch or NVIDIA Warp cannot access CUDA.
>
> Resolve GPU compatibility issues using Step 02 before continuing.

---

## 6. Available MicroDuck Environments

MicroDuck RL provides multiple reinforcement learning tasks.

### 6.1. List Available Tasks



## 7. Troubleshooting

## 8. References

---

[Next Step: Reinforcement Learning with MJLab →](04_reinforcement_learning.md)
