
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
- [9. Troubleshooting](#12-troubleshooting)
- [10. Completion Checklist](#13-completion-checklist)
- [11. References](#14-references)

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

Navigate to the MicroDuck RL repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_rl
```
Execute:

```bash
uv run list-envs
```
This is the recommended method for identifying the task IDs supported by the installed version.

### 6.2. Example Motor Learning Tasks

Depending on the upstream version, MicroDuck RL may provide tasks related to the following behaviors:

| Task | Objective |
| :--- | :--- |
| Velocity Flat | Walk on flat terrain while following velocity commands |
| Velocity Rough | Walk across uneven terrain |
| Stand Up | Recover after falling |
| Velocity and Stand Up | Combine locomotion and recovery |
| Sit and Stand | Transition between sitting and standing |
| Ball Kick | Interact with and kick a ball |
| Ground Pick | Move the head or body towards the ground |
| Roulade | Perform a rolling movement |

Not every task is necessarily available in every upstream revision.

Always use the exact task ID returned by:

```bash
uv run list-envs
```

### 6.3. Walking Environment

The initial environment used in MicroDuck-RL-HRI is:

```text
Mjlab-Velocity-Flat-MicroDuck
```
This task provides a starting point for understanding:

- Robot joint control.
- Balance.
- Locomotion.
- Velocity tracking.
- Physical stability.
- Reinforcement learning observations.
- Actions and rewards.

### 6.4. Inspect Available Configuration Options

Execute:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck --help
```
Display the available training options:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --help
```
The command-line interface provides access to configurable simulation and reinfrocement learning parameters.

> [!TIP]
> The available command-line options may change between upstream versions.
>
> If an option described in this tutorial is not recognized, consult the corresponding `--help` output before maodifying the installation.

---

## 7. Launch the MicroDuck Simulation

After verifying the installation, the next step is to visualize MicroDuck and test its simulated behavior.

A trained reinforcement learning policy is not required for these initial tests.

### 7.1. Verify Graphical Support

Check the WSLg display configuration:

```bash
echo $DISPLAY
echo $WAYLAND_DISPLAY
```
Typical output:

```text
:0
wayland-0
```
Verify OpenGL support:

```bash
glxinfo -B
```
This command displays information about the available graphics renderer.

### 7.2. Test the Native MuJoCo Viewer

Execute:

```bash
uv run python -m mujoco.viewer
```
A graphical MuJoCo window should appear.

The viewer may initially contain an empty simulation scene.

Close the window after verifying that MuJoCo graphical support is functional.

### 7.3. Launch MicroDuck with the Native Viewer

Execute:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent zero \
    --viewer native \
    --num-envs 1
```

| Parameter | Description |
| :--- | :--- |
| `play` | Execute a simulation environment |
| `Mjlab-Velocity-Flat-MicroDuck` | Select the walking environment |
| `--agent zero` | Generate zero-valued actions |
| `--viewer native` | Use the native MuJoCo viewer |
| `--num-envs 1` | Simulate a single environment |

A graphical window containing the MicroDuck robot should appear.

The simulated scene may contain:

- The robot body.
- Articulated legs.
- Head and neck components.
- Ground geometry.
- Physical contacts.
- Simulation state information.

> [!NOTE]
> MicroDuck may remain near its default posture, lose balance or fall when using the zero agent.
>
> This is expected because no trained locomotion policy is being executed.

### 7.4. Launch MicroDuck with Random Actions

Close the previous simulation.

Execute:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent random \
    --viewer native \
    --num-envs 1
```
The random agent samples actions without using a trained policy.

MicroDuck may move unpredictably or lose balance.

This test verifies that:

- The robot model is loaded.
- The simulation advances.
- Actions are generated.
- Actuators respond to actions.
- Physical dynamics are evaluated.

Random actions are not expected to produce stable walking.

### 7.5. Launch MicroDuck Using Viser

Viser provides a browser-based visualization interface.

Execute:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent zero \
    --viewer viser \
    --num-envs 1
```
The terminal should display information about the local visualization server.

Open the HTTP address printed in the terminal using a browser on the Windows host.

Keep the Ubuntu terminal running while using the browser.

---

## 8. Understanding Simulation Agents

Different types of agents can be executed using the same simulation environment.

### 8.1. Zero Agent

The zero agent produces zero-valued actions.

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent zero \
    --viewer native \
    --num-envs 1
```
Characteristics:

- No learned policy.
- Zero-valued action outputs.
- Useful for inspecting default robot configurations.
- Useful for debugging simulation initialization.

Zero-valued actions do not necessarily correspond to zero motor torque. Their physical interpretation depends on the environment's action configuration.

### 8.2. Random Agent

The random agent generates randomly sampled actions.

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent random \
    --viewer native \
    --num-envs 1
```
Characteristics:

- No learned policy.
- Random action generation.
- Useful for inspecting actuator responses.
- Useful for verifying the simulation loop.
- Not expected to produce coordinated locomotion.

### 8.3. Trained Policy

A trained policy maps observations to actions using a neural network optimized through reinforcement learning.

```text
Observations → Neural Network Policy → Actions
```
For a walking task, a trained policy may optimize objectives such as:

- Maintaining balance.
- Following velocity commands.
- Coordinating leg movements.
- Avoiding undesirable contacts.
- Reducing unnecessary motor effort.
- Producing stable locomotion.

Training and loading policies will be covered in Step 04.

### 8.4. Reinforcement Learning Interaction Loop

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

    A["<b>MicroDuck Environment</b><br/>MuJoCo Simulation"]

    A --> B["<b>Observations</b><br/>Robot and Environment State"]

    B --> C["<b>Agent</b><br/>Zero, Random or Trained"]

    C --> D["<b>Actions</b><br/>Motor Control Commands"]

    D --> E["<b>Physical Simulation</b><br/>Dynamics and Contacts"]

    E --> A

    E --> F["<b>Reward</b><br/>Task Performance"]

    F -.-> G["Policy Optimization"]

    G -.-> C

    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef information fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef agent fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef reward fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A,E simulation
    class B,D information
    class C,G agent
    class F reward
```

During training, the reward signal is used to optimize the policy.

During ordinary evaluation, the policy parameters remain fixed.

---

## 9. Troubleshooting

This section documents common installation and simulation problems, including errors encountered during the initial development of MicroDuck-RL-HRI.

### 9.1. Installation Script Cannot Be Found

Possible error:

```text
bash: scripts/linux/install_microduck_rl.sh
No such file or directory
```
Verify the current directory:

```bash
pwd
```
Return to the MicroDuck-RL-HRI repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```
Verify the script:

```bash
ls scripts/linux/install_microduck_rl.sh
```
Execute:

```bash
bash scripts/linux/install_microduck_rl.sh
```

### 9.2. Installation Script Contains Windows Line Endings

Possible errors:

```text
/usr/bin/env: 'bash\r': No such file or directory
```
Or:

```text
$'\r': command not found
```
These errors may occur when a Bash script has been saved using Windows CRLF line endings.

Convert the script to Linux LF line endings:

```bash
sed -i 's/\r$//' scripts/linux/install_microduck_rl.sh
```
Alternatively,  open the script in Visual Studio Code and change its line endings from CRLF to LF.

Retry the installation:

```bash
bash scripts/linux/install_microduck_rl.sh
```

### 9.3. Permission Denied When Executing the Script

Possible error:

```text
Permission denied
```
The script can be executed directly through Bash:

```bash
bash scripts/linux/install_microduck_rl.sh
```
Alternatively, make it executable:

```bash
chmod +x scripts/linux/install_microduck_rl.sh
```
Then execute:

```bash
./scripts/linux/install_microduck_rl.sh
```
Do not execute the entire installation script using `sudo`.

The script requests administrator permissions only for system package installation.

### 9.4. UV Command Not Found

Possible error:

```text
Command 'uv' not found
```
Reload the UV environment:

```bash
source "$HOME/.local/bin/env"
```
Alternatively:

```bash
export PATH="$HOME/.local/bin:$PATH"
```
Verify:

```bash
uv --version
```
If UV is not installed, follow Section 4.2.

### 9.5. Installation Script Download Times Out

Possible error:

```text
curl: (28) Failed to connect to server
```
Check whether Ubuntu can access GitHub:

```bash
curl -I --connect-timeout 15 https://github.com
```
Check the UV installation endpoint:

```bash
curl -I --connect-timeout 15 https://astral.sh
```
Check DNS resolution:

```bash
getent hosts astral.sh
```
If the entire WSL environment appears to have networking problems, save your work and restart WSL from Windows PowerShell:

```powershell
wsl --shutdown
```
Reopen Ubuntu and retry the installation.

Do not disable the Windows firewall or modify DNS settings before identifying the cause of the connectivity problem.

### 9.6. Git Clone Fails Because the Directory Already Exists

Possible error:

```text
fatal: destination path 'microduck_rl' already exists and is not an empty directory
```
Navigate to the external repository directory:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external
```
Inspect the existing directory:

```bash
ls -la microduck_rl
```
Check whether it is a valid Git repository:

```bash
git -C microduck_rl status
```
If the repository is valid, reuse it:

```bash
cd microduck_rl
uv sync --python 3.12
```
If the directory is incomplete, preserve it before downloading a new copy:

```bash
mv microduck_rl "microduck_rl_backup_$(date +%Y%m%d_%H%M%S)"
```
Clone the repository again:

```bash
git clone https://github.com/pollen-robotics/microduck_rl.git
```

> [!CAUTION]
> Do not delete an existing repository without checking whether it contains trained models, modified configurations or other research data.

### 9.7. Python Version Is Incompatible

Possible error:

```text
The current Python version is not supported
```
Navigate to the MicroDuck RL repository.

Inspect its Python requirements:

```bash
grep "requires-python" pyproject.toml
```
Install Python 3.12:

```bash
uv python install 3.12
```
Synchronize the environment:

```bash
uv sync --python 3.12
```
Verify:

```bash
uv run python --version
```

### 9.8. Dependency Downloads Time Out

Possible error:

```text
Failed to download package
```
The automated installation script already configures an extended HTTP timeout.

For manual installation, configure:

```bash
export UV_HTTP_TIMEOUT=600
```
Retry the installation:

```bash
uv sync --python 3.12
```
Large PyTorch and CUDA-enabled packages may require additional download time.

Verify that sufficient disk space is available:

```bash
df -h
```

### 9.9. Dependency Lock File Is Inconsistent

Possible error when using `--locked`:

```text
The lockfile needs to be updated
```
Inspect the repository:

```bash
git status
```
Check whether the project configuration or dependency lock file has been modified:

```bash
git diff -- pyproject.toml uv.lock
```
If the modifications where intentional, review and resolve them before regenerating the lock file.

If the installation does not require strict reproducibility, the standard installation command is:

```bash
uv sync --python 3.12
```

> [!WARNING]
> Do not regenerate the dependency lock file automatically when attempting to reproduce a previously recorded experiment.

### 9.10. MuJoCo Cannot Be Imported

Possible error:

```text
ModuleNotFoundError: No module name 'mujoco'
```
Verify the current directory:

```bash
pwd
```
Make sure that you are inside the MicroDuck RL repository.

Synchronize the dependencies:

```bash
uv sync --python 3.12
```
Retry:

```bash
uv run python -c "import mujoco; print(mujoco.__version__)"
```
Do not install MuJoCo into the Ubuntu system Python environment as a workaround.

### 9.11. PyTorch Cannot Access CUDA

Possible output:

```text
False
```
When executing:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```
Verify GPU visibility:

```bash
nvidia-smi
```
Inspect the PyTorch CUDA build:

```bash
uv run python -c "import torch; print(torch.version.cuda)"
```
Verify the Python environment:

```bash
uv run python -c "import sys, print(sys.executable)"
```
If GPU access is unavailable, return to:

[Step 02 — NVIDIA GPU and CUDA Configuration](02_cuda_setup.md)

Do not replace the project-defined PyTorch version without reviewing its compatibility with MJLab and MuJoCo Warp.

### 9.12. NVIDIA Warp Initialization Fails

Verify NVIDIA GPU access:

```bash
nvidia-smi
```

Verify Warp:

```bash
uv run python -c "import warp as wp; wp.init(); print(wp.get_devices())"
```

Verify CUDA availability:

```bash
uv run python -c "import warp as wp; wp.init(); print(wp.is_cuda_available())"
```

Expected output:

```text
True
```

If PyTorch works but NVIDIA Warp does not, review the driver
and CUDA compatibility requirements of the installed Warp release.

### 9.13. The Native MuJoCo Viewer Does Not Open

Verify WSLg display configuration:

```bash
echo $DISPLAY
echo $WAYLAND_DISPLAY
```

Verify OpenGL:

```bash
glxinfo -B
```

Test the basic MuJoCo viewer:

```bash
uv run python -m mujoco.viewer
```

If graphical support is unavailable, update WSL from Windows
PowerShell:

```powershell
wsl --update
```

Save your work and restart WSL:

```powershell
wsl --shutdown
```

Reopen Ubuntu and retry the viewer.

If the native viewer remains unavailable, Viser may provide
an alternative visualization method.

### 9.14. Viser WebSocket Handshake Fails

A browser-based visualization session may produce an error
similar to:

```text
opening handshake failed

EOFError: stream ends after 0 bytes,
before end of line
```

This error indicates that a connection closed before completing
the expected WebSocket handshake.

It does not necessarily indicate that MuJoCo or CUDA has failed.

#### Solution 1: Verify the Browser Connection

Keep the Viser simulation running.

Open the HTTP address printed in the terminal using a Windows
browser.

For example:

```text
http://localhost:8080
```

If the simulation is displayed correctly, an isolated handshake
warning may be harmless.

#### Solution 2: Check the Local Server

Inside Ubuntu:

```bash
ss -ltn
```

Verify that the expected visualization port is listening.

#### Solution 3: Use the Native MuJoCo Viewer

Stop the Viser simulation using `Ctrl + C`.

Execute:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent zero \
    --viewer native \
    --num-envs 1
```

This avoids the browser-based WebSocket connection.

> [!NOTE]
> This error was encountered during the initial development
> of MicroDuck-HRI under WSL2.
>
> The native MuJoCo viewer provided a functional alternative.

### 9.15. Environment ID Is Not Recognized

Possible error:

```text
Unknown task
```

List the registered environments:

```bash
uv run list-envs
```

Copy the exact task ID displayed by the installed version.

Environment names may change as the official MicroDuck RL
repository evolves.

### 9.16. Command-Line Argument Is Not Recognized

Possible error:

```text
Unrecognized arguments
```

Inspect the available playback options:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck --help
```

Inspect the training options:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --help
```

Verify the repository revision:

```bash
git rev-parse HEAD
```

Do not assume that commands from different MJLab releases
are interchangeable.

### 9.17. MicroDuck falls Immediately

MicroDuck may lose balance or fall when using:

```text
--agent zero
```

Or:

```text
--agent random
```

This behavior is expected when no trained locomotion policy
is being executed.

The purpose of these tests is to verify the simulation and
action interface.

Coordinated locomotion requires an appropriate trained policy.

### 9.18. Simulation Initialization Is Slow

The first execution may require additional initialization
because of:

- CUDA initialization.
- GPU kernel compilation.
- NVIDIA Warp compilation.
- Simulation asset loading.
- Physics model initialization.
- GPU memory allocation.

Subsequent executions may be faster when compiled resources
are cached.

Inspect GPU utilization:

```bash
watch -n 1 nvidia-smi
```

Inspect available system memory:

```bash
free -h
```

Verify that the process is still active before assuming
that initialization has failed.

### 9.19. CUDA Out of Memory

Possible error:

```text
CUDA out of memory
```

For visualization, start with a single simulation environment:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent zero \
    --viewer native \
    --num-envs 1
```

Monitor GPU memory:

```bash
nvidia-smi
```

Close unnecessary GPU-intensive Windows applications.

When training policies, reduce the number of parallel
environments.

Training memory requirements will be discussed in Step 04.

### 9.20. Windows Python Commands Do Not Work in Ubuntu

The following command is intended for Windows:

```powershell
.\.venv\Scripts\python.exe
```

Inside Ubuntu, the corresponding executable is:

```bash
.venv/bin/python
```

However, for MicroDuck RL, the recommended command is:

```bash
uv run python
```

Similarly, the Windows Python launcher command:

```powershell
py -3.12
```

Should not be used as the standard Python launcher inside Ubuntu.

> [!IMPORTANT]
> Do not attempt to share Python virtual environments between
> Windows and Ubuntu.
>
> Installing the Ubuntu package `pythonpy` does not install
> the Windows Python launcher.

---

## 10. Completion Checklist

Before continuing to Step 04, verify that the following
requirements have been completed.

### System Configuration

- [ ] Ubuntu is running under WSL2.
- [ ] NVIDIA GPU access has been verified.
- [ ] Internet connectivity has been verified.
- [ ] Required development tools are installed.
- [ ] OpenGL libraries are available.

### Installation

- [ ] Automated or manual installation has been completed.
- [ ] UV is installed.
- [ ] Python 3.12 is available.
- [ ] MicroDuck RL has been downloaded.
- [ ] Project dependencies have been installed.
- [ ] The Python virtual environment has been created.

### Simulation Dependencies

- [ ] MuJoCo can be imported.
- [ ] PyTorch can be imported.
- [ ] PyTorch detects CUDA.
- [ ] A PyTorch GPU computation test succeeds.
- [ ] NVIDIA Warp detects CUDA.
- [ ] MuJoCo Warp can be imported.
- [ ] MJLab can be imported.
- [ ] MicroDuck RL can be imported.
- [ ] ONNX Runtime can be imported.

### Simulation Verification

- [ ] `uv run list-envs` displays available environments.
- [ ] The walking environment is available.
- [ ] The native MuJoCo viewer or Viser can be launched.
- [ ] MicroDuck can be visualized.
- [ ] The zero agent executes successfully.
- [ ] The random agent executes successfully.

---

## 11. References


### MicroDuck

- [Pollen Robotics](https://www.pollen-robotics.com/)
- [Official MicroDuck RL Repository](https://github.com/pollen-robotics/microduck_rl)
- [MicroDuck RL Technical Guidance](https://github.com/pollen-robotics/microduck_rl/blob/develop/AGENTS.md)
- [MicroDuck RL Project Configuration](https://github.com/pollen-robotics/microduck_rl/blob/develop/pyproject.toml)
- [MicroDuck Robot Repository](https://github.com/pollen-robotics/microduck)

### Physics Simulation

- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
- [MuJoCo XML Reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html)

### Reinforcement Learning

- [MJLab](https://github.com/mujocolab/mjlab)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [PyTorch](https://pytorch.org/)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)

### GPU Computation

- [NVIDIA Warp](https://github.com/NVIDIA/warp)
- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)
- [CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/)

### Development Tools

- [UV Documentation](https://docs.astral.sh/uv/)
- [Visual Studio Code](https://code.visualstudio.com/)
- [Visual Studio Code WSL Development](https://code.visualstudio.com/docs/remote/wsl)
- [Viser](https://github.com/nerfstudio-project/viser)
- [ONNX Runtime](https://onnxruntime.ai/)

### MicroDuck-HRI Scripts

- [MicroDuck RL Installation Script](../../scripts/linux/install_microduck_rl.sh)
- [Linux Dependency Verification Script](../../scripts/linux/check_dependencies.sh)

### Licensing

MicroDuck-HRI uses third-party software and robot models that
remain subject to their respective licensing conditions.

Before redistributing robot models, meshes, pretrained policies
or modified upstream software, review the corresponding license
files.

In particular, consult:

- [MicroDuck RL Software License](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE)
- [MicroDuck Robot Model License](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md)

MicroDuck-HRI is an independent research integration project
and is not an official Pollen Robotics product.

---


| Previous | Home | Next |
| :--- | :---: | ---: |
| [← Step 02 — NVIDIA GPU and CUDA Configuration](02_cuda_setup.md) | [Main README](../../README.md) | [Step 04 — Reinforcement Learning with MJLab →](04_reinforcement_learning.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.

