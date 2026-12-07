
# Step 02 — NVIDIA GPU and CUDA Configuration

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Requirements](#2-requirements)
- [3. Understanding GPU Acceleration in WSL2](#3-understanding-gpu-acceleration-in-wsl2)
- [4. Install or Update NVIDIA Drivers](#4-install-or-update-nvidia-drivers)
- [5. Update the WSL2 Environment](#5-update-the-wsl2-environment)
- [6. Verify GPU Access from Ubuntu](#6-verify-gpu-access-from-ubuntu)
- [7. Understanding CUDA Versions](#7-understanding-cuda-versions)
- [8. Optional CUDA Toolkit Installation](#8-optional-cuda-toolkit-installation)
- [9. Verify CUDA Driver Initialization](#9-verify-cuda-driver-initialization)
- [10. Verify Graphical Rendering](#10-verify-graphical-rendering)
- [11. GPU Monitoring](#11-gpu-monitoring)
- [12. Reinforcement Learning Considerations](#12-reinforcement-learning-considerations)
- [13. Troubleshooting](#13-troubleshooting)
- [14. Completion Checklist](#14-completion-checklist)
- [15. References](#15-references)
- [16. Next Step](#16-next-step)

---

## 1. Overview

This tutoial explains how to configure NVIDIA GPU acceleration inside Ubuntu running under Windows Subsystem for Linux 2 (WSL2).

GPU acceleration is an important component of the **MicroDuck-RL-HRI** framework, particularly for training reinforcement learning policies using large numbers of parallel simulation environments.

The framework uses GPU acceleration for:

- Physics simulation with MuJoCo Warp.
- Parallel simulation of MicroDuck robots.
- Reinforcement learning with MJLab.
- Neural NEtwork training using PyTorch.
- Proximal Policy Optimization (PPO).
- Future computer vision and multimodal perception applications.
- Future high-level behavior learning experiments.

At the end of this tutorial, Ubuntu should be able to access the NVIDIA GPU installed on the Windows host.

The Python-specific CUDA dependecies wil be installed duyring the MicroDuck RL installation in Step 03.

> [!IMPORTANT]
> Complete [Step 01 — Windows and WSL2 Setup](01_windows_wsl2.md) before continuing with this tutotial.

---

## 2. Requirements

### 2.1. Hardware Requirements

The amount of GPU memory required depends on the complexity of the simulation, the neural network architecture and the number of parallel environments.

Examples of NVIDIA GPUs suitable for experimentation include:

| GPU | Typical VRAM |
| :--- | :--- |
| NVIDIA RTX 3060 | 12 GB |
| NVIDIA RTX 4060 Ti | 8 GB / 16 GB |
| NVIDIA RTX 4070 | 12 GB |
| NVIDIA RTX 4070 Ti | 12 GB |
| NVIDIA RTX 4070 Ti SUPER | 16 GB |
| NVIDIA RTX 4080 | 16 GB |
| NVIDIA RTX 4090 | 24 GB |

> [!NOTE]
> These GPUs are examples rather than an exhaustive compatibility list.
> Actual compatibility depends on the CUDA, PyTorch, NVIDIA Warp and MuJoCo Warp versions required by the project.

## 3. Understanding GPU Acceleration in WSL2

Unlike a conventional Linux installation, WSL2 does not require the installation of a separate NVIDIA Linux display driver.

The physical GPU is managed by the NVIDIA driver installed on Windows. WSL2 provides Linux applications with access to the GPU throuhg its GPU virtualization infrastructure.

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

    A["<b>Windows Host</b><br/>NVIDIA GPU Driver"]

    A <--> B["<b>WSL2</b><br/>GPU Virtualization"]

    B <--> C["<b>Ubuntu</b><br/>CUDA Driver Interface"]

    C --> D["<b>PyTorch</b><br/>Neural Network Training"]
    C --> E["<b>NVIDIA Warp</b><br/>GPU Computation"]
    
    E --> F["<b>MuJoCo Warp</b><br/>Parallel Physics Simulation"]

    D --> G["<b>MJLab</b><br/>Reinforcement Learning"]
    F --> G

    G --> H["<b>MicroDuck RL</b><br/>Motor Policy Training"]

    classDef host fill:#263238,color:#ffffff,stroke:#607d8b,stroke-width:1.5px
    classDef system fill:#1e40af,color:#ffffff,stroke:#60a5fa,stroke-width:1.5px
    classDef compute fill:#6b21a8,color:#ffffff,stroke:#c084fc,stroke-width:1.5px
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4,stroke-width:1.5px
    classDef learning fill:#b45309,color:#ffffff,stroke:#fbbf24,stroke-width:1.5px

    class A host
    class B,C system
    class D,E compute
    class F simulation
    class G,H learning
```

### 3.1. NVIDIA Driver, CUDA toolkit and CUDA Runtime

These components have different purposes.

| Component | Description | Required at this stage |
| :--- | :--- | :---: |
| NVIDIA Windows Driver | Provides access to the physical GPU | Yes |
| WSL2 GPU Interface | Exposes GPU capabilities to Linux applications | Yes |
| CUDA Driver API | Allows applications to communicate with CUDA-capable devices | Yes |
| CUDA Toolkit | Development tools, headers, libraries and CUDA compiler | Optional |
| CUDA Runtime | Libraries required to execute CUDA applications | Yes, when running CUDA applications |
| cuDNN | GPU-accelerated deep learning primitives | Application-dependent |
| PyTorch | Neural network training framework | Installed in Step 03 |
| NVIDIA Warp | GPU-accelerated computation framework | Installed in Step 03 |
| MuJoCo Warp | GPU-accelerated physics simulation | Installed in Step 03 |

Many Python packages provide or declare the CUDA runtime libraries required by their applications.

Therefore, a complete system-wide CUDA Toolkit installation is not necessarily required to run PyTorch, NVIDIA Warp or MuJoCo Warp.

> [!CAUTION]
> Do not install an NVIDIA Linux display driver inside WSL2.
>
> WSL2 uses the compatible NVIDIA driver installed on the Windows host.
> Installing another driver inside Ubuntu may interfere with the GPU virtualization infrastructure.

---

## 4. Install or Update NVIDIA Drivers

All the instructions in this section must be performed on the **Windows host**, not inside Ubuntu.

### 4.1. Identify the Installed GPU

Open Windows Task Manager:

```text
Ctrl + Shift + Esc
```
Navigate to:

```text
Performance → GPU
```
The name of the installed graphics card should appear at the top of the GPU performance panel.

Alternatively, open PowerShell and execute:

```powershell
Get-CimInstance Win32_VideoController |
    Select-Object Name, DriverVersion
```
Example output:

```text
Name                         DriverVersion
----                         -------------
NVIDIA GeForce RTX 4070 Ti    <driver-version>
```

### 4.2. Check the current NVIDIA Driver

Open PowerShell and execute:

```powershell
nvidia-smi
```
If the NVIDIA driver is correctly installed, the command should display information about: NVIDIA GPU model, installed driver version, CUDA compatibility version, available GPU memory, GPU utilization, and running GPU processes.

The actual values will depend on the installed hardware and driver.

If `nvidia-smi` works and the driver meets the requirements of the project dependencies, a driver update may not be necessary.

### 4.3. Download the NVIDIA Driver

If the driver is missing, outdated or incompatible, visit:

- [NVIDIA Driver Downloads](https://www.nvidia.com/Download/index.aspx)
- [NVIDIA CUDA on WSL](https://developer.nvidia.com/cuda/wsl)

Select the corresponding GPU model and Windows operating system.

For supported GeForce GPUs, both Game Ready Drivers and Studio Drivers can provide CUDA suport.

| Driver | Intended Use |
| :--- | :--- |
| Game Ready Driver | Gaming and general GPU workloads |
| Studio Driver | Creative, development and professional workloads |

Either driver family may be suitable, provided the selected version supports the CUDA requirements of the project.

### 4.4. Install the Driver

1. Download the appropriate NVIDIA Windows driver.
2. Execute the installation program.
3. Follow the NVIDIA installation instructions.
4. Restart Windows if requested.

After installation, verify the driver again:

```powershell
nvidia-smi
```

> [!NOTE]
> If a compatible driver is already installed, there is no need to reinstall it solely for MicroDuck-RL-HRI.

---

## 5. Update the WSL2 Environment

Open Windows PowerShell.

Check the installed WSL version:

```powershell
wsl --version
```
Update WSL:

```powershell
wsl --update
```
Verify the installed Linux distributions:

```powershell
wsl -l -v
```
Expected output:

```text
  NAME            STATE           VERSION
* Ubuntu-24.04    Stopped         2
```
The Ubuntu distribution must use WSL version 2.

Restart the WSL environment to ensure that it uses the updated configuration.

```powershell
wsl --shutdown
```
Launch Ubuntu again:

```powershell
wsl -d Ubuntu-24.04
```

> [!WARNING]
> The `wsl --shutdown` command terminates all running WSL processes.
> Save your work and stop any active simulations or trainign jobs before executing this command.

---

## 6. Verify GPU Access from Ubuntu

From this point, execute the following commands inside the **Ubuntu terminal**, not Windows PowerShell.

### 6.1. Check NVIDIA GPU Availability

Execute:

```bash
nvidia-smi
```
The GPU displayed inside Ubuntu should correspond to the NVIDIA GPU installed on the Windows host.

If this command works, WSL2 can access the NVIDIA management interface.

### 6.2. Check GPU Information

Display the GPU name, driver version and total memory:

```bash
nvidia-smi \
  --query-gpu=name,driver_version,memory.total \
  --format=csv
```
Example output:

```text
name, driver_version, memory.total [MiB]
NVIDIA GeForce RTX 4070 Ti, XXX.XX, 12282 MiB
```
Display the available GPU devices:

```bash
nvidia-smi -L
```

Example:

```text
GPU 0: NVIDIA GeForce RTX 4070 Ti (UUID: GPU-...)
```

### 6.3. Alternative NVIDIA-SMI location

If Ubuntu cannot find `nvidia-smi`, check the WSL library directory:

```bash
ls /usr/lib/wsl/lib/
```
Try execulting:

```bash
/usr/lib/wsl/lib/nvidia-smi
```
If this command works, add the directory to the current shell PATH:

```bash
export PATH="/usr/lib/wsl/lib:$PATH"
```
To make this configuration persistent:

```bash
echo 'export PATH="/usr/lib/wsl/lib:$PATH"' >> ~/.bashrc
```
Reload the shell configuration:

```bash
source ~/.bashrc
```
Verify:

```bash
nvidia-smi
```
Only modify the PATH if `nvidia-smi` works using its full path.

### 6.4. VErify the WSL GPU Device

Check whether the WSL GPU interface is available:

```bash
ls -l /dev/dxg
```
The expected result is a device entry corresponding to:

```text
/dev/dxg
```
This device is part of the WSL GPU virtualization infrastructure.

Check whether the CUDA driver librayr is available:

```bash
ls -l /usr/lib/wsl/lib/libcuda.so*
```
The output should contain one or more CUDA driver library files.

> [!NOTE]
> A successful `nvidia-smi` check confirms GPU visibility but does not independently guarantee that every CUDA application will work.
>
> Additional CUDA initialization and computation checks are described in subsequent sections.

---


## 7. Completion Checklist

Before proceeding to the next tutorial, verify the following
requirements.

### Windows GPU Configuration

- [ ] A CUDA-compatible NVIDIA GPU is installed.
- [ ] The NVIDIA Windows driver is installed.
- [ ] NVIDIA-SMI works from Windows PowerShell.
- [ ] The NVIDIA driver satisfies the project requirements.

### WSL2 Configuration

- [ ] Ubuntu uses WSL2.
- [ ] WSL has been updated.
- [ ] Ubuntu starts successfully.
- [ ] NVIDIA-SMI works from Ubuntu.
- [ ] The correct NVIDIA GPU is detected.
- [ ] GPU memory information is available.
- [ ] The CUDA driver library is available.
- [ ] CUDA Driver API initialization succeeds.
- [ ] No conflicting NVIDIA Linux display driver has been installed.

---

## 15. References

### NVIDIA

- [NVIDIA Driver Downloads](https://www.nvidia.com/Download/index.aspx)
- [CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/)
- [NVIDIA CUDA on WSL](https://developer.nvidia.com/cuda/wsl)
- [CUDA Toolkit Downloads](https://developer.nvidia.com/cuda-downloads)
- [CUDA Compatibility Documentation](https://docs.nvidia.com/deploy/cuda-compatibility/)
- [CUDA Driver API Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/)
- [NVIDIA System Management Interface](https://developer.nvidia.com/system-management-interface)
- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)

### Microsoft

- [Enable NVIDIA CUDA on WSL2](https://learn.microsoft.com/windows/ai/directml/gpu-cuda-in-wsl)
- [GPU-Accelerated Machine Learning Training in WSL](https://learn.microsoft.com/windows/wsl/tutorials/gpu-compute)
- [Run Linux GUI Applications with WSL](https://learn.microsoft.com/windows/wsl/tutorials/gui-apps)
- [WSL Troubleshooting](https://learn.microsoft.com/windows/wsl/troubleshooting)

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← Step 01 — Windows and WSL2 Setup](01_windows_wsl2.md) | [Main README](../../README.md) | [Step 03 — MicroDuck and MuJoCo Installation →](03_mujoco_microduck.md) |

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
