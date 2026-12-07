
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



## 3. Installation

## 4. Configuration

## 5. Verification

## 6. Expected Output

## 7. Troubleshooting

## 8. References

---

[Next Step: MicroDuck and MuJoCo Installation →](03_mujoco_microduck.md)
