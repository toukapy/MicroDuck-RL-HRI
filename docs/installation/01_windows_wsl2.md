
# Step 01 — Windows and WSL2 Setup

[← Back to the main README](../../README.md)

## 1. Overview

This tutorial prepares a Windows computer to run the Linux components of **MicroDuck-RL-HRI** using Windows Subsystem for Linux 2 (WSL2).

WSL2 allows developers to run a Linux environment directly within Windows without requiring a traditional virtual machine, dual-boot configuration or a separate Linux computer.

MicroDuck-RL-HRI uses a hybrid development architecture in which simulation, robotic communication and motor policy training are primarily executed inside Ubuntu, while interactive environments and visualization tools run natively on Windows.

| Windows (Host) | Ubuntu (WSL2) |
| :--- | :--- |
| Godot Engine | MuJoCo |
| Godot RL Agents | MuJoCo Warp |
| Stable Baselines 3 | MJLab |
| Blender (optional) | MicroDuck RL |
| OpenXR (future integration) | ROS 2 |
| Interactive environments | ROSBridge |

```mermaid
flowchart TD

    A["Windows 11"]

    A --> B["Native Windows Environment"]
    A --> C["WSL2 - Ubuntu 24.04 LTS"]

    B --> D["Godot Engine"]
    B --> E["Godot RL Agents"]
    B --> F["Blender / OpenXR"]

    C --> G["MuJoCo / MuJoCo Warp"]
    C --> H["MJLab / MicroDuck RL"]
    C --> I["ROS 2 / ROSBridge"]

    D <--> I

    classDef host fill:#263238,color:#ffffff,stroke:#607d8b
    classDef windows fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef linux fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef software fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A host
    class B windows
    class C linux
    class D,E,F,G,H,I software
```

At the end of this tutorial, Ubuntu should be running under WSL2 and ready for the NVIDIA GPU and CUDA configuration described in Step 02.

---

## 2. Requirements



## 3. Installation

## 4. Configuration

## 5. Verification

## 6. Expected Output

## 7. Troubleshooting

## 8. References

---

[Next Step: NVIDIA GPU and CUDA Configuration →](02_cuda_setup.md)
