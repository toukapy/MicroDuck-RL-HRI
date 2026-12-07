# Reinforcement Learning with MicroDuck in Simulation

MicroDuck-HRI is a modular research framework for exploring Human-Robot Interaction (HRI), Social Robotics and Reinforcement Learning using the MicroDuck robot developed by Pollen Robotics.

The framework aims to integrate physics-based simulation, robotic middleware, interactive virtual environments and learning-based behavior generation into a common experimental infrastructure.

Its main objective is to facilitate the development, training and evaluation of interactive robotic behaviors, with a particular focus on social interaction, collaborative games, joint attention and future Sim2Real applications.

## Features

- Physics-based simulation using MuJoCo.
- GPU-accelerated reinforcement learning using MuJoCo Warp and MJLab.
- Training and deployment of motor policies using PPO.
- ROS 2 integration for robot communication and control.
- WebSocket communication between ROS 2 and Godot.
- Interactive environments using Godot Engine.
- High-level behavior learning using Godot RL Agents.
- Future integration with virutal reality and OpenXR.
- Future development of social and collaborative robotic behaviors.

## System Architecture

MicroDuck-HRI integrates physics-based simulation, reinforcement learning, robotic communication and interactive environments into a modular research framework for Human-Robot Interaction.

```mermaid
---
config:
  markdownAutoWrap: false
  htmlLabels: true
  flowchart:
    wrappingWidth: 500
    padding: 15
    nodeSpacing: 50
    rankSpacing: 50
    useMaxWidth: true
    curve: linear
  themeVariables:
    fontSize: "16px"
---
flowchart TD

    A["<div style='width:380px'><b>MicroDuck-HRI</b><br/>Open Research and Simulation Framework</div>"]

    B["<div style='width:280px'><b>Motor Learning</b><br/>MuJoCo · Warp · MJLab · PPO<br/>Initial tests completed</div>"]

    C["<div style='width:280px'><b>Social Learning</b><br/>Godot RL Agents · SB3<br/>In development</div>"]

    D["<div style='width:380px'><b>ROS 2 Communication Layer</b><br/>Topics · Services · TF · ROSBridge</div>"]

    E["<div style='width:280px'><b>MuJoCo</b><br/>Physics and Robot Control</div>"]

    F["<div style='width:280px'><b>Godot</b><br/>Interactive Environments and VR</div>"]

    G["<div style='width:160px'>HRI Games</div>"]
    H["<div style='width:160px'>Joint Attention</div>"]
    I["<div style='width:160px'>Sim2Real</div>"]

    A --> B
    A --> C

    B <--> D
    C <--> D

    D <--> E
    D <--> F

    E --> I
    E --> H
    F --> H
    F --> G

    classDef framework fill:#263238,color:#ffffff,stroke:#607d8b,stroke-width:1.5px,rx:8,ry:8
    classDef learning fill:#1e40af,color:#ffffff,stroke:#60a5fa,stroke-width:1.5px,rx:8,ry:8
    classDef communication fill:#6b21a8,color:#ffffff,stroke:#c084fc,stroke-width:1.5px,rx:8,ry:8
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4,stroke-width:1.5px,rx:8,ry:8
    classDef application fill:#b45309,color:#ffffff,stroke:#fbbf24,stroke-width:1.5px,rx:8,ry:8

    class A framework
    class B,C learning
    class D communication
    class E,F simulation
    class G,H,I application
```

> **Note:** This diagram represents the target architecture of MicroDuck-HRI.
> Some components and integrations are still under development.

MuJoCo acts as the primary physics simulator, while ROS 2 provides communication between the different components. Godot is intended to provide interactive environments, graphical visualization and future virtual reality capabilities.

## Installatio Guide

The installation process is divided into several steps, follow them in order:

| Step | Documentation | Status |
| :---: | :--- | :--- |
| 01 | [Windows and WSL2 Setup](docs/installation/01_windows_wsl2.md) | ✅ Tested |
| 02 | [NVIDIA GPU and CUDA Configuration](docs/installation/02_cuda_setup.md) | ✅ Tested |
| 03 | [MicroDuck and MuJoCo Installation](docs/installation/03_mujoco_microduck.md) | ✅ Tested |
| 04 | [Reinforcement Learning with MJLab](docs/installation/04_reinforcement_learning.md) | ✅ Initial tests completed |
| 05 | [ROS 2 Integration](docs/installation/05_ros2_setup.md) | 🟡 Partially tested |
| 06 | [ROSBridge Installation](docs/installation/06_rosbridge.md) | ✅ Tested |
| 07 | [Godot Installation](docs/installation/07_godot_setup.md) | ✅ Tested |
| 08 | [Godot and ROS 2 Communication](docs/installation/08_godot_ros2_bridge.md) | 🟡 In development |
| 09 | [Godot RL Agents](docs/installation/09_godot_rl_agents.md) | 🟡 In development |

## Technologies

| Technology | Purpose |
| :---: | :--- |
| MuJoCo | Physics simulation |
| MuJoCo Warp | GPU-accelerated simulation |
| MJLab | Motor policy training |
| PyTorch | Neural network training |
| PPO | Reinforcement learning |
| ROS 2 | Robot communication |
| ROSBridge | WebSocket communication |
| Godot | Interactive environments |
| Godot RL Agents | High-level reinforcement learning |
| Stable Baselines 3 | Reinforcement learning algorithms |
| ONNX | Policy deployment |
| OpenXR | Future virtual reality integration |

## External Projects and Acknowledgements

This framework builds upon several existing open-source projects:

-  https://github.com/pollen-robotics/microduck_rl.git
-  https://github.com/Arjunros/microduck_ros2.git
-  https://github.com/adityakamath/microduck_description.git
-  https://github.com/google-deepmind/mujoco.git
-  https://github.com/google-deepmind/mujoco_warp.git
-  https://github.com/mujocolab/mjlab.git
-  https://github.com/edbeeching/godot_rl_agents.git
-  https://github.com/RobotWebTools/rosbridge_suite.git

MicroDuck-RL-HRI is an independent research integration project and is not an official Pollen Robotics product.

Third-party software, robot models and pretrained policies remain subject to their respective licenses.

## Contributing

Contributions, suggestions, bug reports and new experimental environments are welcome.

## Citation

Citation information will be provided as the framework develops.
