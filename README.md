# Reinforcement Learning with MicroDuck in Simulation

MicroDuck-HRI is a modular research framework for exploring Human-Robot Interaction (HRI), Social Robotics and Reinforcement Learning using the MicroDuck robot developed by Pollen Robotics.

The framework aims to integrate physics-based simulation, robotic middleware, interactive virtual environments and learning-based behavior generation into a common experimental infrastructure.

Its main objective is to facilitate the development, training and evaluation of interactive robotic behaviors, with a particular focus on social interaction, collaborative games, joint attention and future Sim2Real applications.

## System Architecture

MicroDuck-HRI integrates physics-based simulation, reinforcement learning, robotic communication and interactive environments into a modular research framework for Human-Robot Interaction.

```mermaid
---
config:
  markdownAutoWrap: false
  htmlLabels: true
  flowchart:
    wrappingWidth: 400
    padding: 20
    nodeSpacing: 40
    rankSpacing: 50
    useMaxWidth: true
    curve: linear
  themeVariables:
    fontSize: "16px"
---
flowchart TD

    A["<b>MicroDuck-HRI</b><br/>Open Research and Simulation Framework"]

    A --> B["<b>Motor Learning</b><br/>MuJoCo · Warp · MJLab · PPO<br/>Initial tests completed"]
    A --> C["<b>Social Learning</b><br/>Godot RL Agents · SB3<br/>In development"]

    B <--> D["<b>ROS 2 Communication Layer</b><br/>Topics · Services · TF · ROSBridge"]
    C <--> D

    D <--> E["<b>MuJoCo</b><br/>Physics and Robot Control"]
    D <--> F["<b>Godot</b><br/>Interactive Environments and VR"]

    E --> G["HRI Games"]
    F --> G

    E --> H["Joint Attention"]
    F --> H

    E --> I["Sim2Real"]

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




