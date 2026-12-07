# Reinforcement Learning with MicroDuck in Simulation

A modular research framework for Human-Robot Interaction and Social Robotics with MicroDuck, integrating MuJoCo, ROS 2, Godot, and Reinforcement Learning.

## System Architecture

MicroDuck-HRI integrates physics-based simulation, reinforcement learning,
robotic communication and interactive environments into a modular
research framework for Human-Robot Interaction.

```mermaid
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

    classDef framework fill:#263238,color:#ffffff,stroke:#607d8b,stroke-width:2px
    classDef learning fill:#1565c0,color:#ffffff,stroke:#90caf9
    classDef communication fill:#6a1b9a,color:#ffffff,stroke:#ce93d8
    classDef simulation fill:#00796b,color:#ffffff,stroke:#80cbc4
    classDef application fill:#ef6c00,color:#ffffff,stroke:#ffcc80

    class A framework
    class B,C learning
    class D communication
    class E,F simulation
    class G,H,I application
```

> **Note:** This diagram represents the target architecture of MicroDuck-HRI.
> Some components and integrations are still under development.




