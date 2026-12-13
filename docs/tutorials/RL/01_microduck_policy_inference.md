# Tutorial 01 - MicroDuck Policy Inference

## Table of Contents

- [1. Overview](#1-overview)
- [2. Visualize a Trained Policy](#2-visualize-a-trained-policy)
- [3. Export a Policy to ONNX](#3-export-a-policy-to-onnx)
- [4. Execute Policies Directly in MuJoCo](#4-execute-policies-directly-in-mujoco)
- [5. Control MicroDuck from Python](#5-control-microduck-from-python)
- [6. Evaluate and Compare Policies](#6-evaluate-and-compare-policies)

---

## 1. Overview

This tutorial explains how to execute reinforcement learning policies using the MicroDuck robot in MuJoCo.

The objective is to reuse existing motor policies before developing new reinforcement learning environments.

By completing this tutorial, students will be able to:

- Visualize policies trained with MJLab.
- Load local training checkpoints.
- Export trained policies to ONNX.
- Download and execute pretrained policies.
- Control MicroDuck using keyboard commands.
- Generate velocity commands programmatically.
- Compare the behavior of different policies.

No Godot, ROS 2 or ROSBridge installation is required.

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/microduck_mujoco.png"
         alt="MicroDuck executing a learned policy in MuJoCo"
         width="750">
</p>

<p align="center">
    <i>MicroDuck executing a locomotion policy inside MuJoCo.</i>
</p>

### Policy Inference Architecture

```mermaid
flowchart TD

    A["<b>PPO Training</b><br/>MJLab · RSL-RL"]

    B["<b>Training Checkpoint</b><br/>model_N.pt"]

    C["<b>MJLab Playback</b><br/>Native Viewer"]

    D["<b>ONNX Export</b><br/>Motor Policy"]

    E["<b>Velocity Commands</b><br/>Keyboard or Python"]

    F["<b>Policy Inference</b><br/>ONNX Runtime"]

    G["<b>MicroDuck</b><br/>MuJoCo Physics"]

    A --> B
    B --> C
    B --> D
    D --> F
    E --> F
    F -->|Motor actions| G
    G -->|Robot observations| F

    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef policy fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef input fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A learning
    class B,D,F policy
    class C,G simulation
    class E input
```
Two different approaches will be used:

| Approach | Policy format | Purpose |
| :--- | :--- | :--- |
| MJLab playback | `.pt` | Inspect checkpoints during training |
| Direct MuJoCo Inference | `.onnx` | Execute motor policies independently of the training loop |

Direct MuJoCo inference will be particularly useful when developing high-level renforcement learning environments in subsequent tutorials.

---

## 2. Visualize a Trained Policy

This section assumes that a MicroDuck locomotion policy has already been trained using MJLab.

For example:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 4096
```

### 2.1. Locate Training Checkpoints

List the available checkpoint files:

```bash
find logs -type f -name "model_*.pt"
```
The output should contain paths similar to:

```text
logs/rsl_rl/velocity/<run_name>/model_0.pt
logs/rsl_rl/velocity/<run_name>/model_100.pt
logs/rsl_rl/velocity/<run_name>/model_500.pt
logs/rsl_rl/velocity/<run_name>/model_1000.pt
```
Each checkpoint represents the state of the policy at a particular training iteration.

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/checkpoints.png"
         alt="MicroDuck reinforcement learning checkpoints"
         width="750">
</p>

<p align="center">
    <i>Checkpoint files generated during reinforcement learning.</i>
</p>

### 2.2. Select a Checkpoint

Replace the following path with the actual checkpoint you want to evaluate:

```bash
CHECKPOINT="logs/rsl_rl/velocity/<run_name>/model_1000.pt"
```
Verify that the file exists:

```bash
ls -lh "$CHECKPOINT"
```
Alternatively, locate the most recently modified checkpoint:

```bash
CHECKPOINT=$(find logs -type f -name "model_*.pt" \
    -printf '%T@ %p\n' \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-)

echo "$CHECKPOINT"
```
Verify that the selected checkpoint belongs to the intended experiment.

> [!NOTE]
> The newest checkpoint is not necessarily the best policy.
>
> Policy selection should be based on evaluation results, rather than only the number of training iterations.

### 2.3. Execute the Policy

Run the selected checkpoint:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file "$CHECKPOINT" \
    --viewer native \
    --num-envs 1
```
A MuJoCo visualization window should open.

The robot will execute the learned policy without updating its neural network parameters.

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/trained_policy.png"
         alt="MicroDuck executing a trained PPO checkpoint"
         width="800">
</p>

<p align="center">
    <i>Visualization of a trained MicroDuck locomotion policy.</i>
</p>

### 2.4. Visualize Multiple Robots

The same policy can be evaluated in several environments:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file "$CHECKPOINT" \
    --viewer native \
    --num-envs 16
```
This allows the observation of several robot instances under the environment's evaluation configuration.

### 2.5. Compare with Untrained Agents

Execute a zero-action agent:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent zero \
    --viewer native \
    --num-envs 1
```
Execute a random-action agent:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent random \
    --viewer native \
    --num-envs 1
```
Compare these behaviors with the trained policy:

| Agent | Expected Behavior |
| :--- | :--- |
| Zero | No learned corrective actions |
| Random | Uncoordinated movements and possible falls |
| Trained | Learned balance and velocity tracking |

> [!NOTE]
> MJLab playback may generate changing velocity commands
> according to its environment configuration.
>
> Direct ONNX inference, introduced below, allows more
> explicit control of the requested velocities.

---

## 3. Export a Policy to ONNX

The `.pt` checkpoint is associated with the MJLab and RSL-RL training infrastructure.

ONNX provides a portable representation of the policy that can be executed using ONNX Runtime.

### 3.1. Create a Policy Directory

From the MicroDuck RL repository:

```bash
mkdir -p exported_policies
```
Verify the selected checkpoint:

```bash
echo "$CHECKPOINT"
```
If a new terminal has been opened, define the "CHECKPOINT" variable again.

### 3.2. Export the Local Checkpoint

Execute:

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file "$CHECKPOINT" \
    --onnx-file exported_policies/microduck_walking.onnx
```
Verify the generated file:

```bash
ls -lh exported_policies/
```
Expected file:

```text
microduck_walking.onnx
```

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/onnx_export.png"
         alt="Successful export of a MicroDuck policy to ONNX"
         width="750">
</p>

<p align="center">
    <i>Exporting a trained MicroDuck policy to ONNX.</i>
</p>

> [!IMPORTANT]
> Use the official MicroDuck RL export script.
>
> The exported policy must preserve the observation
> normalization and action representation used during training.
>
> Exporting only the neural network weights manually may
> result in a policy that behaves incorrectly during inference.

### 2.3. Export from Weights & Biases







