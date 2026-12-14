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

### 3.3. Export from Weights & Biases

If the experiment was loged using Weights & Biases and its checkpoints are available remotely:

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --wandb-run-path ENTITY/PROJECT/RUN_ID \
    --onnx-file exported_policies/microduck_walking.onnx
```
Replace `ENTITY/PROJECT/RUN_ID` with the actual run path.

To export a specific remote checkpoint, if supported by the installed version:

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --wandb-run-path ENTITY/PROJECT/RUN_ID \
    --checkpoint 1000 \
    --onnx-file exported_policies/microduck_walking_1000.onnx
```

### 3.4. Inspect the ONNX Model

```bash
uv run python - <<'PY'
import onnxruntime as ort

path = "exported_policies/microduck_walking.onnx"

session = ort.InferenceSession(
    path,
    providers=["CPUExecutionProvider"]
)

print("\nExecution providers:")
print(session.get_providers())

print("\nModel inputs:")

for item in session.get_inputs():
    print(item.name, item.shape, item.type)

print("\nModel outputs:")

for item in session.get_outputs():
    print(item.name, item.shape, item.type)

print("\nModel metadata:")
print(session.get_modelmeta().custom_metadata_map)
PY
```
Example output for a compatible 14-action walking policy:

```text
Model inputs:
obs [1, 61] tensor(float)

Model outputs:
actions [1, 14] tensor(float)
```
Input names and batch dimensions may differ depending on the exported policy.

Common MicroDuck feed-forward policy layouts include:

| Observation dimensions | Action dimansions | Layout |
| :---: | :---: | :--- |
| 51 | 14 | Legacy velocity commands |
| 61 | 14 | Unified velocity, head and body commands |
| 65 | 15 | Unified commands including mouth control |

These are version-dependent layouts, not universal requirements for every MicroDuck policy.

Recurrent policies may expose additional inputs and outputs.

> [!IMPORTANT]
> Inspect the actual exported model rather than assuming the dimensions of its observation or action space.

---

## 4. Execute Policies Directly in MuJoCo

MicroDuck RL provides an inference script:

[`scripts/infer_policy.py`](https://github.com/pollen-robotics/microduck_rl/blob/develop/scripts/infer_policy.py)

This script loads the robot model, constructs the policy observations, performs ONNX inference and applies the resulting motor commands.

Unlike MJLab training, this workflow uses standard CPU MuJoCo for physical simulation.

### 4.1. Download a Pretrained Policy

If you have not trained your own policy, download an official pretrained MicroDuck policy.

Available policies:

[MicroDuck Policies — Hugging Face](https://huggingface.co/pollen-robotics/microduck-policies)

Create a directory:

```bash
mkdir -p pretrained_policies
```
For example, download the `velstand.onnx` policy from the versioned policy collection:

```bash
curl -fL \
    https://huggingface.co/pollen-robotics/microduck-policies/resolve/v8/velstand.onnx \
    -o pretrained_policies/velstand.onnx
```
Download the corresponding policy manifest:

```bash
curl -fL \
    https://huggingface.co/pollen-robotics/microduck-policies/resolve/v8/manifest.json \
    -o pretrained_policies/manifest.json
```
Inspect the downloaded files:

```bash
ls -lh pretrained_policies
```

```bash
cat pretrained_policies/manifest.json
```

This policy combines locomotion and standing behavior when receiving zero-velocity commands.

The example uses a fixed policy revision for reproducibility. Check compatibility with your installed simulator and robot model before executing it.

> [!NOTE]
> A pretrained policy may have been trained with a different actuator model, robot configuration or terrain.
>
> For the most reproducible comparison, prefer a policy compatible with your installed MicroDuck RL revision.

### 4.2. Execute a Pretrained Policy

For a compatible unified-command policy:

```bash
uv run scripts/infer_policy.py \
    --walking pretrained_policies/velstand.onnx \
    --new-cmd-obs
```
To start with a forward velocity command:

```bash
uv run scripts/infer_policy.py \
    --walking pretrained_policies/velstand.onnx \
    --new-cmd-obs \
    --lin-vel-x 0.15
```
The robot should attempt to move forward at the requested velocity.

### 4.3. Execute Your Own Trained Policy

For a policy exported in Section 3 that uses the unified command layout:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --lin-vel-x 0.15
```
For an older legacy policy using the 51-dimensional observation layout, omit `--new-cmd-obs`:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --lin-vel-x 0.15
```
Use only the command appropriate for the exported policy.

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/onnx_inference.png"
         alt="ONNX policy inference with MicroDuck in MuJoCo"
         width="800">
</p>

<p align="center">
    <i>MicroDuck executing an exported ONNX policy independently
    of the reinforcement learning training loop.</i>
</p>

### 4.4. Keyboard Control

The official inference script provides interactive keyboard commands.

In the current upstream implementation, keyboard input is captured from the terminal rather than the MuJoCo viewer window.

Click inside the Ubuntu terminal to control MicroDuck.

| Key | Action |
| :---: | :--- |
| Up arrow | Move forward |
| Down arrow | Move backward |
| Left arrow | Move laterally to the left |
| Right arrow | Move laterally to the right |
| A | Rotate left |
| E | Rotate right |
| Space | Set velocity commands to zero |
| H | Toggle head control mode |
| B | Toggle body pose control mode |
| T | Toggle policy inference |
| Q | Quit |

Additional controls are available when the corresponding motor policies are loaded.

Always check the controls printed by your installed script at startup.

> [!NOTE]
> Velocity commands remain active until modified.
>
> Releasing a key does not necessarily stop the robot.
> Press Space in velocity mode to request zero velocity.
>
> T pauses policy inference but may leave the last motor targets active. It is not a stop command.

### 4.5. Execute Different Velocity Commands

Move forward:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --lin-vel-x 0.20
```
Move backward:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --lin-vel-x -0.15
```
Move laterally:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --lin-vel-y 0.10
```
Rotate:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --ang-vel-z 0.50
```
Walk and rotate simultaneously:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --lin-vel-x 0.15 \
    --ang-vel-z 0.50
```
These examples assume a compatible unified-command locomotion policy.

| Argument | Description | Unit |
| :--- | :--- | :--- |
| `--lin-vel-x` | Forward/backward velocity | m/s |
| `--lin-vel-y` | Lateral velocity | m/s |
| `--ang-vel-z` | Rotation around the vertical axis | rad/s |

The requested velocities are commands for the learned policy, not guaranteed robot velocities.

The actual movement depends on policy performance.

### 4.6. Execute Additional Motor Skills

The inference script also supports loading additional
compatible policies.

| Argument | Motor skill | Activation key |
| :--- | :--- | :---: |
| `--walking` | Locomotion | Velocity commands |
| `--standing` | Standing | Policy switching |
| `--ground-pick` | Ground-reaching behavior | G |
| `--sitstand` | Sitting and standing | Y |
| `--kick-left` | Left-foot kick | K |
| `--kick-right` | Right-foot kick | L |
| `--roulade` | Forward roll | R |

For example, after downloading compatible models and
saving them under the following filenames:

```text
pretrained_policies/
├── velstand.onnx
├── ground_pick.onnx
├── kick_left.onnx
└── kick_right.onnx
```

Execute:

```bash
uv run scripts/infer_policy.py \
    --walking pretrained_policies/velstand.onnx \
    --ground-pick pretrained_policies/ground_pick.onnx \
    --kick-left pretrained_policies/kick_left.onnx \
    --kick-right pretrained_policies/kick_right.onnx \
    --new-cmd-obs
```

Press the corresponding keys to activate each skill.

The filenames above are local examples. The actual
downloaded filenames may differ.

<p align="center">
    <img src="../../images/tutorials/rl/01_policy_inference/microduck_skills.png"
         alt="MicroDuck executing different motor skills"
         width="850">
</p>

<p align="center">
    <i>Different pretrained motor policies can be reused
    within the same simulation.</i>
</p>

> [!IMPORTANT]
> Policies must be compatible with the same observation
> layout, actuator configuration and robot model.
>
> The ground-pick skill performs a ground-reaching movement.
> It does not necessarily implement physical object grasping.

---

## 5. Control MicroDuck from Python

The long-term objective of this tutorial series is to control MicroDuck programmatically, without depending on manual keyboard commands.

This will allow us to connect the motor policy to:

- Classical navigation algorithms.
- Visual perception systems.
- Finite-state machines.
- Gymnasium environments.
- High-level reinforcement learning policies.

### 5.1. Understand the Motor Policy Interface

The official inference script contains a class called:

```python
PolicyInference
```
Inspect its methods:

```bash
grep -nE "class PolicyInference|def set_vel_cmd|def infer|def apply_action|def get_observations" \
    scripts/infer_policy.py
```
The following methods are particularly relevant:

| Method | Responsibility |
| :--- | :--- |
| `set_vel_cmd()` | Update the requested robot velocity |
| `get_observations()` | Construct motor policy observations |
| `infer()` | Execute ONNX inference |
| `apply_action()` | Apply the resulting motor action |

These methods provide a starting point for developing our own MicroDuck controller.

### 5.2. Motor Control Loop

```mermaid
flowchart TD

    A["High-level command"]

    B["set_vel_cmd()"]

    C["Read robot observations"]

    D["ONNX inference"]

    E["Apply motor actions"]

    F["Advance MuJoCo physics"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> C
```
The motor policy is evaluated repeatedly while the simulated robot executes its commands.

The current upstream implementation uses:

| Parameter | Value |
| :--- | :--- |
| Physics timestep | 0.005 s |
| Physics frequency | 200 Hz |
| Motor policy frequency | 50 Hz |
| Control timestep | 0.020 s |
| Control decimation | 4 |

For this configuration, the motor policy generates a new action after every four physics steps.

Always verify these values in your installed version.

### 5.3. Create an Automatic Movement Sequence

Instead of immediately rewriting the entire motor controller, create a working copy of the official inference script.

From the MicroDuck RL repository:

```bash
mkdir -p local_examples
```

```bash
cp scripts/infer_policy.py \
    local_examples/automatic_movement.py
```
Open the copied file:

```bash
nano local_examples/automatic_movement.py
```
Locate the main simulation loop:

```python
while viewer.is_running() and not quit_requested:
```
Before this loop, initialize the following variable:

```python
last_command_phase = -1
```
Inside the loop, locate the keyboard input processing:

```python
for key in term.get_keys():
    handle_key(key)
```
Immediately after that block, insert the following code.

Keep the indentation consistent with the surrounding simulation loop.

```python
# Automatic high-level velocity commands.
simualtion_time = float(data.time)

if simulation_time < 2.0:
    phase = 0

elif simulation_time < 7.0:
    phase = 1

elif simulation_time < 11.0:
    phase = 2

elif simulation_time < 16.0:
    phase = 3

elif simulation_time < 20.0:
    phase = 4

else:
    break

# Update the command only when entering a new phase
if phase != last_command_phase:
    commands = [
        (0.0, 0.0, 0.0),
        (0.15, 0.0, 0.0),
        (0.0, 0.0, 0.5),
        (0.15, 0.0, 0.0),
        (0.0, 0.0, 0.0)
    ]

    vx, vy, wz = commands[phase]
    policy.set_vel_cmd(vx, vy, wz)
    last_command_phase = phase
```
Do not remove the original policy inference, actuator updates or MuJoCo physics loop.

This experiment changes only the high-level velocity commands.

Do not use the movement keys during the automatic test, as manual commands could interfere with the sequence.

### 5.4. Execute the Automatic Movement Script

Run:

```bash
uv run python local_examples/automatic_movement.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs
```
Alternatively, use the pretrained policy:

```bash
uv run python local_examples/automatic_movement.py \
    --walking pretrained_policies/velstand.onnx \
    --new-cmd-obs
```

> [!NOTE]
> This is a proposed modification of the official inference script, not a complete Gymnasium environment.
>
> It must be validated against the installed repository revision before further development.

### 5.5. Why This Is Useful for Reinforcement Learning

The predefined command sequence can eventually be replaced by the output of a second learned policy.

For example:

```python
linear_velocity = action[0] * 0.20
angular_velocity = action[1] * 0.50

policy.set_vel_cmd(
    linear_velocity,
    0.0,
    angular_velocity
)
```
The existing motor policy would remain responsibe for joint-level control.

The new reinforcement learning agent would learn which velocity commands are appropriate for the task.

```mermaid
flowchart TD

    A["<b>High-level RL Policy</b><br/>Navigation and decision-making"]

    B["<b>Velocity Command</b><br/>vx · vy · wz"]

    C["<b>Frozen Motor Policy</b><br/>ONNX Inference"]

    D["<b>Joint-level Actions</b>"]

    E["<b>MicroDuck</b><br/>MuJoCo"]

    A --> B
    B --> C
    C --> D
    D --> E
    E -->|Task observations| A

    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A learning
    class B,C,D communication
    class E simulation
```
This hierarchical approach will be explored in the following reinforcement learning tutorials.

---

## 6. Evaluate and Compare Policies

Visual inspection is useful, but it should be complemented with quantitative evaluation.

### 6.1. Inspect Debug Information

Execute:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --lin-vel-x 0.15 \
    --debug
```
Depending on the script version, the terminal provides information such as:

- Robot position and orientation.
- Motor policy observations.
- Joint positions and velocities.
- Neural network actions.
- Applied control signals.
- Current velocity commands.

Recent versions also report achieved velocities compared with the requested commands.

### 6.2. Save Observations and Actions

Create a results directory:

```bash
mkdir -p evaluation_results
```
Execute the automatic movement experiment and save the simulation data:

```bash
uv run python local_examples/automatic_movement.py \
    --walking exported_policies/microduck_walking.onnx \
    --new-cmd-obs \
    --save-csv evaluation_results/microduck_inference.csv
```
Verify the generated file:

```bash
ls -lh evaluation_results/
```
Inspect its first rows:

```bash
head -n 3 evaluation_results/microduck_inference.csv
```
The CSV file contains policy observations and actions.

Additional physical metrics, such as measured linear velocity, fall detection and trajectory length, may require extending the logging implementation.

### 6.3. Plot Motor Actions

Install Matplotlib in the existing environment if it is not already available.

For a temporary additional dependency:

```bash
uv run --with matplotlib python -c \
    "import matplotlib; print(matplotlib.__version__)"
```
Create a file:

```text
local_examples/plot_actions.py
```
Add:

```python
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


CSV_PATH = Path(
    "evaluation_results/microduck_inference.csv"
)


with CSV_PATH.open() as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise RuntimeError("The CSV file contains no data.")


time = np.array([
    float(row["time"])
    for row in rows
])


action_columns = [
    column
    for column in rows[0]
    if column.startswith("action_")
]


actions = np.array([
    [
        float(row[column])
        for column in action_columns
    ]
    for row in rows
])


plt.figure(figsize=(12, 6))

for index, column in enumerate(action_columns):

    plt.plot(
        time,
        actions[:, index],
        label=column,
        linewidth=1
    )


plt.xlabel("Simulation time (s)")
plt.ylabel("Policy action")
plt.title("MicroDuck Motor Policy Actions")

plt.legend(
    fontsize=8,
    ncol=2
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "evaluation_results/motor_actions.png",
    dpi=150
)

plt.show()
```
Execute:

```bash
uv run --with matplotlib python local_examples/plot_actions.py
```

### 6.4. Compare Different Training Checkpoints

Select three checkpoints from the same training experiment.

For example:

```text
model_100.pt
model_500.pt
model_1000.pt
```
Export each checkpoint separately:

```bash
RUN_DIR="logs/rsl_rl/velocity/<run_name>"
```

```bash
for ITERATION in 100 500 1000; do

    uv run scripts/export.py \
        Mjlab-Velocity-Flat-MicroDuck \
        --checkpoint-file "$RUN_DIR/model_${ITERATION}.pt" \
        --onnx-file "exported_policies/walking_${ITERATION}.onnx"

done
```
Replace the run directory and iteration numbers with the actual available checkpoints.

Execute each exported policy using the same automatic movement sequence:

```bash
for ITERATION in 100 500 1000; do

    uv run python local_examples/automatic_movement.py \
        --walking "exported_policies/walking_${ITERATION}.onnx" \
        --new-cmd-obs \
        --save-csv "evaluation_results/inference_${ITERATION}.csv"

done
```
Each simulation will run sequentially.

Keep the robot model, command sequence and actuator configuration consistent across evaluations.

Repeat the tests if the simulator uses stochastic actuator delays or other randomized parameters.

### 6.5. Evaluation Metrics

The following metrics should be considered when evaluating locomotion policies:

| Metric | Desired Evolution |
| :--- | :--- |
| Mean episode reward | Increase under comparable conditions |
| Linear velocity tracking error | Decrease |
| Angular velocity tracking error | Decrease |
| Number of fails | Decrease |
| Episode duration | Increase |
| Foot slip | Decrease |
| Action smoothness | Improve |
| Command tracking accuracy | Increase |

When evaluating policies directly in MuJoCo, prioritize physical behavior and command tracking rather than only the training reward.

A high-reward policy may still fail to follow velocity commands correctly.

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.





