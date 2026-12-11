
# Step 09 — Godot RL Agents

[← Back to the main README](../../README.md)

### Table of Contents

- [1. Overview](#1-overview)
- [2. Installation](#2-installation)
- [3. Train an Example Environment](#3-train-an-example-environment)
- [4. Monitor, Evaluate and Export Policies](#4-monitor-evaluate-and-export-policies)
- [5. Create a Custom Reinforcement Learning Environment](#5-create-a-custom-reinforcement-learning-environment)
- [6. Integration with MicroDuck and ROS 2](#6-integration-with-microduck-and-ros-2)
- [7. Troubleshooting](#7-troubleshooting)
- [8. Completion Checklist](#8-completion-checklist)

---

## 1. Overview

This tutorial introduces Godot RL Agents as the reinforcement learning framework for developing high-level robotic behaviors within MicroDuck-RL-HRI.

[Godot RL Agents](https://github.com/edbeeching/godot_rl_agents) provides an interface between environments implemented in Godot and reinforcement learning algorithms implemented in Python.

In MicroDuck-RL-HRI, Godot RL Agents complements the motor learning infrastructure introduced in Step 04.

While MJLab is used to train physical motor skills, Godot RL Agents will be explored for learning interaction-related behaviors and decision-making strategies.

<p align="center">
    <img src="../images/09_godot_rl/godot_rl_environment.png"
         alt="Godot reinforcement learning environment"
         width="800">
</p>

<p align="center">
    <i>Example reinforcement learning environment implemented in Godot.</i>
</p>

### Integration Architecture

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 400
    padding: 20
    nodeSpacing: 40
    rankSpacing: 45
    curve: linear
---
flowchart TD

    subgraph WINDOWS["Windows Host"]

        A["<b>Stable Baselines3</b><br/>PPO Training"]

        B["<b>Godot RL Agents</b><br/>TCP Communication"]

        C["<b>Godot Environment</b><br/>Observations · Actions · Rewards"]

        D["<b>ROSBridge Client</b><br/>GDScript · WebSocket"]

        A <--> B
        B <--> C
        C <--> D

    end

    subgraph WSL["Ubuntu WSL2"]

        E["<b>ROSBridge</b><br/>WebSocket Server"]

        F["<b>ROS 2</b><br/>Communication Layer"]

        G["<b>MicroDuck Motor Policy</b><br/>ONNX Inference"]

        H["<b>MuJoCo</b><br/>Physical Simulation"]

        E <--> F
        F <--> G
        G <--> H

    end

    D <-->|Commands and Robot State| E

    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef application fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A,G learning
    class C application
    class B,D,E,F communication
    class H simulation
```

> [!NOTE]
> The complete hierarchical architecture is a proposed
> MicroDuck-RL-HRI research extension.
>
> Installing Godot RL Agents does not automatically connect
> reinforcement learning with MicroDuck or ROS 2.

---

## 2. Installation

### 2.1. Verify Python

Open Windows PowerShell:

```powershell
py --list
```

Verify Python 3.12:

```powershell
py -3.12 --version
```

Expected output:

```text
Python 3.12.x
```

If Python is unavailable, download it from:

[Python Downloads](https://www.python.org/downloads/)

Use a Python version supported by the selected Godot RL
Agents and PyTorch releases.

### 2.2. Prepare the Windows Workspace

Navigate to the Windows checkout of MicroDuck-HRI:

```powershell
cd "$HOME\Documents\RL_HRI\MicroDuck-RL-HRI"
```

Adjust this path if the repository is stored elsewhere.

Create the external repository directory if necessary:

```powershell
New-Item -ItemType Directory -Force external
```

### 2.3. Create a Python Virtual Environment

From the MicroDuck-RL-HRI repository root:

```powershell
py -3.12 -m venv .venv
```

Verify the virtual environment:

```powershell
.\.venv\Scripts\python.exe --version
```

Upgrade pip:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Activating the environment is optional.

To activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

The terminal prompt should display something similar to:

```text
(.venv) PS C:\Users\username\...\MicroDuck-RL-HRI>
```

> [!TIP]
> Throughout this tutorial, Python commands use the virtual
> environment executable directly.
>
> This avoids PowerShell execution policy problems associated
> with virtual environment activation.

### 2.4. Install Godot RL Agents

Install Godot RL Agents with Stable Baselines3 support:

```powershell
.\.venv\Scripts\python.exe -m pip install "godot-rl[sb3]" tensorboard
```

Verify the installed packages:

```powershell
.\.venv\Scripts\python.exe -m pip show godot-rl
```

```powershell
.\.venv\Scripts\python.exe -m pip show stable-baselines3
```

Check dependency consistency:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Verify Python imports:

```powershell
.\.venv\Scripts\python.exe -c "import godot_rl; import stable_baselines3; import torch; print('Installation successful')"
```

Expected output:

```text
Installation successful
```

Check the installed PyTorch configuration:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

> [!NOTE]
> GPU acceleration is not mandatory for the initial Godot
> RL Agents experiments.
>
> Small observation spaces and multilayer perceptron policies
> can often be trained efficiently using the CPU.
>
> CUDA access inside Ubuntu does not automatically configure
> CUDA-enabled PyTorch inside Windows.

<p align="center">
    <img src="../images/09_godot_rl/python_installation.png"
         alt="Successful Godot RL Agents Python installation"
         width="750">
</p>

<p align="center">
    <i>Verification of the Windows reinforcement learning environment.</i>
</p>

### 2.5. Download the Godot RL Agents Repository

From the MicroDuck-RL-HRI repository root:

```powershell
git clone https://github.com/edbeeching/godot_rl_agents.git external/godot_rl_agents
```

If the repository already exists, reuse the existing directory.

Verify the downloaded repository:

```powershell
Get-ChildItem external\godot_rl_agents
```

The repository contains training examples, wrappers and
technical documentation.

The following training script will be used throughout
this tutorial:

```text
external/godot_rl_agents/examples/stable_baselines3_example.py
```

Inspect its available arguments:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --help
```

> [!IMPORTANT]
> The installed Python package and the downloaded training
> script must be compatible.
>
> If an import error occurs, select a matching upstream release
> or install the downloaded repository into the virtual environment.

An alternative installation using the local repository is:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".\external\godot_rl_agents[sb3]"
```

Use this alternative when developing against the downloaded
source code or resolving version compatibility problems.

### 2.6. Install the Godot Plugin

Open the MicroDuck-RL-HRI Godot project:

```text
godot/MicroDuck_RL_HRI/project.godot
```

Inside the Godot editor:

1. Open the **AssetLib** tab.
2. Search for `Godot RL Agents`.
3. Select the compatible plugin release.
4. Click **Download**.
5. Install the plugin files.
6. Open **Project → Project Settings → Plugins**.
7. Enable the Godot RL Agents plugin.

Avoid overwriting existing project documentation or license
files when importing the addon.

<p align="center">
    <img src="../images/09_godot_rl/asset_library.png"
         alt="Godot RL Agents plugin in the Godot Asset Library"
         width="800">
</p>

<p align="center">
    <i>Godot RL Agents plugin installation through the Asset Library.</i>
</p>

<p align="center">
    <img src="../images/09_godot_rl/plugin_enabled.png"
         alt="Godot RL Agents plugin enabled in Project Settings"
         width="800">
</p>

<p align="center">
    <i>Godot RL Agents enabled in the project configuration.</i>
</p>

Alternatively, the plugin can be downloaded from its
upstream repository:

[Godot RL Agents Plugin](https://github.com/edbeeching/godot_rl_agents_plugin)

Follow the installation instructions corresponding to
the selected plugin version.

### 2.7. Verify the Godot Plugin

Inside a Godot scene, open the **Add Child Node** dialog.

Search for:

```text
AIController3D
```

Also search for:

```text
Sync
```

The corresponding plugin nodes should be available.

The installed addon will normally be stored inside:

```text
res://addons/
```

> [!IMPORTANT]
> Record the Python package version, Godot version and
> plugin revision before starting research experiments.

---

## 3. Train an Example Environment

Before developing a custom MicroDuck environment, verify that Godot RL Agents and Stable Baseline3 can communicate successfully using an official example.

### 3.1. Download an Example Environment

From the MicroDuck-RL-HRI repository root:

```powershell
.\.venv\Scripts\gdrl.env_from_hub.exe `
    -r edbeeching/godot_rl_JumperHard
```

This command downloads an example reinforcement learning
environment from Hugging Face.

Other examples may include:

| Environment | Task |
| :--- | :--- |
| JumperHard | Navigate an obstacle-based environment |
| BallChase | Follow a moving target |
| Racer | Learn vehicle navigation |
| FlyBy | Learn flight-related control |

Available examples and supported platforms depend on the
upstream release.

Additional environments are available at:

[Godot RL Agents Example Environments](https://github.com/edbeeching/godot_rl_agents_examples)

### 3.2. Locate the Windows Executable

Find the downloaded example executable:

```powershell
Get-ChildItem .\examples -Recurse -Filter "*.exe"
```

Locate the Windows executable corresponding to the
JumperHard environment.

For example, the path may resemble:

```text
examples/godot_rl_JumperHard/bin/JumperHard.exe
```

Use the actual downloaded path rather than assuming
that every release uses the same filename.

If the downloaded example does not contain a compatible
Windows executable, import its Godot source project
and use the editor-based training method described below.

### 3.3. Run the First Training Experiment

Set the executable path:

```powershell
$EnvPath = ".\examples\godot_rl_JumperHard\bin\JumperHard.exe"
```

Adjust it according to the previous step.

Verify that it exists:

```powershell
Test-Path $EnvPath
```

Expected output:

```text
True
```

Launch a small training experiment:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --env_path="$EnvPath" `
    --timesteps=2000 `
    --experiment_name=godot_smoke_test `
    --viz
```

| Parameter | Description |
| :--- | :--- |
| `--env_path` | Path to the exported Godot environment |
| `--timesteps` | Number of requested training transitions |
| `--experiment_name` | Experiment identifier |
| `--viz` | Display the running environment |

The Python training script should launch the exported
Godot environment and establish communication with it.

The terminal should display information about the
reinforcement learning process.

<p align="center">
    <img src="../images/09_godot_rl/jumper_training.png"
         alt="JumperHard environment during reinforcement learning"
         width="800">
</p>

<p align="center">
    <i>Initial reinforcement learning experiment using an official environment.</i>
</p>

> [!NOTE]
> The initial 2,000-timestep experiment is intended to
> verify the training infrastructure.
>
> It is not expected to produce a fully trained agent.
> The actual number of executed transitions may be slightly
> larger because PPO collects complete rollouts.

### 3.4. Train Directly from the Godot Editor

Training can also be performed without exporting the
Godot project.

Import the downloaded example project using the
Godot Project Manager.

Locate its `project.godot` file:

```powershell
Get-ChildItem .\examples -Recurse -Filter "project.godot"
```

Open the appropriate example in Godot.

If the example contains C# components, use Godot .NET
and its compatible .NET SDK.

Start the Python trainer from PowerShell:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --timesteps=2000 `
    --experiment_name=editor_smoke_test
```

Then run the appropriate training scene in Godot.

Depending on the example, use `F5` for the main training
scene or `F6` for the selected scene.

The Godot Sync node establishes communication with
the Python training process.

### 3.5. Run a Longer Training Experiment

After completing the smoke test:

```powershell
New-Item -ItemType Directory -Force trained_models
```

Execute:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --env_path="$EnvPath" `
    --timesteps=100000 `
    --experiment_name=jumper_baseline `
    --save_model_path=trained_models/jumper.zip
```

Without `--viz`, exported environments can normally
run without displaying a graphical window.

This may improve training throughput.

### 3.6. Training Parameters

The official Stable Baselines3 example provides
configurable training parameters.

| Parameter | Purpose |
| :--- | :--- |
| `--timesteps` | Requested training transitions |
| `--seed` | Random seed |
| `--learning_rate` | PPO learning rate |
| `--n_steps` | Rollout length |
| `--batch_size` | Optimization mini-batch size |
| `--n_parallel` | Number of exported environment processes |
| `--speedup` | Simulation acceleration |
| `--action_repeat` | Number of physics frames between agent decisions |
| `--save_model_path` | Final SB3 model path |
| `--save_checkpoint_frequency` | Periodic checkpoint frequency |
| `--onnx_export_path` | ONNX export path |

Inspect the installed script before using additional
arguments:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --help
```

---

## 4. Monitor, Evaluate and Export Policies

### 4.1. Monitor Training with TensorBoard

Open another Windows PowerShell terminal.

Navigate to the MicroDuck-RL-HRI repository:

```powershell
cd "$HOME\Documents\RL_HRI\MicroDuck-RL-HRI"
```
Launch TensorBoard:

```powershell
.\.venv\Scripts\tensorboard.exe `
    --logdir logs/sb3 `
    --host 127.0.0.1 `
    --port 6006
```

Open the following address in a browser:

```text
http://localhost:6006
```

TensorBoard may display:

- Mean episode reward.
- Mean episode length.
- Policy loss.
- Value function loss.
- Entropy.
- Learning rate.
- Training throughput.

<p align="center">
    <img src="../images/09_godot_rl/tensorboard.png"
         alt="TensorBoard monitoring of Godot reinforcement learning"
         width="850">
</p>

<p align="center">
    <i>Training metrics generated by Stable Baselines3.</i>
</p>

If the logging directory differs, locate the generated
TensorBoard event files:

```powershell
Get-ChildItem .\logs -Recurse -Filter "events.out.tfevents.*"
```

### 4.2. Save Training Checkpoints

Create a new experiment with periodic checkpoint saving:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --env_path="$EnvPath" `
    --timesteps=100000 `
    --save_checkpoint_frequency=20000 `
    --save_model_path=trained_models/jumper_checkpointed.zip `
    --experiment_name=jumper_checkpoint_experiment
```

Use a unique experiment name when enabling checkpoint
saving to avoid overwriting previous experiments.

Locate saved models:

```powershell
Get-ChildItem . -Recurse -Filter "*.zip"
```

### 4.3. Evaluate a Trained Policy

Load the previously trained model in inference mode:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --env_path="$EnvPath" `
    --resume_model_path=trained_models/jumper.zip `
    --inference `
    --timesteps=5000 `
    --viz
```

The environment should execute the loaded policy
without performing further learning updates.

Compare its behavior with the initial untrained agent.

### 4.4. Resume Training

To continue training from a saved model:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --env_path="$EnvPath" `
    --resume_model_path=trained_models/jumper.zip `
    --timesteps=100000 `
    --save_model_path=trained_models/jumper_extended.zip `
    --experiment_name=jumper_extended
```

The requested timesteps represent additional training
experience in compatible versions of the official script.

### 4.5. Export a Policy to ONNX

Train and export a policy:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --env_path="$EnvPath" `
    --timesteps=100000 `
    --experiment_name=jumper_onnx `
    --save_model_path=trained_models/jumper_onnx.zip `
    --onnx_export_path=trained_models/jumper.onnx
```

Verify the exported files:

```powershell
Get-ChildItem .\trained_models
```

Expected files include:

```text
jumper_onnx.zip
jumper.onnx
```

### 4.6. Execute an ONNX Policy in Godot

Godot RL Agents provides experimental support for
executing exported ONNX policies inside compatible
Godot projects.

For the built-in ONNX inference workflow:

1. Open the project using Godot .NET.
2. Verify that the compatible ONNX-enabled plugin is installed.
3. Copy the exported ONNX model into the project.
4. Select the Sync node.
5. Configure the ONNX model path in the Inspector.
6. Configure inference according to the plugin documentation.
7. Run the environment.

A proposed policy location is:

```text
res://assets/policies/jumper.onnx
```

> [!NOTE]
> The built-in ONNX inference workflow may require additional
> C# dependencies and a compatible plugin release.
>
> External Python inference remains a valid alternative.

---

## 5. Create a Custom Reinforcement Learning Environment

Before connecting reinforcement learning to MicroDuck,
create a simple independent Godot environment.

The first objective is to train a simulated agent to
approach a target in a bounded environment.

This environment provides a starting point for future
target following and social navigation experiments.

### 5.1. Task Definition

The agent must learn to move towards a target while
remaining inside the environment boundaries.

| Component | Definition |
| :--- | :--- |
| Agent | Simplified robot representation |
| Environment | Flat bounded arena |
| Target | Randomly positioned object |
| Observations | Relative target position and agent position |
| Actions | Movement along the X and Z axes |
| Reward | Progress towards the target |
| Success condition | Agent reaches the target |
| Failure condition | Agent leaves the arena |
| Time limit | Maximum number of physics steps |

This environment does not use MicroDuck's physical
dynamics or motor policies.

It is intended exclusively to verify custom reinforcement
learning functionality.

### 5.2. Create the Training Scene

Inside the MicroDuck-RL-HRI Godot project, create:

```text
res://scenes/environments/target_reaching.tscn
```

Use the following scene tree:

```text
TargetReaching (Node3D)
├── Ground (MeshInstance3D)
├── Target (MeshInstance3D)
├── Agent (Node3D)
│   ├── RobotMesh (MeshInstance3D)
│   └── AIController3D
├── Camera3D
├── DirectionalLight3D
└── Sync
```

Recommended initial configuration:

| Node | Configuration |
| :--- | :--- |
| Ground | PlaneMesh, size 10 × 10 |
| Target | SphereMesh with a visible material |
| RobotMesh | BoxMesh or another simple geometry |
| Camera3D | Elevated view of the entire arena |
| DirectionalLight3D | General scene illumination |
| Sync | Godot RL Agents synchronization node |

Set the target and robot mesh slightly above the ground
so that they remain visible during movement.

<p align="center">
    <img src="../images/09_godot_rl/target_reaching_scene.png"
         alt="Custom target reaching reinforcement learning environment"
         width="850">
</p>

<p align="center">
    <i>Proposed target-reaching environment inside the Godot editor.</i>
</p>

### 5.3. Implement the AI Controller

Select the `AIController3D` node.

Use **Extend Script** to create:

```text
res://scripts/rl/target_controller.gd
```

Add the following code:

```gdscript
extends AIController3D

var movement: Vector2 = Vector2.ZERO


func get_obs() -> Dictionary:

    var agent: Node3D = get_parent() as Node3D

    var target: Node3D = \
        agent.get_parent().get_node("Target") as Node3D

    var relative_position: Vector3 = \
        target.global_position - agent.global_position

    return {
        "obs": [
            relative_position.x / 10.0,
            relative_position.z / 10.0,
            agent.position.x / 5.0,
            agent.position.z / 5.0
        ]
    }


func get_reward() -> float:

    return reward


func get_action_space() -> Dictionary:

    return {
        "movement": {
            "size": 2,
            "action_type": "continuous"
        }
    }


func set_action(action) -> void:

    movement = Vector2(
        clampf(float(action["movement"][0]), -1.0, 1.0),
        clampf(float(action["movement"][1]), -1.0, 1.0)
    )

    movement = movement.limit_length(1.0)
```

The controller defines:

- A four-dimensional observation vector.
- Two continuous movement actions.
- Access to the accumulated reward.

If the Sync node cannot locate the controller, verify
that `AIController3D` belongs to the `AGENT` group.

### 5.4. Implement Agent Movement and Episode Management

Select the `Agent` node and attach a script:

```text
res://scripts/rl/target_agent.gd
```

Add the following code:

```gdscript
extends Node3D

@export var movement_speed: float = 2.0
@export var arena_limit: float = 5.0
@export var target_radius: float = 0.4
@export var max_episode_steps: int = 600

@onready var controller = $AIController3D
@onready var target: Node3D = $"../Target"

var previous_distance: float = 0.0
var episode_steps: int = 0


func _ready() -> void:

    controller.init(self)

    reset_environment()


func _physics_process(delta: float) -> void:

    if controller.needs_reset:

        reset_environment()
        controller.reset()

        return

    if controller.done:
        return

    var movement: Vector2 = controller.movement

    position.x += movement.x * movement_speed * delta

    position.z += movement.y * movement_speed * delta

    episode_steps += 1

    var current_distance: float = distance_to_target()

    var progress: float = \
        previous_distance - current_distance

    controller.reward += progress

    # Small time penalty.
    controller.reward -= 0.001

    previous_distance = current_distance

    if current_distance <= target_radius:

        controller.reward += 5.0

        finish_episode()

        return

    if absf(position.x) > arena_limit or \
        absf(position.z) > arena_limit:

        controller.reward -= 2.0

        finish_episode()

        return

    if episode_steps >= max_episode_steps:

        finish_episode()


func distance_to_target() -> float:

    var relative_position: Vector3 = \
        target.global_position - global_position

    return Vector2(
        relative_position.x,
        relative_position.z
    ).length()


func finish_episode() -> void:

    controller.done = true
    controller.needs_reset = true


func reset_environment() -> void:

    position = Vector3.ZERO

    var target_position: Vector2

    # Keep the initial target sufficiently far from the agent.
    while true:

        target_position = Vector2(
            randf_range(-4.0, 4.0),
            randf_range(-4.0, 4.0)
        )

        if target_position.length() >= 1.0:
            break

    target.position = Vector3(
        target_position.x,
        target.position.y,
        target_position.y
    )

    controller.movement = Vector2.ZERO

    episode_steps = 0

    previous_distance = distance_to_target()
```

The script implements:

1. Agent movement.
2. Progress-based rewards.
3. Target success detection.
4. Arena boundary detection.
5. Episode time limits.
6. Environment resets.

The reset and termination behavior follows the interface
used in the official custom environment tutorial.

Verify these methods against the installed plugin version,
particularly when using different action-repeat settings.

### 5.5. Reward Configuration

The proposed reward function consists of:

| Event | Reward |
| :--- | :--- |
| Progress towards target | Positive distance reduction |
| Movement away from target | Negative distance reduction |
| Each physics step | `-0.001` |
| Target reached | `+5.0` |
| Arena boundary exceeded | `-2.0` |

These values are initial experimental settings rather
than optimized hyperparameters.

### 5.6. Configure the Sync Node

Select the Sync node inside the training scene.

Use conservative initial settings:

| Parameter | Initial Value |
| :--- | :--- |
| Speed Up | 1 |
| Action Repeat | 1 |
| Training Mode | External Python training |

The exact property names depend on the installed plugin
version.

Ensure that the Sync node is active and that the
AIController3D node can be discovered.

<p align="center">
    <img src="../images/09_godot_rl/sync_configuration.png"
         alt="Godot RL Agents Sync node configuration"
         width="750">
</p>

<p align="center">
    <i>Initial synchronization settings for the custom environment.</i>
</p>

### 5.7. Train the Custom Environment

Open Windows PowerShell and navigate to MicroDuck-RL-HRI.

Execute:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --timesteps=2000 `
    --experiment_name=target_reaching_smoke_test
```

Open the target-reaching scene in Godot and press `F6`.

Verify that:

- Python connects to Godot.
- The observation space is detected.
- The action space is detected.
- The agent moves.
- Rewards are generated.
- Episodes terminate and reset.

Once the smoke test succeeds, execute a longer experiment:

```powershell
.\.venv\Scripts\python.exe `
    external\godot_rl_agents\examples\stable_baselines3_example.py `
    --timesteps=100000 `
    --experiment_name=target_reaching_baseline `
    --save_model_path=trained_models/target_reaching.zip
```

Run the target-reaching scene again.

### 5.8. Evaluate the Learned Behavior

After training, evaluate whether the agent:

- Moves towards targets consistently.
- Reaches targets from different initial positions.
- Avoids leaving the arena.
- Reduces the number of steps required to reach a target.
- Generalizes to previously unseen target locations.

Suggested evaluation metrics include:

| Metric | Description |
| :--- | :--- |
| Success rate | Percentage of targets reached |
| Mean episode reward | Average accumulated reward |
| Time to target | Time required to reach the target |
| Path length | Distance traveled by the agent |
| Boundary violations | Episodes ending outside the arena |

These metrics can be added to a dedicated evaluation
implementation in future development.

> [!IMPORTANT]
> This custom environment is a proposed MicroDuck-HRI
> baseline and requires validation before being used
> in scientific experiments.

---

## 6. Integration with MicroDuck and ROS 2

After verifying Godot RL Agents independently, the next
objective is to connect high-level learned behaviors
with the MicroDuck motor control infrastructure.

This section defines the intended integration strategy.

### 6.1. Hierarchical Control Architecture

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

    A["<b>Interaction Environment</b><br/>Human · Objects · Game State"]

    A --> B["<b>Godot RL Agent</b><br/>High-Level Behavior Selection"]

    B --> C["<b>Behavior Controller</b><br/>Velocity and Skill Commands"]

    C --> D["<b>ROSBridge and ROS 2</b>"]

    D --> E["<b>MicroDuck Motor Policy</b><br/>Previously Trained with MJLab"]

    E --> F["<b>MicroDuck Simulation</b><br/>MuJoCo"]

    F --> G["<b>Robot State</b><br/>Pose · Joint States · Sensors"]

    G --> D

    D --> H["<b>Observation and Reward Manager</b>"]

    H --> B

    classDef interaction fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A,C interaction
    class B,E,H learning
    class D,G communication
    class F simulation
```

The high-level agent should not directly generate
individual motor commands for every MicroDuck joint.

Instead, it should request movements that are supported
by an existing low-level motor policy.

### 6.2. Reuse the Existing ROSBridge Client

The communication scripts developed in Step 08 can
be reused:

```text
res://scripts/communication/rosbridge_client.gd
res://scripts/robot/robot_state.gd
```

The keyboard controller should be disabled while the
reinforcement learning controller is active.

Otherwise, both controllers may publish conflicting
velocity commands.

The reinforcement learning action interface can eventually
replace manual keyboard commands.

```text
Keyboard Controller ──┐
                      ├── ROSBridge Client ── ROS 2
RL Controller ────────┘
```

Only one controller should have authority over the
robot at a time.

### 6.3. Define High-Level Actions

A possible continuous action space is:

| Action | Description |
| :--- | :--- |
| Action 0 | Normalized forward velocity |
| Action 1 | Normalized angular velocity |

Both actions can be represented within the interval:

```text
[-1, 1]
```

They must subsequently be scaled to the supported
velocity range of the MicroDuck motor policy.

For example:

```gdscript
var linear_velocity: float = action[0] * 0.2
var angular_velocity: float = action[1] * 0.3
```

These are illustrative simulation test limits.

The actual limits must be obtained from the active
MicroDuck policy configuration.

### 6.4. Publish Reinforcement Learning Actions

Create a proposed high-level command adapter:

```text
res://scripts/rl/microduck_action_adapter.gd
```

Add the following code:

```gdscript
class_name MicroDuckActionAdapter
extends Node

@export var max_linear_speed: float = 0.2
@export var max_angular_speed: float = 0.3

@export var rosbridge: ROSBridgeClient

const CMD_TOPIC: String = "/cmd_vel"
const CMD_TYPE: String = "geometry_msgs/msg/Twist"

var publisher_requested: bool = false


func _ready() -> void:

    if rosbridge == null:

        push_error("ROSBridge client has not been assigned.")

        return

    rosbridge.connected.connect(_on_connected)
    rosbridge.disconnected.connect(_on_disconnected)

    if rosbridge.is_connected_to_rosbridge():

        _on_connected()


func _on_connected() -> void:

    publisher_requested = rosbridge.advertise(
        CMD_TOPIC,
        CMD_TYPE
    )


func _on_disconnected() -> void:

    publisher_requested = false


func execute_action(action: Vector2) -> bool:

    if rosbridge == null or not publisher_requested:
        return false

    if not rosbridge.is_connected_to_rosbridge():
        return false

    if not action.is_finite():
        return stop_robot()

    var linear_x: float = \
        clampf(action.x, -1.0, 1.0) * max_linear_speed

    var angular_z: float = \
        clampf(action.y, -1.0, 1.0) * max_angular_speed

    return rosbridge.publish(
        CMD_TOPIC,
        {
            "linear": {
                "x": linear_x,
                "y": 0.0,
                "z": 0.0
            },
            "angular": {
                "x": 0.0,
                "y": 0.0,
                "z": angular_z
            }
        }
    )


func stop_robot() -> bool:

    if rosbridge == null:
        return false

    if not rosbridge.is_connected_to_rosbridge():
        return false

    return rosbridge.publish(
        CMD_TOPIC,
        {
            "linear": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0
            },
            "angular": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0
            }
        }
    )
```

This script converts normalized reinforcement learning
actions into compatible ROS 2 velocity messages.

Assign the existing ROSBridge node to the exported
`rosbridge` property using the Godot Inspector.

> [!IMPORTANT]
> Verify that `/cmd_vel` uses `geometry_msgs/msg/Twist`
> in the installed MicroDuck ROS 2 integration.
>
> This adapter is only a proposed communication component.
> It is not a complete reinforcement learning environment
> or a safety controller.

### 6.5. Define Robot Observations

The existing robot state subscriber provides access
to joint information.

A complete interaction learning environment may
require additional observations:

| Observation | Potential Source |
| :--- | :--- |
| Joint positions | `/joint_states` |
| Joint velocities | `/joint_states` |
| Robot base position | Odometry or TF |
| Robot orientation | Odometry, TF or IMU |
| Target position | Godot or synchronized external state |
| Distance to target | Computed from synchronized positions |
| Human position | Simulated or perception system |
| Human gaze | Future gaze estimation module |
| Interaction state | Godot game manager |
| Previous action | Reinforcement learning controller |

The exact ROS 2 topic names must be verified:

```bash
pixi run ros2 topic list -t
```

Execute this command inside the MicroDuck ROS 2
Pixi environment in Ubuntu.

> [!NOTE]
> Joint states alone are insufficient to determine
> the global position of MicroDuck.
>
> Base pose information is required for navigation
> and target-reaching rewards.

### 6.6. Synchronize Reinforcement Learning Steps

The communication between Godot and MuJoCo introduces
an additional synchronization requirement.

A reinforcement learning transition must associate:

1. The current robot observation.
2. The selected high-level action.
3. A defined physical execution interval.
4. The resulting robot observation.
5. The corresponding reward.
6. The termination status.

```mermaid
sequenceDiagram

    participant RL as Godot RL Agent
    participant G as Godot Environment
    participant R as ROSBridge / ROS 2
    participant M as MuJoCo

    RL->>G: Select action
    G->>R: Publish velocity command
    R->>M: Execute motor policy

    Note over M: Advance physical simulation

    M-->>R: Updated robot state
    R-->>G: Updated observation

    Note over G: Calculate reward and termination

    G-->>RL: Observation, reward and done
```

The diagram represents the intended synchronized
training loop.

A complete implementation must ensure that:

- Observations correspond to the correct action.
- Robot state messages are sufficiently recent.
- Actions are held for a defined physical interval.
- Delayed messages are handled correctly.
- Communication failures terminate or suspend the episode.
- Reset operations complete before training resumes.

Simply publishing `/cmd_vel` inside `set_action()` is
not sufficient to guarantee correct RL transitions.

### 6.7. Simulation Reset

Unlike an independent Godot environment, MicroDuck's
physical state is maintained inside MuJoCo.

Resetting the Godot scene does not automatically reset
the simulated robot.

A complete external reinforcement learning environment
requires a reset interface capable of resetting:

- Robot base position.
- Robot orientation.
- Joint configuration.
- Motor policy state or observation history.
- Movement commands.
- Episode counters.
- Environment objects where applicable.

Inspect the available ROS 2 services:

```bash
pixi run ros2 service list -t
```

If the upstream integration provides an appropriate
simulation reset service, inspect its interface before
using it.

Otherwise, a dedicated reset mechanism must be implemented
inside the simulation integration.

> [!WARNING]
> Do not start automatic reinforcement learning against
> the external MicroDuck simulation until episode resets
> and transition synchronization are functional.
>
> Reloading the Godot scene alone is not a valid external
> environment reset.

### 6.8. Simulation Speed and Parallel Environments

Godot RL Agents can accelerate its own environments
and launch multiple environment processes.

However, MuJoCo runs independently inside the
MicroDuck ROS 2 integration.

Increasing Godot's simulation speed does not automatically
increase MuJoCo's execution speed.

For the first external integration experiments:

| Parameter | Recommended Initial Setting |
| :--- | :--- |
| Parallel environments | 1 |
| Godot speedup | 1 |
| External MicroDuck instances | 1 |
| Control mode | Single active controller |
| Simulation reset | Explicit synchronized reset |
| Observation source | Verified ROS 2 state |
| Physical execution | Controlled or measured interval |

Multiple independent MicroDuck environments would require
additional isolation mechanisms, such as:

- Separate simulation instances.
- Independent ROS namespaces or domains.
- Independent command and state topics.
- Separate policy execution processes.
- Isolated reset interfaces.
- Appropriate communication routing.

These mechanisms remain future development work.

---

## 7. Troubleshooting

### 7.1. Python Launcher Not Found

Possible error:

```text
py: The term 'py' is not recognized
```

Verify that Python is installed on Windows.

Execute:

```powershell
python --version
```

Alternatively, reinstall Python with its Windows
launcher or use the full Python executable path.

Do not install the Ubuntu `pythonpy` package to resolve
a Windows Python launcher problem.

### 7.2. PowerShell Blocks Virtual Environment Activation

Possible error:

```text
Activate.ps1 cannot be loaded because running scripts
is disabled on this system.
```

Activation is not required.

Use the virtual environment executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

Install dependencies using:

```powershell
.\.venv\Scripts\python.exe -m pip install "godot-rl[sb3]"
```

### 7.3. Git Clone Directory Already Exists

Possible error:

```text
fatal: destination path 'godot_rl_agents' already exists
and is not an empty directory.
```

Inspect the existing repository:

```powershell
git -C external/godot_rl_agents status
```

If the repository is valid, reuse it.

Do not delete the directory without checking for
local modifications or experimental results.

### 7.4. Python Cannot Import Godot RL Agents

Verify the active Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip show godot-rl
```

Verify dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

If necessary, reinstall the package:

```powershell
.\.venv\Scripts\python.exe -m pip install "godot-rl[sb3]"
```

If the upstream example requires functions that are
not available in the installed package, use a matching
release or install the downloaded source repository.

### 7.5. Godot RL Agents Plugin Does Not Appear

Verify that:

- The addon was installed inside the Godot project.
- The correct project is open.
- The plugin version supports the installed Godot release.
- The plugin is enabled in Project Settings.
- The addon contains its `plugin.cfg` file.

Restart the Godot editor if necessary.

### 7.6. AIController3D or Sync Node Is Missing

Verify that the plugin is enabled.

Check the Godot Output panel for plugin parsing errors.

If the Sync node reports that no agents are available,
verify that the controller belongs to the `AGENT` group.

### 7.7. Python Waits for Godot Indefinitely

Verify that:

- The Python training script is running.
- The intended training scene is open.
- The scene contains a Sync node.
- The correct scene has been executed.
- Python and Godot use compatible communication settings.
- Both processes use the same TCP port.

The default Godot RL Agents training port is commonly
`11008`.

Check whether the port is listening:

```powershell
Get-NetTCPConnection -LocalPort 11008 `
    -ErrorAction SilentlyContinue
```

Verify the actual port in the selected plugin and
training configuration.

### 7.8. ROSBridge and Godot RL Agents Port Confusion

The framework uses two independent communication
interfaces.

| Interface | Typical Port | Purpose |
| :--- | :--- | :--- |
| ROSBridge | 9090 | Godot ↔ ROS 2 |
| Godot RL Agents | 11008 | Python ↔ Godot |
| TensorBoard | 6006 | Training visualization |

A successful ROSBridge connection does not guarantee
that the Godot RL Agents TCP connection is working.

### 7.9. Example Requires Godot .NET

If Godot reports missing C# functionality or
.NET-related errors, verify whether the downloaded
example requires the .NET edition.

Install:

- A compatible Godot .NET release.
- The corresponding .NET SDK.

Alternatively, select a GDScript-only environment
that supports the Standard edition.

### 7.10. Agent Does Not Learn

Verify that:

- Observations contain useful information.
- Observation dimensions remain constant.
- Actions are applied correctly.
- Rewards change according to agent behavior.
- Success and failure conditions are detected.
- Episodes reset correctly.
- Training runs for sufficient timesteps.

For initial debugging, visualize the environment
rather than training without rendering.

### 7.11. MicroDuck Does Not Respond to RL Agents

Disable the reinforcement learning controller.

Return to the manual control tests from Step 08.

Verify the command topic in Ubuntu:

```bash
pixi run ros2 topic echo /cmd_vel
```

Check whether:

- The ROSBridge connection is established.
- The motor policy is active.
- Velocity commands reach ROS 2.
- The robot responds to direct ROS 2 commands.
- No keyboard controller is overriding RL actions.
- The velocity range is compatible with the policy.

Do not attempt to solve an underlying communication
problem by modifying PPO hyperparameters.

### 7.12. External Training Episodes Do Not Reset

Verify that the reset operation affects the physical
MicroDuck simulation rather than only the Godot scene.

If no compatible reset interface is available, stop
external training and implement the required simulation
reset mechanism.

---

## 8. Completion Checklist

### Installation

- [ ] Windows Python environment has been created.
- [ ] Godot RL Agents has been installed.
- [ ] Stable Baselines3 has been installed.
- [ ] Python dependencies are compatible.
- [ ] The upstream repository has been downloaded.
- [ ] The Godot plugin has been installed and enabled.
- [ ] AIController3D and Sync nodes are available.

### Reinforcement Learning Verification

- [ ] An official example environment has been downloaded.
- [ ] Python establishes communication with Godot.
- [ ] An initial training smoke test completes successfully.
- [ ] Training metrics are generated.
- [ ] TensorBoard displays the experiment.
- [ ] A trained policy can be saved.
- [ ] A saved policy can be evaluated.
- [ ] ONNX export has been tested if required.

### Custom Environment

- [ ] A target-reaching training scene has been created.
- [ ] Observations have been defined.
- [ ] The action space has been defined.
- [ ] Rewards are calculated.
- [ ] Success and failure conditions are detected.
- [ ] Episode resets work correctly.
- [ ] The custom environment can be trained.

### MicroDuck Integration

- [ ] The existing ROSBridge client can be reused.
- [ ] Manual MicroDuck control has been verified.
- [ ] A high-level action interface has been defined.
- [ ] Robot observations can be received.
- [ ] The robot base pose can be obtained.
- [ ] A physical simulation reset interface is available.
- [ ] Actions and observations can be synchronized.
- [ ] Reinforcement learning controls MicroDuck in simulation.

### Current Validation Status

| Component | MicroDuck-HRI Validation Status |
| :--- | :--- |
| Godot installation | Tested |
| MicroDuck RL training with MJLab | Initial tests completed |
| ROSBridge communication | Initial tests completed |
| Godot RL Agents Python installation | Requires verification |
| Godot RL Agents plugin | Requires verification |
| Official example training | Pending validation |
| Custom target-reaching environment | Proposed implementation |
| Stable Baselines3 policy evaluation | Pending validation |
| ONNX export and Godot inference | Pending validation |
| MicroDuck high-level action adapter | Proposed implementation |
| External simulation synchronization | Under development |
| External simulation reset | Under development |
| Human-robot interaction learning | Planned |
| Hierarchical reinforcement learning | Planned |
| Virtual reality integration | Planned |
| Simulation-to-reality transfer | Planned |

---

### References

#### Godot RL Agents

- [Godot RL Agents Repository](https://github.com/edbeeching/godot_rl_agents)
- [Godot RL Agents Plugin](https://github.com/edbeeching/godot_rl_agents_plugin)
- [Official Example Environments](https://github.com/edbeeching/godot_rl_agents_examples)
- [Custom Environment Tutorial](https://github.com/edbeeching/godot_rl_agents/blob/main/docs/CUSTOM_ENV.md)
- [Stable Baselines3 Training Guide](https://github.com/edbeeching/godot_rl_agents/blob/main/docs/ADV_STABLE_BASELINES_3.md)
- [Hugging Face Deep Reinforcement Learning Course — Godot RL Agents](https://huggingface.co/learn/deep-rl-course/unitbonus3/godotrl)

#### Reinforcement Learning

- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
- [PyTorch](https://pytorch.org/)
- [Gymnasium](https://gymnasium.farama.org/)
- [TensorBoard](https://www.tensorflow.org/tensorboard)
- [ONNX](https://onnx.ai/)

#### Godot and Robotics

- [Godot Engine](https://godotengine.org/)
- [Godot Documentation](https://docs.godotengine.org/en/stable/)
- [Godot C# Documentation](https://docs.godotengine.org/en/stable/tutorials/scripting/c_sharp/)
- [MicroDuck RL](https://github.com/pollen-robotics/microduck_rl)
- [MicroDuck ROS 2](https://github.com/Arjunros/microduck_ros2)
- [ROSBridge Suite](https://github.com/RobotWebTools/rosbridge_suite)
- [MJLab](https://github.com/mujocolab/mjlab)

#### Scientific Literature

Beeching, E., Dibangoye, J., Simonin, O., & Wolf, C. (2021).

*Godot Reinforcement Learning Agents.*

[arXiv:2112.03636](https://arxiv.org/abs/2112.03636)

Schulman, J., Wolski, F., Dhariwal, P., Radford, A.,
& Klimov, O. (2017).

*Proximal Policy Optimization Algorithms.*

[arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

Raffin, A., et al. (2021).

*Stable-Baselines3: Reliable Reinforcement Learning
Implementations.*

Journal of Machine Learning Research, 22(268), 1–8.

[JMLR](https://jmlr.org/papers/v22/20-1364.html)

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← Godot and ROS 2 Communication](08_godot_ros2_bridge.md) | [Main README](../../README.md) | Future Application Tutorials |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
