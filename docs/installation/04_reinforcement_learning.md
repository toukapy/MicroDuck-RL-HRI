
# Step 04 — Reinforcement Learning with MJLab

[← Back to the main README](../../README.md)

## 1. Overview

This tutorial introduces the reinforcement learning infrastructure used by MicroDuck-RL-HRI to train motor control policies for the MicroDuck robot.

The framework builds upon the official MicroDuck RL repository, which integrates MuJoCo, MuJoCo Warp, MJLab, PyTorch and RSL-RL to train robotic behaviors using Proximal Policy Optimization (PPO).

The initial objective is to train a locomotion policy that allows MicroDuck to maintain balance and follow velocity commands while walking on flat terrain.

At the end of this tutorial, users should be able to:

- Execute a small reinforcement learning training experiment.
- Configure parallel simulation environments.
- Train a MicroDuck locomotion policy.
- Monitor training performance.
- Interpret reinforcement learning metrics.
- Save and restore training checkpoints.
- Visualize trained policies.
- Export trained policies to ONNX.
- Test exported policies independently of the training environment.

> [!IMPORTANT]
> Complete the following tutorials before continuing:
>
> - [Step 01 — Windows and WSL2 Setup](01_windows_wsl2.md)
> - [Step 02 — NVIDIA GPU and CUDA Configuration](02_cuda_setup.md)
> - [Step 03 — MicroDuck and MuJoCo Installation](03_mujoco_microduck.md)

> [!NOTE]
> This tutorial focuses on low-level motor learning using MJLab.
>
> High-level social behavior learning with Godot RL Agents will
> be introduced in Step 09.

## 2. Reinforcement Learning Architecture

MicroDuck-RL-HRI separates low-level motor learning from future high-level interaction and behavior learning.

### 2.1. Motor Learning Components

| Component | Responsibility |
| :--- | :--- |
| MicroDuck RL | Robot-specific models, tasks and learning configurations |
| MuJoCo | Robot dynamics and physical simulation |
| MuJoCo Warp | Parallel GPU physics simulation |
| NVIDIA Warp | GPU-accelerated numerical computation |
| MJLab | Environment and task management |
| RSL-RL | Reinforcement learning implementation |
| PyTorch | Neural network training |
| PPO | Policy optimization |
| TensorBoard | Local experiment monitoring |
| Weights & Biases | Online experiment monitoring |
| ONNX | Exported neural network representation |
| ONNX Runtime | Policy inference |

### 2.2. Training Architecture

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

    A["<b>MicroDuck RL</b><br/>Robot Models and Learning Tasks"]

    A --> B["<b>MJLab</b><br/>Environment Management"]

    B --> C["<b>MuJoCo Warp</b><br/>Parallel Physics Simulation"]

    C --> D["<b>Experience Collection</b><br/>Observations · Actions · Rewards"]

    D --> E["<b>RSL-RL and PyTorch</b><br/>PPO Policy Optimization"]

    E --> F["<b>Updated Motor Policy</b>"]

    F --> B

    E --> G["<b>Training Monitoring</b><br/>TensorBoard · W&B"]

    F --> H["<b>Policy Checkpoints</b><br/>PyTorch"]

    H --> I["<b>ONNX Export</b>"]

    I --> J["<b>Policy Deployment</b><br/>Simulation · ROS 2 · Real Robot"]

    classDef framework fill:#263238,color:#ffffff,stroke:#607d8b
    classDef learning fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef data fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef application fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A framework
    class B,C simulation
    class E,F learning
    class D,G,H data
    class I,J application
```

The reinforcement learning algorithm repeatedly interacts with simulated environments, collects experience and updates the policy based on the observed rewards.

### 2.3. Motor Learning vs Social Learning

MicroDuck-RL-HRI distinguishes between two learning levels.

| Property | Motor Learning | Social Learning |
| :--- | :--- | :--- |
| Learning objective | Physical robot control | Human-robot interaction |
| Main simulator | MuJoCo | Godot |
| Learning framework | MJLab / RSL-RL | Godot RL Agents |
| Typical observations | Joint states, orientation and commands | Human behavior and interaction context |
| Typical actions | Motor commands | High-level behavioral decisions |
| Example task | Walking towards a target | Selecting an approrpiate social response |
| Status | Initial training tests completed | Under development |

Motor learning policies should eventually allow higher-level interaction systems to request physical behaviors without directly controlling every robot joint.

---

## 3. Fundamental of Reinforcement Learning

Reinforcement learning is a machine learning paradigm in which an agent learns to make decisions by interacting with an environment.

Unlike supervised learning, the agent is not provided with an explicit target action for every observation.

Instead, it receives a reward that evaluates the consequences of its actions.

### 3.1. Main Components

| Component | Description | MicroDuck Example |
| :--- | :--- | :--- |
| Agent | Decision-making system | Motor control policy |
| Environment | System with which the agent interacts | MuJoCo simulation |
| State | Internal physical configuration | Robot position, velocity and orientation |
| Observation | Information available to the policy | Joint states and movement commands |
| Action | Decision generated by the policy | Joint position targets or offsets |
| Reward | Numerical evaluation of behavior | Velocity tracking and balance |
| Policy | Mapping from observations to actions | Neural network controller |
| Episode | Sequence of interactions | Robot walking until reset or termination |

### 3.2. Agent-Environment Interaction

At each interaction step:

1. The agent receives an observation.
2. The policy generates an action.
3. The simulator applies the action.
4. The physical state of the robot changes.
5. The environment calculates a reward.
6. A new observation is generated.
7. The interaction process continues.

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 350
    padding: 20
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD

    A["<b>MicroDuck Environment</b><br/>MuJoCo Simulation"]

    A --> B["<b>Observation</b><br/>Robot State"]

    B --> C["<b>Agent</b><br/>Neural Network Policy"]

    C --> D["<b>Action</b><br/>Motor Command"]

    D --> A

    A --> E["<b>Reward</b><br/>Behavior Evaluation"]

    E --> F["<b>PPO Optimization</b>"]

    F --> C

    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef information fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef agent fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef reward fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A simulation
    class B,D information
    class C,F agent
    class E reward
```

### 3.3. Policy

A policy defines how the agent selects actions based on the
available observations.

A stochastic policy can be represented as:

$$
\pi_{\theta}(a_t \mid o_t)
$$

Where:

- $\theta$ represents the policy parameters.
- $o_t$ represents the observation at time step $t$.
- $a_t$ represents the selected action.

During training, the policy samples actions from a learned
probability distribution.

During evaluation, the policy may use deterministic actions,
depending on the inference configuration.

### 3.4. Reward

The reward evaluates how well the agent is performing its task.

For example, a locomotion reward may encourage the robot to:

- Follow the commanded velocity.
- Maintain balance.
- Avoid falling.
- Move its joints smoothly.
- Reduce unnecessary motor effort.
- Avoid undesirable collisions.

A general weighted reward function can be expressed as:

$$
r_t = \sum_{i=1}^{N} w_i r_i(t)
$$

Where:

- $r_i(t)$ represents an individual reward term.
- $w_i$ represents its corresponding weight.
- $N$ represents the number of reward terms.

This equation illustrates a general reward formulation rather
than the exact reward configuration of MicroDuck RL.

### 3.5. Discounted Return

The reinforcement learning objective is generally to maximize
the expected discounted sum of future rewards.

$$
G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
$$

The discount factor $\gamma$ determines the relative importance
of immediate and future rewards.

### 3.6. Episodes and Termination

An episode represents a sequence of interactions between the
agent and the environment.

An episode may finish when:

- The robot falls.
- The robot reaches an invalid physical configuration.
- A task-specific failure occurs.
- The maximum episode duration is reached.
- Another configured termination condition is satisfied.

After termination or truncation, the environment can be reset
to begin another episode.

---

## 4. Proximal Policy Optimization (PPO)

### 4.1. What Is PPO?

Proximal Policy Optimization is an on-policy reinforcement
learning algorithm designed to optimize policies while limiting
excessively large policy updates.

It is widely used in robotic locomotion because it can support
continuous action spaces and large numbers of parallel
simulation environments.

The official MicroDuck RL repository uses PPO through RSL-RL.

### 4.2. Actor-Critic Architecture

PPO commonly uses an actor-critic architecture.

The actor generates a policy for selecting actions.

The critic estimates the expected future return associated
with a state or observation.

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 350
    padding: 20
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD

    A["<b>Robot Observations</b>"]

    A --> B["<b>Actor Network</b><br/>Policy"]

    A --> C["<b>Critic Network</b><br/>Value Function"]

    B --> D["<b>Action</b><br/>Motor Command"]

    C --> E["<b>Estimated Return</b>"]

    D --> F["<b>MicroDuck Simulation</b>"]

    F --> G["<b>Reward and Experience</b>"]

    G --> H["<b>PPO Optimization</b>"]

    E --> H

    H --> B
    H --> C

    classDef information fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef network fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef optimization fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A,D,E,G information
    class B,C network
    class F simulation
    class H optimization
```

Depending on the task configuration, the critic may receive
additional information that is not available to the deployed
actor.

This is commonly known as asymmetric actor-critic learning.

### 4.3. PPO Objective

PPO limits policy changes using a clipped surrogate objective:

$$
L^{CLIP}(\theta) =
\mathbb{E}_t
\left[
\min
\left(
\rho_t(\theta)\hat{A}_t,
\operatorname{clip}
\left(
\rho_t(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat{A}_t
\right)
\right]
$$

Where:

- $\rho_t(\theta)$ is the probability ratio between the new and
  previous policies.
- $\hat{A}_t$ is the estimated advantage.
- $\epsilon$ is the clipping parameter.

The probability ratio is defined as:

$$
\rho_t(\theta) =
\frac{
\pi_{\theta}(a_t \mid o_t)
}{
\pi_{\theta_{\mathrm{old}}}(a_t \mid o_t)
}
$$

The clipping mechanism discourages excessively large changes
to action probabilities during each optimization update.

### 4.4. PPO Training Process

A typical training iteration consists of:

1. Collect experience from parallel simulation environments.
2. Estimate discounted returns.
3. Estimate advantages.
4. Divide the collected experience into mini-batches.
5. Update the actor network.
6. Update the critic network.
7. Record training metrics.
8. Save a checkpoint when required.
9. Repeat the process.

### 4.5. Why Use PPO for MicroDuck?

PPO provides a useful baseline for:

- Continuous motor control.
- High-dimensional robotic observations.
- Parallel simulation.
- Learning coordinated locomotion.
- Learning balance and recovery behaviors.
- Training policies for simulation-to-reality experiments.

> [!NOTE]
> PPO is not guaranteed to be the optimal reinforcement learning
> algorithm for every task.
>
> It is used here because it is already integrated into the
> official MicroDuck RL training infrastructure.

---

## 5. Preparing the Training Environment

### 5.1. Enter the MicroDuck RL Repository

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_rl
```

If MicroDuck RL was installed in a different location,
navigate to that directory instead.

### 5.2. Verify the Installation

```bash
uv run python --version
```

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

```bash
uv run list-envs
```

All commands should execute successfully.

### 5.3. Record the Repository Version

Before training, record the upstream Git commit:

```bash
git rev-parse HEAD
```

Check for local modifications:

```bash
git status --short
```

This information is important for reproducing the experiment.

### 5.4. Check Available GPU Memory

```bash
nvidia-smi
```

Close unnecessary GPU-intensive applications before beginning
large-scale reinforcement learning experiments.

Examples include:

- Video games.
- Other machine learning experiments.
- Blender rendering.
- Godot projects that are not required for training.

### 5.5. Check Available System Resources

Check RAM:

```bash
free -h
```

Check disk space:

```bash
df -h .
```

Training logs, checkpoints and recorded videos may consume
significant storage over time.

### 5.6. Inspect Supported Command-Line Parameters

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --help
```

Search for relevant options:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --help |
    grep -E "num-envs|max-iterations|logger|seed|save-interval|run-name"
```

> [!NOTE]
> The commands in this tutorial use the hyphenated command-line
> convention supported by MJLab.
>
> Some upstream examples or older revisions may use underscores
> or different parameter paths. The local `--help` output is
> the authoritative reference for the installed version.

---

## 6. Running the First Training Experiment

Before starting a complete reinforcement learning experiment,
perform a small diagnostic training run.

This is commonly known as a smoke test.

### 6.1. Execute the Training Smoke Test

From the MicroDuck RL repository:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 64 \
    --agent.max-iterations 5 \
    --agent.logger tensorboard
```

This is the initial training configuration used during the
development of MicroDuck-RL-HRI.

### 6.2. Understanding the Command

| Argument | Description |
| :--- | :--- |
| `train` | Launch the reinforcement learning training process |
| `Mjlab-Velocity-Flat-MicroDuck` | Select the walking environment |
| `--env.scene.num-envs 64` | Simulate 64 parallel environments |
| `--agent.max-iterations 5` | Execute five learning iterations |
| `--agent.logger tensorboard` | Record training metrics locally |

TensorBoard is selected for the initial experiment because
it does not require an external account.

### 6.3. Verify the Training Results

After the smoke test finishes, inspect the training logs:

```bash
ls -lah logs/
```

Find generated checkpoints:

```bash
find logs -type f -name "model_*.pt"
```

Find TensorBoard event files:

```bash
find logs -type f -name "events.out.tfevents.*"
```

The exact directory structure depends on the experiment
configuration.

### 6.4. Smoke Test Success Criteria

The smoke test is considered successful when:

- The simulation initializes.
- PPO executes the configured learning iterations.
- No fatal CUDA errors occur.
- No numerical instability prevents training.
- Training logs are created.
- The process finishes successfully.

> [!IMPORTANT]
> A successful five-iteration smoke test does not mean that
> MicroDuck has learned to walk.
>
> Its purpose is to validate the training infrastructure before
> allocating resources to a longer experiment.

---

## 7. Training a Locomotion Policy

After completing the smoke test, the next objective is to
train a policy capable of stable locomotion.

### 7.1. Understanding Parallel Simulation

MJLab and MuJoCo Warp allow multiple simulated instances of
MicroDuck to execute simultaneously.

Each environment generates experience independently, while
the learning algorithm uses the combined experience to update
the policy.

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 350
    padding: 20
    nodeSpacing: 35
    rankSpacing: 45
---
flowchart TD

    A["<b>Shared Motor Policy</b>"]

    A --> B["MicroDuck Env 1"]
    A --> C["MicroDuck Env 2"]
    A --> D["MicroDuck Env N"]

    B --> E["<b>Rollout Collection</b>"]
    C --> E
    D --> E

    E --> F["<b>PPO Optimization</b>"]

    F --> A

    classDef policy fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef environment fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef data fill:#1e40af,color:#ffffff,stroke:#60a5fa

    class A,F policy
    class B,C,D environment
    class E data
```

The number of parallel environments influences:

- Experience collection throughput.
- GPU memory consumption.
- Training batch size.
- PPO optimization behavior.
- Overall training performance.

### 7.2. Run a Small Training Experiment

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 128 \
    --agent.max-iterations 50 \
    --agent.logger tensorboard
```

This experiment allows users to inspect early learning behavior
without committing significant computational resources.

### 7.3. Run an Initial Learning Experiment

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 256 \
    --agent.max-iterations 300 \
    --agent.logger tensorboard \
    --agent.run-name microduck_walk_initial
```

After training, evaluate the resulting checkpoint using the
instructions in Section 16.

### 7.4. Run an Intermediate Training Experiment

If the previous experiment completes successfully:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 512 \
    --agent.max-iterations 1000 \
    --agent.logger tensorboard \
    --agent.run-name microduck_walk_512envs
```

Monitor GPU memory consumption and learning progress.

### 7.5. Run a Larger Training Experiment

For systems with sufficient resources:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 1024 \
    --agent.max-iterations 3000 \
    --agent.logger tensorboard \
    --agent.run-name microduck_walk_1024envs
```

### 7.6. Official High-Throughput Training Configuration

The official MicroDuck RL repository provides a walking
training example using 4096 parallel environments:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 4096
```

This command uses the remaining defaults defined by the
selected task.

The default logger may be Weights & Biases.

To explicitly request local logging:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 4096 \
    --agent.logger tensorboard
```

> [!WARNING]
> Do not start with 4096 parallel environments without first
> verifying smaller configurations.
>
> Available GPU memory, scene complexity and simulation
> configuration determine whether this workload is suitable.

### 7.7. Training Iterations vs Environment Steps

A learning iteration is not equivalent to a single simulation
step.

For a single-GPU training configuration, the number of collected
environment transitions can be approximated as:

$$
N_{\mathrm{transitions}} =
N_{\mathrm{envs}}
\times
N_{\mathrm{steps}}
\times
N_{\mathrm{iterations}}
$$

Where:

- $N_{\mathrm{envs}}$ is the number of parallel environments.
- $N_{\mathrm{steps}}$ is the rollout length per environment.
- $N_{\mathrm{iterations}}$ is the number of learning iterations.

For an illustrative rollout length of 24 steps:

| Environments | Iterations | Environment Transitions |
| :---: | :---: | ---: |
| 64 | 5 | 7,680 |
| 128 | 50 | 153,600 |
| 256 | 300 | 1,843,200 |
| 512 | 1000 | 12,288,000 |
| 1024 | 3000 | 73,728,000 |
| 4096 | 3000 | 294,912,000 |

The actual rollout length must be obtained from the selected
agent configuration.

Changing the number of environments also changes the amount
of experience collected per iteration.

Therefore, experiments with different environment counts
should not be compared solely by learning iterations.

---

## 8. Understanding Training Metrics

Training metrics provide information about the behavior
and optimization process of the reinforcement learning agent.

The exact metric names depend on the installed RSL-RL,
MJLab and MicroDuck RL versions.

### 8.1. Mean Episode Reward

Mean episode reward represents the average accumulated
reward obtained during completed episodes.

An increasing reward may indicate that the policy is
improving according to the reward function.

However, increasing reward does not necessarily guarantee
that the robot is learning the intended behavior.

For example, a robot may learn to remain stationary if
doing so avoids penalties and the velocity tracking reward
is insufficient.

### 8.2. Mean Episode Length

Mean episode length indicates how long episodes last on
average before termination or truncation.

For a walking task, increasing episode length may indicate
improved balance or fewer falls.

However, the expected episode length depends on the
definition of the task.

For short episodic behaviors, longer episodes are not
necessarily better.

### 8.3. Policy Loss

Policy loss is associated with optimization of the actor
network.

Unlike supervised learning loss, PPO policy loss does not
necessarily decrease monotonically.

Its magnitude depends on factors such as:

- Advantage estimates.
- Policy probability ratios.
- PPO clipping.
- Rollout distributions.
- Learning rate.

Policy loss should be interpreted alongside task performance.

### 8.4. Value Function Loss

Value function loss measures the discrepancy between the
critic's predicted returns and the corresponding training
targets.

Large or unstable values may indicate difficulties in
estimating future rewards.

However, changes in the reward scale can also affect the
magnitude of this loss.

### 8.5. Policy Entropy

Entropy measures the uncertainty of the policy's action
distribution.

Higher entropy generally corresponds to more exploration.

Lower entropy generally corresponds to more concentrated
action distributions.

An early and excessive reduction in exploration may limit
the behaviors discovered by the policy.

### 8.6. Learning Rate

The learning rate controls the magnitude of neural network
parameter updates.

Some PPO configurations use an adaptive learning rate
based on the divergence between successive policies.

The learning rate should not be interpreted independently
of the training configuration.

### 8.7. KL Divergence

Kullback-Leibler divergence can be used to estimate how much
the policy distribution changes during optimization.

Excessive divergence may indicate that the policy is changing
too rapidly.

Very small divergence may indicate conservative policy
updates, although the interpretation depends on the
algorithm configuration.

### 8.8. Simulation Throughput

Simulation throughput is commonly expressed as the number
of environment transitions processed per second.

Higher throughput can reduce the time required to collect
experience.

However, increasing throughput does not necessarily improve
learning efficiency or final policy quality.

### 8.9. Individual Reward Components

Individual reward components should be monitored whenever
available.

Examples of locomotion-related components include:

| Reward Component | Intended Behavior |
| :--- | :--- |
| Linear velocity tracking | Follow the commanded movement speed |
| Angular velocity tracking | Follow rotational commands |
| Orientation | Maintain an appropriate body orientation |
| Joint motion regularization | Reduce undesirable joint movement |
| Action rate | Encourage smooth changes in motor commands |
| Motor effort | Reduce unnecessary actuator effort |
| Undesired contacts | Avoid inappropriate physical contacts |

These are conceptual examples. The exact terms and weights
must be obtained from the selected MicroDuck configuration.

### 8.10. Interpreting Training Curves

| Observation | Possible Interpretation |
| :--- | :--- |
| Reward increases and locomotion improves | Desired learning behavior |
| Reward increases but robot remains stationary | Reward design may favor inactivity |
| Episode length increases but tracking remains poor | Balance may improve without locomotion |
| Reward oscillates significantly | Training may be unstable |
| Reward reaches a plateau | Policy or reward configuration may limit further improvement |
| Entropy decreases very quickly | Exploration may become limited |
| Value loss becomes very large | Critic estimation or reward scaling may require investigation |
| NaN values appear repeatedly | Numerical instability may be present |

These interpretations are possible explanations rather than
definitive diagnoses.

> [!IMPORTANT]
> Always evaluate the actual robot behavior in simulation.
>
> Training reward alone is insufficient to determine whether
> a motor policy is suitable for deployment.

---

## 9. Exporting a Policy to ONNX

ONNX stands for Open Neural Network Exchange.

It provides a portable representation of trained neural
networks that can be executed using compatible inference
runtimes.

Exporting a policy is an important step towards integrating
trained motor skills with other robotics components.

### 9.1. Why Use ONNX?

ONNX allows the trained motor policy to be executed without
requiring the complete reinforcement learning training
infrastructure.

Potential applications include:

- CPU-based MuJoCo inference.
- ROS 2 policy execution.
- Embedded robotic inference.
- Real-time motor control.
- Simulation-to-reality transfer.

The exported policy still requires a compatible runtime
that constructs observations and interprets actions correctly.

### 9.2. Verify the Official Export Script

From the MicroDuck RL repository:

```bash
ls scripts/export.py
```

Inspect the available export arguments:

```bash
uv run scripts/export.py \
    Mjlab-Velocity-Flat-MicroDuck \
    --help
```

The available parameters may change between upstream versions.

### 9.3. Create an Export Directory

```bash
mkdir -p exported_policies
```

This directory will contain locally exported neural network
policies.

### 9.4. Export a Local Checkpoint

Set the checkpoint path:

```bash
CHECKPOINT="logs/rsl_rl/EXPERIMENT/RUN/model_1000.pt"
```

Replace the example path with an existing checkpoint.

Execute:

```bash
uv run scripts/export.py \
    Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file "$CHECKPOINT" \
    --onnx-file exported_policies/microduck_walk.onnx
```

Verify the exported file:

```bash
ls -lh exported_policies/microduck_walk.onnx
```

### 9.5. Export a Policy from W&B

Set the W&B run identifier:

```bash
WANDB_RUN="YOUR_ENTITY/YOUR_PROJECT/YOUR_RUN_ID"
```

Execute:

```bash
uv run scripts/export.py \
    Mjlab-Velocity-Flat-MicroDuck \
    --wandb-run-path "$WANDB_RUN" \
    --onnx-file exported_policies/microduck_walk_wandb.onnx
```

### 9.6. Observation Normalization

Reinforcement learning policies commonly use observation
normalization to transform raw observations into the
representation expected by the neural network.

Conceptually:

```text
Raw Observation
    ↓
Observation Normalization
    ↓
Actor Network
    ↓
Motor Action
```

A policy exported without the required normalization may
produce incorrect actions even when its neural network
weights are correct.

The official MicroDuck RL exporter incorporates the required
observation normalization into the exported policy.

> [!IMPORTANT]
> Use the official MicroDuck RL export implementation.
>
> Do not manually export only the actor network weights
> without verifying observation normalization, action
> interpretation and policy metadata.

### 9.7. Inspect ONNX Inputs and Outputs

Execute:

```bash
uv run python - <<'PY'
import onnxruntime as ort

model_path = "exported_policies/microduck_walk.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"],
)

print("Model:", model_path)

print("\nInputs:")

for item in session.get_inputs():
    print(
        "Name:", item.name,
        "| Shape:", item.shape,
        "| Type:", item.type,
    )

print("\nOutputs:")

for item in session.get_outputs():
    print(
        "Name:", item.name,
        "| Shape:", item.shape,
        "| Type:", item.type,
    )

print("\nMetadata:")
print(session.get_modelmeta().custom_metadata_map)
PY
```

This command displays:

- Input names.
- Input dimensions.
- Input data types.
- Output names.
- Output dimensions.
- Output data types.
- Available policy metadata.

Do not assume that every MicroDuck policy uses the same
input and output dimensions.

### 9.8. Save the Policy Checksum

```bash
sha256sum exported_policies/microduck_walk.onnx
```

The checksum allows the exact exported policy file to be
identified and compared with later copies.

### 9.9. Store Export Provenance

For every exported policy, record:

- Original training checkpoint.
- MicroDuck RL Git commit.
- Task identifier.
- Training configuration.
- Export configuration.
- Observation layout.
- Action layout.
- Policy checksum.
- Export date.

This information is important for future ROS 2 integration
and simulation-to-reality experiments.

---

## 10. Developing Custom Reinforcement Learning Tasks

MicroDuck-HRI will eventually extend the available motor
learning environments with new robotic behaviors.

### 10.1. Inspect the MicroDuck RL Source Code

From the MicroDuck RL repository:

```bash
find src/mjlab_microduck -maxdepth 3 -type d
```

Inspect available task files:

```bash
find src/mjlab_microduck/tasks -type f -name "*.py"
```

Search for observation, action and reward definitions:

```bash
grep -R -n "observations" src/mjlab_microduck/tasks/
```

```bash
grep -R -n "actions" src/mjlab_microduck/tasks/
```

```bash
grep -R -n "rewards" src/mjlab_microduck/tasks/
```

### 10.2. Relevant Upstream Files

Depending on the repository revision, important components
may include:

| File or Directory | Purpose |
| :--- | :--- |
| `src/mjlab_microduck/tasks/` | Task definitions and configurations |
| `src/mjlab_microduck/tasks/mdp.py` | Custom observations, rewards, events and commands |
| `src/mjlab_microduck/tasks/__init__.py` | Task registration |
| `src/mjlab_microduck/robot/` | Robot models and configurations |
| `src/mjlab_microduck/actuator/` | Actuator dynamics |
| `scripts/export.py` | Policy export interface |
| `scripts/infer_policy.py` | Exported policy inference |

The exact structure may change as the upstream project
evolves.

### 10.3. Main Components of a Custom Task

A reinforcement learning task generally requires:

| Component | Responsibility |
| :--- | :--- |
| Scene | Define robot and environmental objects |
| Observations | Define information available to the agent |
| Actions | Define control outputs |
| Rewards | Define the learning objective |
| Commands | Define desired robot behavior |
| Events | Modify or reset environment properties |
| Terminations | Define episode completion conditions |
| Curriculum | Adapt task difficulty during training |
| Agent configuration | Define learning parameters |
| Registration | Make the task available through the task registry |

### 10.4. Example Custom Motor Tasks

Potential MicroDuck-HRI research tasks include:

| Task | Objective |
| :--- | :--- |
| Target Following | Move towards a specified target |
| Head Orientation | Orient the head towards a stimulus |
| Body Orientation | Rotate towards an interaction partner |
| Approach Behavior | Move towards a person while maintaining stability |
| Distance Regulation | Maintain an appropriate interaction distance |
| Object Interaction | Approach or interact with an object |
| Expressive Movement | Produce controlled body or head movements |
| Recovery | Recover from destabilizing disturbances |

These are proposed research extensions rather than currently
implemented MicroDuck-HRI environments.

### 10.5. Example Reward Design

Consider a motor task in which MicroDuck must approach
a target while maintaining physical stability.

A possible conceptual reward function is:

$$
r_t =
w_d r_{\mathrm{distance}}
+
w_o r_{\mathrm{orientation}}
+
w_b r_{\mathrm{balance}}
-
w_a p_{\mathrm{action}}
-
w_c p_{\mathrm{collision}}
$$

Where:

- $r_{\mathrm{distance}}$ rewards progress towards the target.
- $r_{\mathrm{orientation}}$ rewards appropriate body orientation.
- $r_{\mathrm{balance}}$ rewards physical stability.
- $p_{\mathrm{action}}$ penalizes undesirable motor commands.
- $p_{\mathrm{collision}}$ penalizes inappropriate contacts.

This reward is an illustrative design and has not been
implemented or experimentally validated.

### 10.6. Example Progress Reward

A progress-based reward can be defined as:

$$
r_{\mathrm{progress}}(t) =
d_{t-1} - d_t
$$

Where $d_t$ is the distance between the robot and its target
at the current time step.

A positive reward indicates that the robot has moved closer
to its target.

A complete implementation must correctly handle:

- Environment resets.
- Parallel environments.
- Target changes.
- Initial distances.
- Coordinate frames.
- Numerical stability.

### 10.7. Recommended Custom Task Development Workflow

```mermaid
---
config:
  markdownAutoWrap: false
  flowchart:
    wrappingWidth: 350
    padding: 20
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD

    A["Define Learning Objective"]

    A --> B["Define Environment and Commands"]

    B --> C["Define Observations and Actions"]

    C --> D["Design Rewards and Terminations"]

    D --> E["Register Environment"]

    E --> F["Test Zero and Random Agents"]

    F --> G["Run PPO Smoke Test"]

    G --> H["Train Policy"]

    H --> I["Evaluate Behavior"]

    I --> J{"Performance Acceptable?"}

    J -->|No| D

    J -->|Yes| K["Export and Validate Policy"]

    classDef process fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef complete fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A,B,C,D,E,F process
    class G,H,I,J learning
    class K complete
```

> [!IMPORTANT]
> Always validate new environments using a small smoke test
> before starting large-scale training.

---

## 11. Reinforcement Learning for Human-Robot Interaction

The long-term objective of MicroDuck-HRI is to combine
physical robot control with socially meaningful behavior.

Low-level motor policies provide the capabilities required
to execute physical movements.

Higher-level policies can use interaction context to decide
which motor behaviors should be executed.

### 11.1. Hierarchical Learning Architecture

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

    A["<b>Human Interaction</b><br/>Gaze · Speech · Gestures"]

    A --> B["<b>Perception System</b><br/>Interaction State Estimation"]

    B --> C["<b>High-Level Social Policy</b><br/>Behavior Selection"]

    C --> D["<b>ROS 2 Communication Layer</b>"]

    D --> E["<b>Low-Level Motor Policy</b><br/>Walking · Balance · Orientation"]

    E --> F["<b>MicroDuck</b><br/>Simulation or Physical Robot"]

    F --> A

    classDef perception fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef learning fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef communication fill:#263238,color:#ffffff,stroke:#607d8b
    classDef robot fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A,B perception
    class C,E learning
    class D communication
    class F robot
```

This diagram represents the intended MicroDuck-HRI
architecture rather than a fully implemented system.

### 11.2. Low-Level Motor Policy

A motor policy may receive commands such as:

- Move forward.
- Move backward.
- Rotate.
- Maintain balance.
- Change body orientation.
- Execute a learned motor skill.

The motor policy translates compatible commands into
joint-level actions.

### 11.3. High-Level Social Policy

A social policy may receive observations associated with:

- Human position.
- Human orientation.
- Gaze direction.
- Gaze target.
- Gestures.
- Speech.
- Game state.
- Interaction history.

The policy may select actions such as:

- Approach the interaction partner.
- Orient towards a shared object.
- Wait for a human response.
- Initiate a game.
- Select an expressive behavior.
- Respond to a social cue.

### 11.4. Example: Joint Attention

Consider an interaction in which a person looks towards
an object and MicroDuck should orient towards the same
object.

The proposed architecture may involve:

1. Estimation of the person's visual attention.
2. Identification of the relevant object.
3. Selection of an appropriate robot response.
4. Generation of a head or body orientation command.
5. Execution through a compatible motor policy.
6. Evaluation of the resulting shared attention behavior.

The reinforcement learning motor infrastructure developed
in this tutorial could support the physical execution stage.

### 11.5. Example: Collaborative Game

A high-level interaction policy could select actions based
on the current game state.

For example:

```text
Human performs an action
    ↓
Interaction state is updated
    ↓
Social policy selects a response
    ↓
Motor behavior is requested
    ↓
MicroDuck executes the behavior
    ↓
Game state is updated
```

Possible social behaviors include:

- Moving towards a game object.
- Orienting towards a participant.
- Waiting for the participant's turn.
- Executing a celebratory movement.
- Responding to an incorrect action.

### 11.6. Relationship with Godot RL Agents

Godot RL Agents may provide an additional environment
for learning high-level interaction behaviors.

The intended architecture separates:

```text
MJLab
    → Physical Motor Learning

Godot RL Agents
    → High-Level Interaction Learning

ROS 2
    → Communication Between Components
```

The integration of these components will be addressed
in subsequent MicroDuck-HRI tutorials.

> [!NOTE]
> High-level social learning, multimodal perception integration
> and hierarchical policy coordination are planned research
> extensions.
>
> They are not validated by the motor training smoke test
> described in this tutorial.

---

## 12. Troubleshooting

This section describes common reinforcement learning
training and evaluation problems.

### 12.1. Training Command Not Found

Possible error:

```text
Command 'train' not found
```

Verify that the current directory is the MicroDuck RL repository:

```bash
pwd
```

Synchronize dependencies:

```bash
uv sync --python 3.12
```

Verify registered environments:

```bash
uv run list-envs
```

Execute training through UV:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --help
```

### 12.2. Environment ID Is Not Recognized

Possible error:

```text
Unknown task
```

List the registered environments:

```bash
uv run list-envs
```

Verify that the requested task is available.

Use the exact task identifier displayed by the installed
version.

### 12.3. Unrecognized Training Arguments

Possible error:

```text
Unrecognized arguments
```

Inspect available options:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --help
```

For example, some versions may expose the number of
environments using:

```text
--env.scene.num-envs
```

While other versions may support:

```text
--num-envs
```

Use the option supported by the installed version.

### 12.4. CUDA Is Unavailable

Execute:

```bash
nvidia-smi
```

Verify PyTorch:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Verify NVIDIA Warp:

```bash
uv run python -c "import warp as wp; wp.init(); print(wp.get_devices())"
```

If CUDA is unavailable, return to:

- [Step 02 — NVIDIA GPU and CUDA Configuration](02_cuda_setup.md)
- [Step 03 — MicroDuck and MuJoCo Installation](03_mujoco_microduck.md)

Do not install arbitrary CUDA or PyTorch versions into
the project environment.


### 12.5. CUDA Out of Memory

Possible error:

```text
CUDA out of memory
```

Reduce the number of parallel environments.

For example:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 128 \
    --agent.max-iterations 50 \
    --agent.logger tensorboard
```

Monitor GPU usage:

```bash
nvidia-smi
```

Additional solutions may include:

- Close unnecessary GPU-intensive applications.
- Reduce simulation complexity.
- Disable unnecessary video recording.
- Review rollout length.
- Reduce neural network memory requirements if appropriate.
- Review PPO mini-batch configuration.

Changing learning parameters may affect experimental
comparability and should be documented.


### 12.6. Training Initialization Is Very Slow

The first training execution may require:

- CUDA initialization.
- NVIDIA Warp kernel compilation.
- GPU memory allocation.
- Robot model initialization.
- Simulation scene construction.

Monitor GPU usage:

```bash
watch -n 1 nvidia-smi
```

Monitor system memory:

```bash
free -h
```

Inspect running processes:

```bash
top
```

Initial execution may be slower than subsequent executions
because compiled resources can be cached.


### 12.7. Training Produces NaN Values

Possible output:

```text
nan
```

Numerical instability may originate from:

- Invalid observations.
- Invalid rewards.
- Excessive learning rate.
- Unstable physics.
- Invalid actuator parameters.
- Incorrect action scaling.
- Invalid normalization statistics.
- Excessively large gradients.
- Incorrect custom reward implementation.

Recommended diagnostic procedure:

1. Stop the unstable experiment.
2. Inspect the last valid checkpoint.
3. Test the original upstream task.
4. Test the zero and random agents.
5. Reduce the experiment to a smoke test.
6. Inspect observations, actions and reward terms.
7. Identify the first component producing non-finite values.
8. Correct the underlying problem before restarting training.

Do not simply replace NaN values with zeros without
understanding their origin.

An isolated undefined statistic at the beginning of training
may have a different cause from non-finite network parameters.

Inspect the metric and its context before diagnosing
numerical failure.


### 12.8. Reward Does Not Improve

Possible causes include:

- Insufficient training experience.
- Inappropriate reward weights.
- Limited exploration.
- Incorrect task commands.
- Poor observation representation.
- Excessive penalties.
- Invalid initial configurations.
- Incompatible learning parameters.

Recommended procedure:

- Inspect individual reward components.
- Evaluate actual robot behavior.
- Compare multiple checkpoints.
- Verify that the command distribution is appropriate.
- Compare against the original upstream configuration.
- Repeat experiments using different seeds.

Do not modify the reward function solely because the total
reward curve appears unsatisfactory.


### 12.9. Reward Improves but MicroDuck Does Not Walk

The policy may be optimizing objectives that do not
correspond to the intended behavior.

Possible causes include:

- Excessive penalties for movement.
- Weak velocity tracking rewards.
- Reward exploitation.
- Command distribution dominated by stationary commands.
- An early training checkpoint.

Inspect:

- Linear velocity tracking.
- Commanded velocity.
- Actual robot velocity.
- Individual reward components.
- Fall rate.
- Action magnitude.
- Recorded simulation behavior.

A high reward is not sufficient evidence of successful
locomotion.


### 12.10. MicroDuck Falls Frequently

Frequent falls are expected during early stages of training.

If falls persist after substantial training, investigate:

- Physical initialization.
- Balance-related rewards.
- Motor command ranges.
- Actuator configuration.
- Observation availability.
- Termination conditions.
- Training duration.
- Domain randomization.

Compare the behavior with a known compatible upstream
trained policy when available.

### 12.11. Checkpoint Cannot Be Found

Locate available checkpoints:

```bash
find logs -type f -name "model_*.pt"
```

Verify the selected path:

```bash
ls -lh "$CHECKPOINT"
```

Ensure that the checkpoint was generated by the expected
MicroDuck task and software revision.

### 12.12. Checkpoint Dimensions Are Incompatible

Possible causes include:

- Different robot model versions.
- Different observation dimensions.
- Different action dimensions.
- Modified network architecture.
- Incompatible task configurations.
- Different upstream software revisions.

Inspect the original experiment configuration:

```bash
find logs -type f \( \
    -name "env.yaml" -o \
    -name "agent.yaml" \
\)
```

Restore the appropriate upstream repository revision
and dependency configuration.

Do not modify neural network dimensions merely to force
an incompatible checkpoint to load.

### 12.13. Resuming Training Loads the Wrong Checkpoint

Inspect the existing run directories:

```bash
find logs/rsl_rl -maxdepth 2 -type d
```

Specify the intended run and checkpoint using the available
checkpoint selection parameters.

For example:

```text
--agent.load-run
--agent.load-checkpoint
```

Verify the checkpoint path reported during initialization.

Stop training if the wrong experiment is selected.

### 12.14. ONNX Export Fails

Verify the export script:

```bash
ls scripts/export.py
```

Inspect available arguments:

```bash
uv run scripts/export.py \
    Mjlab-Velocity-Flat-MicroDuck \
    --help
```

Verify that the checkpoint can be loaded using the
standard policy playback command.

Check that sufficient disk space is available:

```bash
df -h .
```

Avoid manually converting the checkpoint without checking
the upstream export requirements.

### 12.15. Exported ONNX Policy Does Not Behave Correctly

Possible causes include:

- Missing observation normalization.
- Incorrect observation ordering.
- Incompatible joint ordering.
- Incorrect action scaling.
- Different control frequency.
- Different actuator configuration.
- Missing command delays.
- Incompatible robot models.
- Incorrect command representation.

Re-export the original checkpoint using the official
MicroDuck RL export script.

Test the policy with:

```bash
uv run scripts/infer_policy.py \
    --walking exported_policies/microduck_walk.onnx
```

Compare the behavior against the original training
checkpoint.

### 12.16. Viser WebSocket Handshake Fails

Possible error:

```text
opening handshake failed

EOFError: stream ends after 0 bytes,
before end of line
```

This error may affect browser-based visualization
without affecting the reinforcement learning training
process.

Use the native MuJoCo viewer as an alternative:

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --agent trained \
    --checkpoint-file "$CHECKPOINT" \
    --viewer native \
    --num-envs 1
```

This workaround was useful during the initial
MicroDuck-RL-HRI development under WSL2.

### 12.17. WSL Stops During Training

Possible causes include:

- Windows restart.
- Manual WSL shutdown.
- Excessive memory consumption.
- System instability.
- Driver problems.

Inspect existing checkpoints before restarting the experiment.

```bash
find logs -type f -name "model_*.pt"
```

Resume from a compatible checkpoint using Section 15.

> [!WARNING]
> Do not execute `wsl --shutdown` while a reinforcement
> learning experiment is running.
>
> The command terminates all active WSL processes.

---

## 13. Completion Checklist

Before continuing to Step 05, verify the following
requirements.

### Training Infrastructure

- [ ] MicroDuck RL is installed.
- [ ] Python 3.12 is available.
- [ ] PyTorch detects CUDA.
- [ ] NVIDIA Warp detects CUDA.
- [ ] MicroDuck environments are registered.
- [ ] The walking environment is available.

### Initial Training Verification

- [ ] A 64-environment smoke test has been executed.
- [ ] PPO executes successfully.
- [ ] Training metrics are generated.
- [ ] Training logs are created.
- [ ] Checkpoint generation has been verified.

### Policy Training

- [ ] A longer locomotion training experiment has been attempted.
- [ ] Training configurations have been recorded.
- [ ] The resulting policy has been evaluated.
- [ ] Actual locomotion behavior has been inspected.
- [ ] Limitations and failure conditions have been documented.

### Policy Management

- [ ] Training checkpoints can be located.
- [ ] A trained checkpoint can be loaded.
- [ ] The policy can be visualized using the native viewer.
- [ ] A compatible checkpoint can be restored.
- [ ] The ONNX export procedure has been verified.
- [ ] The exported policy can be inspected.
- [ ] CPU MuJoCo inference has been tested.

---

## 14. References

### MicroDuck

- [Pollen Robotics](https://www.pollen-robotics.com/)
- [Official MicroDuck RL Repository](https://github.com/pollen-robotics/microduck_rl)
- [MicroDuck RL Technical Guidance](https://github.com/pollen-robotics/microduck_rl/blob/develop/AGENTS.md)
- [MicroDuck Robot Repository](https://github.com/pollen-robotics/microduck)
- [MicroDuck Policy Export Implementation](https://github.com/pollen-robotics/microduck_rl/blob/develop/src/mjlab_microduck/export.py)
- [MicroDuck Training Checkpoints](https://huggingface.co/pollen-robotics/microduck-training)

### Reinforcement Learning

- [MJLab Repository](https://github.com/mujocolab/mjlab)
- [MJLab Documentation](https://mujocolab.github.io/mjlab/)
- [MJLab — Training with RSL-RL](https://mujocolab.github.io/mjlab/main/source/training/rsl_rl.html)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [PyTorch](https://pytorch.org/)
- [Gymnasium](https://gymnasium.farama.org/)
- [OpenAI Spinning Up in Deep Reinforcement Learning](https://spinningup.openai.com/)

### Physics Simulation

- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
- [NVIDIA Warp](https://github.com/NVIDIA/warp)
- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)

### Experiment Monitoring

- [TensorBoard](https://www.tensorflow.org/tensorboard)
- [Weights & Biases](https://wandb.ai/)
- [Weights & Biases Documentation](https://docs.wandb.ai/)

### Policy Deployment

- [ONNX](https://onnx.ai/)
- [ONNX Runtime](https://onnxruntime.ai/)
- [ROS 2 Documentation](https://docs.ros.org/en/jazzy/)

### Human-Robot Interaction and Future Development

- [Godot Engine](https://godotengine.org/)
- [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)

### Scientific Literature

#### Reinforcement Learning Foundations

Sutton, R. S., & Barto, A. G. (2018).

*Reinforcement Learning: An Introduction.*

Second Edition, MIT Press.

[Book website](http://incompleteideas.net/book/the-book-2nd.html)

#### Proximal Policy Optimization

Schulman, J., Wolski, F., Dhariwal, P., Radford, A.,
& Klimov, O. (2017).

*Proximal Policy Optimization Algorithms.*

[arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

#### Generalized Advantage Estimation

Schulman, J., Moritz, P., Levine, S., Jordan, M.,
& Abbeel, P. (2015).

*High-Dimensional Continuous Control Using Generalized
Advantage Estimation.*

[arXiv:1506.02438](https://arxiv.org/abs/1506.02438)

#### MuJoCo

Todorov, E., Erez, T., & Tassa, Y. (2012).

*MuJoCo: A Physics Engine for Model-Based Control.*

IEEE/RSJ International Conference on Intelligent Robots
and Systems (IROS).

[DOI: 10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109)

#### Parallel Reinforcement Learning for Robotic Locomotion

Rudin, N., Hoeller, D., Reist, P., & Hutter, M. (2022).

*Learning to Walk in Minutes Using Massively Parallel
Deep Reinforcement Learning.*

Conference on Robot Learning (CoRL).

[arXiv:2109.11978](https://arxiv.org/abs/2109.11978)

#### Domain Randomization

Tobin, J., et al. (2017).

*Domain Randomization for Transferring Deep Neural Networks
from Simulation to the Real World.*

IEEE/RSJ International Conference on Intelligent Robots
and Systems (IROS).

[arXiv:1703.06907](https://arxiv.org/abs/1703.06907)

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← Step 03 — MicroDuck and MuJoCo Installation](03_mujoco_microduck.md) | [Main README](../../README.md) | [Step 05 — ROS 2 Integration →](05_ros2_setup.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
