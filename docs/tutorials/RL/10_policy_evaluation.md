# Tutorial 10 - MicroDuck Policy Evaluation 

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Experimental Evaluation Protocol](#2-experimental-evaluation-protocol)
- [3. Create an Independent Test Suite](#3-create-an-independent-test-suite)
- [4. Implement the Evaluation Metrics](#4-implement-the-evaluation-metrics)
- [5. Create the Unified Policy Evaluator](#5-create-the-unified-policy-evaluator)
- [6. Run and Visualize the Evaluation](#6-run-and-visualize-the-evaluation)
- [7. Analyze and Report the Results](#7-analyze-and-report-the-results)

---

## 1. Overview

Throughout the previous tutorials, we have developed different reinforcement learning policies for MicroDuck.

These policies address different aspects of robot navigation:

- Target reaching.
- Obstacle avoidance.
- Visual navigation.
- Hierarchical skill selection.
- Reward optimization.
- Curriculum learning.

However, successful training does not necessarily mean tghat a policy performs well on independent scenarios.

In this tutorial, we will implement a unified evaluation framework that allows different MicroDuck polciies to be compare dusing the same experimental conditions.

```mermaid
flowchart TD

    A["Independent Test Scenarios"]

    A --> B["Target Reaching Policy"]
    A --> C["Obstacle Avoidance Policy"]
    A --> D["Visual Navigation Policy"]
    A --> E["Skill Selection Policy"]
    A --> F["Curriculum Learning Policy"]

    B --> G["Common MuJoCo Environment"]
    C --> G
    D --> G
    E --> G
    F --> G

    G --> H["Record Robot Behaviour"]

    H --> I["Navigation Metrics"]
    H --> J["Collision Metrics"]
    H --> K["Robot Trajectories"]
    H --> L["Failure Analysis"]

    I --> M["Experimental Report"]
    J --> M
    K --> M
    L --> M
```

### Learning Objectives

- Understand the difference between training, validation and testing.
- Design reproducible robot navigation experiments.
- Evaluate policies with different observation and action spaces.
- Record and visualize robot trajectories.
- Identify common failure conditions.
- Compare independent training runs.
- Present reinforcement learning results using appropriate metrics.

### Environment Setup

Open an Ubuntu or WSL2 terminal:

```bash
cd ~/RL_HRI

export HRI_ROOT="$(pwd)"

export RL_DIR="$HRI_ROOT/reinforcement_learning/python_rl"
```

Locate the MicroDuck RL installation:

```bash
if [ -d "$HRI_ROOT/external/microduck_rl" ]; then
    export MICRODUCK_RL="$HRI_ROOT/external/microduck_rl"
else
    export MICRODUCK_RL="$HRI_ROOT/microduck_rl"
fi
```

Define the execution function:

```bash
run_rl() {
    uv run \
        --with gymnasium \
        --with stable-baselines3 \
        --with tensorboard \
        --with matplotlib \
        "$@"
}
```

Set the evaluation scene:

```bash
export VISUAL_SCENE="$MICRODUCK_RL/src/mjlab_microduck/robot/microduck/scene_hri_visual.xml"
```

Reuse the pretrained motor policy:

```bash
echo "$MICRODUCK_POLICY"
```

If necessary:

```bash
find "$MICRODUCK_RL" -name "*.onnx"
```

```bash
export MICRODUCK_POLICY="/absolute/path/to/velstand.onnx"
```

---

## 2. Experimental Evaluation Protocol

### 2.1. Training, Validation and Testing

A complete reinforcement learning experiment should distinguish between three types of scenarios.

| Dataset | Purpose |
| --- | --- |
| Training | Learn policy parameters |
| Validation | Select checkpoints and hyperparameters |
| Testing | Measure final policy performance |

```mermaid
flowchart LR

    A["Training Scenarios"] --> B["Train Policy"]

    B --> C["Validation Scenarios"]

    C --> D["Select Best Checkpoint"]

    D --> E["Independent Test Scenarios"]

    E --> F["Final Results"]
```
Test scenarios should not be used to select the best checkpoint or modify reward weights.

If a policy is modified after examining test results, a new independent test set should be reserved for the final evaluation.

### 2.2. Policies to Evaluate

The previous tutorials introduced different policy interfaces.

| Policy | Observation Dimensions | Action Space |
| --- | ---: | --- |
| Target Reaching | 11 | Continuous |
| Obstacle Avoidance | 20 | Continuous |
| Visual Navigation | 12 | Continuous |
| Skill Selection | 12 | Discrete |
| Reward Design | 12 | Discrete |
| Curriculum Learning | 12 | Discrete |

The evaluator must provide each policy with the observation format used during training. The same pretrained ONNX motor policy is used by all navigation controllers.

### 2.3. Controlled Evaluation Conditions

All policies should use:

- The same evaluation scene.
- The same motor policy.
- Identical target positions.
- Identical initial robot conditions.
- The same maximum episode duration.
- The same collision detection mechanism.

Different policies may have received different amounts of training.

Consequently, a comparison of the available checkpoints is a descriptive performance comparison. To study learning efficiency or isolate a particular algorithmic improvement, matched training budgets and controlled training experiments are required.

### 2.4. Evaluation Scenarios


