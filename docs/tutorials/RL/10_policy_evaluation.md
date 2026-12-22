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
- 
