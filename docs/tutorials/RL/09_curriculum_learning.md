# Tutorial 09 - Curriculum Learning with MicroDuck

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Curriculum Learning Design](#2-curriculum-learning-design)
- [3. Generate Progressive Training Scenarios](#3-generate-progressive-training-scenarios)
- [4. Implement the Curriculum Scheduler](#4-implement-the-curriculum-scheduler)
- [5. Train MicroDuck with Curriculum Learning](#5-train-microduck-with-curriculum-learning)
- [6. Evaluation and Experimental Comparison](#6-evaluation-and-experimental-comparison)
- [7. Further Experiments](#7-further-experiments)

## 1. Overview

In previous tutorials, MicroDuck learned to navigate towards targets, avoid obstacles, interpret visual observations and select approrpiate navigation skills.

However, training a reinforcement learning agent directly on complex tasks can make learning difficult, particularly when successful episodes are infrequent during the initial training stages.


