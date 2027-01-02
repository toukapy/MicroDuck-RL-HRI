# Tutorial 02 - MicroDuck Motor Skills

## 1. Overview

In the previous tutorial, we learned how to control MicroDuck usign velocity, head and body commands.

In this tutorial, we will explore its pretrained motor skills and learn how to combine them into more complex behaviours.

By the end of this tutorial, you will be able to:

- Identify the available motor skills.
- Execute skills using ROS 2 services.
- Monitor the active motor policy.
- Request skills from Python.
- Detect motor policy transitions.
- Combine multiple skills into a sequence.
- Evaluate the execution of motor skills.

---

## 2. MicroDuck Motor Skills

MicroDuck uses different pretrained neural network policies to perform different types of movements.

Instead of programming the trajectory of each individual joint, we can request a particular motor skill.

### 2.1. Available Skills

Depending on the installed policy set, MicroDuck may provide the following capabilities:

| Skill | Description | ROS 2 interface |
|---|---|---|
| Walking | Locomotion and rotation | `/cmd_vel` |
| Idle standing | Maintain standing posture | `/cmd_vel` with zero velocity |
| Sit | Sit down | `/microduck/sit` |
| Stand up | Return from sitting | `/microduck/stand` |
| Left kick | Kick using the left foot | `/microduck/skill/kick_left` |
| Right kick | Kick using the right foot | `/microduck/skill/kick_right` |
| Ground pick | Perform a ground-picking movement | `/microduck/skill/ground_pick` |
| Roulade | Perform a rolling movement | `/microduck/skill/roulade` |

### 2.2. Control Architecture

```mermaid
flowchart TD

    A["High-Level Controller"]

    A --> B["Velocity Commands"]
    A --> C["Skill Requests"]

    B --> D["Locomotion Policy"]

    C --> E["Motor Skill Selection"]

    E --> F["Sit / Stand Policy"]
    E --> G["Ground Pick Policy"]
    E --> H["Kick Policy"]
    E --> I["Roulade Policy"]

    D --> J["Joint Targets"]
    F --> J
    G --> J
    H --> J
    I --> J

    J --> K["MuJoCo Simulation"]

    K --> L["Robot State"]
    L --> A
```

> [!IMPORTANT]
> 
> Motor skills are low-level motor capabilities.
> They do not automatically provide object detection, navigation or task planning.

For example, the ground-pìcking skill does not decide which object to pick up or how to reach it.

---

## 3. Exploring the Available Skills

#### Terminal 1 - Launch MicroDuck

Open an Ubuntu terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run sim scene:=flat camera:=false
```
Adjust the repository path if necessary.

#### Terminal 2 - Discover services

Open another Ubuntu terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42
```
List the available MicroDuck services:

```bash
pixi run ros2 service list | grep microduck
```
To display the services and their message types:

```bash
pixi run ros2 service list -t
```
Inspect a particular service:

```bash
pixi run ros2 service type /microduck/skill/ground_pick
```
Motor skill services use the following interface:

```text
std_srvs/srv/Trigger
```
Inspect its definition:

```bash
pixi run ros2 interface show std_srvs/srv/Trigger
```
Expected definition:

```text
---
bool success
string message
```
The service receives an empty request and returns whether the request was succesful, together with a message.

> [!NOTE]
> 
> A successful response indicates that the skill request was accepted. It does not necessarily mean that the movement has already finished.

### 3.1. Inspecting the downloaded policies

The upstream installation downloads a policy set containing ONNX models and a policy manifest.

Search for the manifest:

```bash
find "$HOME/microduck-policies" -name manifest.json
```
If you installed the policies elsewhere, modify the path.

Inspect the corresponding `manifest.json` to identify:

- Available policy names.
- ONNX model files.
- Policy configurations.
- Skill durations, when defined.
- Command encodings.
- Supported capabilities.

The manifest is especially useful when working with laternative policy sets or developing new motor skills.

---

## 4. Executing Motor Skills Manually

Before requesting a motor skill, stop keyboard teleoperation and any other controller publishing velocity commands.

Send a zero-velocity command:

```bash
pixi run ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
```

#### Terminal 3 - Monitor the current policy

Open another terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run ros2 topic echo /microduck/policy_state
```
Keep this terminañ running while testing the motor skills.

### 4.1. Sitting and standing

Request the sitting skill:

```bash
pixi run ros2 service call /microduck/sit std_srvs/srv/Trigger
```
Wait until MicroDuck finishes sitting.

Request the standing skill:

```bash
pixi run ros2 service call /microduck/stand std_srvs/srv/Trigger
```
Observe the policy transitions. A typical sequence is:

```mermaid
stateDiagram-v2

    [*] --> Walk

    Walk --> Sit: Request sit

    Sit --> Rise: Request stand

    Rise --> Walk: Movement completed
```
The `walk` policy can also maintain the robot standing when the velocity command is zero.

### 4.2. Ground-picking skill

Make sure MicroDuck is standing before continuing. Execute:

```bash
pixi run ros2 service call /microduck/skill/ground_pick std_srvs/srv/Trigger
```
MicroDuck should perform its pretrained ground-picking movement. Monitor the policy state during execution.

An expected transition is:

```text
walk
ground_pick
walk
```
This skill will be particularly useful in future tutorials involving object retrieval. However, a complete object retrieval system will also require:

1. Object detection.
2. Object localization.
3. Navigation towards the object.
4. Robot alignment.
5. Ground-picking skill execution.
6. Verification that the object was successfully picked up.

### 4.3. Kicking skills

Stop the current simulation with `Ctrl+C`.

Launch the ball environment:

```bash
pixi run sim scene:=ball camera:=false
```
Execute the left kick:

```bash
pixi run ros2 service call /microduck/skill/kick_left std_srvs/srv/Trigger
```
Wait until the skill finishes. Execute the right kick:

```bash
pixi run ros2 service call /microduck/skill/kick_right std_srvs/srv/Trigger
```
The upstream ball demonstration may automatically position the ball in front of the corresponding foot.

Therefore, this demonstration should not be considered evidence of autonomous ball localization or navigation.

### 4.4. ROulade

Return to the flat environment before testing this skill:

```bash
pixi run sim scene:=flat camera:=false
```
Make sure any previous simulation has been stopped. Execute:

```bash
pixi run ros2 service call /microduck/skill/roulade std_srvs/srv/Trigger
```
Observe how MicroDuck transitions between its locomotion policy and the rolling policy.

### 4.5. Resetting the simulation

If MicroDuck falls or becomes unstable, first stop running commands and then reset the simulation:

```bash
pixi run ros2 service call /microduck/reset std_srvs/srv/Trigger
```
Restart the simulation if the robot does not return to a valid initial state.

---

## 5. Creating a Python Skill Controller

We will now implement a reusable ROS 2 controller that requests skills and monitors their execution.

Unlike a controller based exclusively on `time.sleep()`, our controller will use `/microduck/policy_state` to observe motor policy transitions.

```mermaid
flowchart TD

    A["Select Motor Skill"]

    A --> B{"Robot in an appropriate state?"}

    B -->|No| C["Reject Request"]
    B -->|Yes| D["Call ROS 2 Service"]

    D --> E{"Request Accepted?"}

    E -->|No| C
    E -->|Yes| F["Monitor Policy State"]

    F --> G{"Expected Transition Observed?"}

    G -->|Yes| H["Finish"]
    G -->|Timeout| I["Stop Sequence and Report Error"]

    H --> J["Next Skill"]
```

### 5.1. Project structure

Create the following file inside the MicroDuck-RL-HRI repository:

```text
MicroDuck-RL-HRI/
└── robotics/
    └── python_ros2/
        ├── basic_control.py
        └── skill_controller.py
```
From the repository root:

```bash
mkdir -p robotics/python_ros2

nano robotics/python_ros2/skill_controller.py
```

### 5.2. Implementing the controller

The controller implements:

- ROS 2 service client.
- A subscriber to the active motor policy.
- Zero-velocity publishing during skill execution.
- Service availability checks.
- Request acceptance checks.
- Policy transition monitoring.
- Execution timeouts.
- Sequential skill execution.

<details>
<summary><b>View complete implementation — skill_controller.py</b></summary>

```python
import argparse
import time

import rclpy

from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from geometry_msgs.msg import Twist
from std_msgs.msg import String
from std_srvs.srv import Trigger


class MicroDuckSkillController(Node):

    SERVICES = {
        "sit": "/microduck/sit",
        "stand": "/microduck/stand",
        "kick_left": "/microduck/skill/kick_left",
        "kick_right": "/microduck/skill/kick_right",
        "ground_pick": "/microduck/skill/ground_pick",
        "roulade": "/microduck/skill/roulade",
    }

    # Verify these labels against /microduck/policy_state
    # if using a different upstream version.
    IDLE_STATE = "walk"
    SIT_STATE = "sit"
    RISE_STATE = "rise"

    def __init__(self):
        super().__init__("microduck_skill_controller")

        self.current_state = None
        self.state_history = []

        self.velocity_pub = self.create_publisher(
            Twist,
            "/cmd_vel",
            10,
        )

        self.state_sub = self.create_subscription(
            String,
            "/microduck/policy_state",
            self.state_callback,
            10,
        )

        self.clients = {
            name: self.create_client(
                Trigger,
                service,
            )
            for name, service in self.SERVICES.items()
        }

        # Keep the requested locomotion velocity at zero
        # while executing motor skills.
        self.stop_timer = self.create_timer(
            0.1,
            self.stop,
        )

        self.get_logger().info(
            "MicroDuck skill controller initialized"
        )

    def state_callback(self, msg):

        new_state = msg.data.strip()

        if new_state != self.current_state:

            self.current_state = new_state
            self.state_history.append(new_state)

            self.get_logger().info(
                f"Policy state: {new_state}"
            )

    def stop(self):

        self.velocity_pub.publish(Twist())

    def wait_until(
        self,
        condition,
        timeout,
        description,
    ):

        deadline = time.monotonic() + timeout

        while rclpy.ok():

            if condition():
                return

            if time.monotonic() >= deadline:
                raise TimeoutError(description)

            rclpy.spin_once(
                self,
                timeout_sec=0.1,
            )

        raise RuntimeError("ROS 2 context stopped")

    def hold_position(self, duration):

        deadline = time.monotonic() + duration

        while (
            rclpy.ok()
            and time.monotonic() < deadline
        ):

            rclpy.spin_once(
                self,
                timeout_sec=0.1,
            )

    def wait_for_robot(self):

        self.wait_until(
            lambda: (
                self.current_state is not None
                and self.velocity_pub.get_subscription_count() > 0
            ),
            timeout=15.0,
            description="Robot state or velocity subscriber not found",
        )

        self.hold_position(0.5)

    def call_skill(self, skill):

        if skill not in self.clients:
            raise ValueError(f"Unknown skill: {skill}")

        client = self.clients[skill]

        self.wait_until(
            client.service_is_ready,
            timeout=5.0,
            description=f"Service unavailable: {self.SERVICES[skill]}",
        )

        future = client.call_async(
            Trigger.Request()
        )

        self.wait_until(
            future.done,
            timeout=5.0,
            description=f"Service response timeout: {skill}",
        )

        response = future.result()

        if response is None:
            raise RuntimeError("Empty service response")

        if not response.success:

            raise RuntimeError(
                f"Skill rejected: {response.message}"
            )

        self.get_logger().info(
            f"Skill accepted: {skill}"
        )

        if response.message:

            self.get_logger().info(
                response.message
            )

    def observed_sequence(self, cursor, expected):

        index = 0

        for state in self.state_history[cursor:]:

            if state == expected[index]:

                index += 1

                if index == len(expected):
                    return True

        return False

    def execute_skill(
        self,
        skill,
        timeout=30.0,
    ):

        # Standing up requires the robot to be sitting.
        if skill == "stand":

            required_state = self.SIT_STATE

            expected = [
                self.RISE_STATE,
                self.IDLE_STATE,
            ]

        # Sitting starts from the locomotion policy.
        elif skill == "sit":

            required_state = self.IDLE_STATE

            expected = [
                self.SIT_STATE,
            ]

        # Episodic skills return to the locomotion policy.
        else:

            required_state = self.IDLE_STATE

            expected = [
                skill,
                self.IDLE_STATE,
            ]

        if self.current_state != required_state:

            raise RuntimeError(
                f"Cannot execute {skill}: "
                f"current state={self.current_state}, "
                f"required state={required_state}"
            )

        self.hold_position(0.5)

        if self.current_state != required_state:
            raise RuntimeError("Policy state changed before request")

        # Keep transitions occurring while waiting for the
        # service response, not only after acceptance.
        cursor = len(self.state_history)

        start_time = time.monotonic()

        self.call_skill(skill)

        self.wait_until(
            lambda: (
                self.observed_sequence(cursor, expected)
                and self.current_state == expected[-1]
            ),
            timeout=timeout,
            description=f"Expected policy transition missing: {skill}",
        )

        elapsed = time.monotonic() - start_time

        self.get_logger().info(
            f"{skill}: expected policy state reached "
            f"in {elapsed:.2f} seconds"
        )

        return elapsed

    def execute_sequence(
        self,
        skills,
        timeout=30.0,
        sit_hold=3.0,
    ):

        results = []

        for skill in skills:

            self.get_logger().info(
                f"Executing skill: {skill}"
            )

            duration = self.execute_skill(
                skill,
                timeout=timeout,
            )

            results.append({
                "skill": skill,
                "transition_time": duration,
            })

            if skill == "sit":

                # Reaching the sit policy state does not
                # prove that the body has fully settled.
                self.hold_position(sit_hold)

            else:

                self.hold_position(1.0)

        return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "skills",
        nargs="+",
        choices=list(MicroDuckSkillController.SERVICES),
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--sit-hold",
        type=float,
        default=3.0,
    )

    args = parser.parse_args()

    if args.timeout <= 0 or args.sit_hold < 0:
        parser.error("Invalid timeout or hold duration")

    rclpy.init(
        args=[],
        signal_handler_options=SignalHandlerOptions.NO,
    )

    controller = MicroDuckSkillController()

    try:

        controller.wait_for_robot()

        results = controller.execute_sequence(
            skills=args.skills,
            timeout=args.timeout,
            sit_hold=args.sit_hold,
        )

        print("\nPolicy transition summary")

        for result in results:

            print(
                f"{result['skill']}: "
                f"{result['transition_time']:.2f} s"
            )

    except KeyboardInterrupt:

        controller.get_logger().warning(
            "Sequence interrupted"
        )

    except Exception as error:

        controller.get_logger().error(
            f"Sequence stopped: {error}"
        )

    finally:

        if rclpy.ok():

            controller.stop_timer.cancel()

            for _ in range(5):

                controller.stop()
                time.sleep(0.1)

        controller.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
```

</details>

### 5.3. Important Implementation details

The controller verifies the expected sequence of motor policy states rather than assuming that a movement has finished after a fixed delay.

For example:

```text
walk → ground_pick → walk
```
However, motor policy transitions do not guarantee that:

- The robot remained balanced.
- The intended object was grasped.
- The ball was successfully kicked.
- The body reached the desired physical posture.

These conditions require additional sensor feedback.

Furthermore, the transition to `sit` can indicate the start of the sitting policy rather than the completion of the physical movement.

The controller therefore includes a configurable settling period before continuing.

> [!IMPORTANT]
>
> Interrupting the Python controller or reaching a timeout does not necessarily cancel a motor skill that has already been accepted by the policy node. Inspect the simulation before requesting another skill.

---

## 6. Executing Automatic Skill Sequences

Launch the simulation in Terminal 1:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run sim scene:=flat camera:=false
```
In Terminal 2, define the location of the controller:

```bash
export HRI_ROOT="$HOME/RL_HRI"

export SKILL_CONTROLLER="$HRI_ROOT/robotics/python_ros2/skill_controller.py"

export ROS_DOMAIN_ID=42

cd "$HRI_ROOT/microduck_ros2"
```

### Experiment A - Execute one skill

```bash
pixi run python "$SKILL_CONTROLLER" ground_pick
```

### Experiment B - Sitting and standing

```bash
pixi run python "$SKILL_CONTROLLER" sit stand
```
Increase the sitting duration if desired:

```bash
pixi run python "$SKILL_CONTROLLER" sit stand --sit-hold 5
```

### Experiment C - Combined behaviour

```bash
pixi run python "$SKILL_CONTROLLER" ground_pick sit stand
```
The controller will request each skill sequentially.

```mermaid
flowchart TD

    A["Standing"]

    A --> B["Ground Pick"]
    B --> C["Return to Locomotion Policy"]

    C --> D["Sit"]

    D --> E["Wait"]

    E --> F["Stand Up"]

    F --> G["Return to Locomotion Policy"]

    G --> H["Sequence Completed"]
```
Expected terminal output:

```text
Policy state: walk

Executing skill: ground_pick
Skill accepted: ground_pick
Policy state: ground_pick
Policy state: walk

Executing skill: sit
Skill accepted: sit
Policy state: sit

Executing skill: stand
Skill accepted: stand
Policy state: rise
Policy state: walk

Policy transition summary
...
```
The exact messages and execution times depend on the installed policy set and simulation performance.

### Experiment D - Kicking sequence

Restart the simulation using the ball scene:

```bash
pixi run sim scene:=ball camera:=false
```
Execute:

```bash
pixi run python "$SKILL_CONTROLLER" kick_left kick_right
```

---

## 7. Evaluating Motor Skills

Evaluating a motor skill requires distinguishing between software execution and physical task success.

### 7.1. Evaluation metrics

| Metric | Description |
|---|---|
| Acceptance rate | Percentage of skill requests accepted |
| Transition success rate | Percentage of trials with the expected policy transitions |
| Execution time | Time required to observe the expected policy state |
| Physical success rate | Percentage of trials accomplishing the intended movement or task |
| Fall rate | Percentage of trials resulting in a fall |
| Final stability | Ability to maintain a stable posture after execution |

For discrete trials, the physical success rate can be calculated as:

$$
Success\ Rate =
\frac{N_{successful\ trials}}{N_{total\ trials}}
\times 100
$$

Define what constitutes physical success before beginning the experiments.

For example:

| Skill | Physical success criterion |
|---|---|
| Sit | Robot reaches and maintains the sitting posture |
| Stand | Robot returns to a stable standing posture |
| Ground pick | Robot completes the intended picking movement without falling |
| Kick | Robot contacts and displaces the ball |
| Roulade | Robot completes the rolling motion and recovers |

If the purpose of ground picking is object retrieval, successful grasping must be evaluated separately.

### 7.2. Recording the experiments

Record the main ROS 2 topics using rosbag, if installed:

```bash
mkdir -p ~/RL_HRI/robotics/recordings
```

```bash
pixi run ros2 bag record \
    -o ~/RL_HRI/robotics/recordings/skills_test_01 \
    /microduck/policy_state \
    /microduck/joint_targets \
    /joint_states \
    /odom \
    /imu/data \
    /cmd_vel \
    /clock
```
Execute the desired motor skill while recording. Press `Crtl+C` to finish the recording. Inspect the recorded data:

```bash
pixi run ros2 bag info ~/RL_HRI/robotics/recordings/skills_test_01
```
Use unique output directory names for subsequent trials.

The `/clock` topic can be used to calculate simulation-time durations independently of wall-clock performance.

### 7.3. Suggested experimental protocol

For each available motor skill:

1. Reset the simulation.
2. Wait until the robot reaches a valid initial posture.
3. Start recording.
4. Execute the motor skill.
5. Monitor policy transitions.
6. Check the physical outcome.
7. Save the results.
8. Repeat the experiment five times.

Create a results table:

| Skill | Trials | Accepted | Expected transitions | Physical successes | Falls |
|---|---:|---:|---:|---:|---:|
| Sit | 5 | | | | |
| Stand | 5 | | | | |
| Ground pick | 5 | | | | |
| Left kick | 5 | | | | |
| Right kick | 5 | | | | |
| Roulade | 5 | | | | |

For the stand trials, use a correctly seated initial state rather than the default standing position.

The objective is to identify which motor skills can be reliably reused in more complex robotics applications.

---

**MicroDuck-RL-HRI — Open Research and Simulation Framework**
