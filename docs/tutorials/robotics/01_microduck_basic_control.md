# Tutorial 01 - MicroDuck Basic Control

## 1. Overview

In this tutorial, we will control MicroDuck in MuJoCo using ROS 2 and its existing pretrained locomotion policy.

By the end of this tutorial, you will be able to:

- Control MicroDuck using a keyboard.
- Send linear and angular velocity commands.
- Control the orientation of its head.
- Modify its body posture.
- Execute predefined motor skills.
- Read the robot state through ROS 2.
- Implement a Python node to control the robot automatically.

This tutorial does not require training a new reinforcement learning policy.

## 2. Control Architecture

MicroDuck already has pretrained motor policies responsible for maintaining balance and coordinating its joints.

Instead of controlling individual motors directly, we will send high-level commands to these policies.

```mermaid
flowchart TD

    A["Keyboard / Python Controller"]

    A --> B["ROS 2 Commands"]

    B --> C["MicroDuck Motor Policy"]

    C --> D["Joint Targets"]

    D --> E["MuJoCo Simulation"]

    E --> F["Robot State and Sensors"]

    F --> C
    F --> A
```
This allows us to focus on robot behaviour without implementing bipodal locomotion from scratch.

---

## 3. Launching MicroDuck

Open an Ubuntu Terminal. Define the location of your repositories:

```bash
export HRI_ROOT="$HOME/RL_HRI"
export MICRODUCK_ROS2="$HRI_ROOT/microduck_ros2"
```
Modify these paths if your repositories are installed elsewhere. 

Navigate to the MicroDuck ROS 2 repository:

```bash
cd "$MICRODUCK_ROS2"
```
Verify the ROS 2 installation:

```bash
pixi run ros2 --help
```
If the repository has not yet been built, follow Installation Tutorial 05 and execute:

```bash
pixi install
pixi run fetch
pixi run build
```

### Terminal 1 - Simulation

```bash
export ROS_DOMAIN_ID=42

pixi run sim scene:=flat camera:=false
```
We disable the camera because it is not required for this tutorial.

The MuJoCo simulation should open and MicroDuck should remain standing on the ground.

> [!IMPORTANT]
> Keep this terminal running throughout the tutorial.

> [!NOTE]
> Use the same `ROS_DOMAIN_ID` in every terminal.

---

## 4. Exploring the ROS 2 Interface

Open a second Ubuntu terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42
```
List the active nodes:

```bash
pixi run ros2 node list
```
List the available topics:

```bash
pixi run ros2 topic list
```
List the available services:

```bash
pixi run ros2 service list
```

### 4.1. Main control interfaces

| Interface | Type | Purpose |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Locomotion |
| `/microduck/head_cmd` | `std_msgs/msg/Float64MultiArray` | Head orientation |
| `/microduck/body_cmd` | `std_msgs/msg/Float64MultiArray` | Body posture |
| `/microduck/joint_targets` | `sensor_msgs/msg/JointState` | Motor policy output |
| `/joint_states` | `sensor_msgs/msg/JointState` | Joint feedback |
| `/odom` | `nav_msgs/msg/Odometry` | Robot position and velocity |
| `/imu/data` | `sensor_msgs/msg/Imu` | Orientation and motion |
| `/microduck/policy_state` | `std_msgs/msg/String` | Current motor policy |
| `/microduck/reset` | `std_srvs/srv/Trigger` | Reset simulation |

> [!NOTE]
> The available interfaces may vary depending on the installed version of `microduck_ros2`.

---

## 5. Keyboard Control

The ROS 2 integration provides a keyboard teleoperation interface. In terminal 2, execute:

```bash
pixi run keyboard
```
The keyboard documentation will appear in the terminal. The most relevant controls are:

| Key | Action |
|---|---|
| `i` | Move forward |
| `,` | Move backward |
| `j` | Turn left |
| `l` | Turn right |
| `k` | Stop |
| `q` | Increase speed |
| `z` | Decrease speed |

Keep the keyboard terminal focused while controlling the robot. Press `k` to stop the robot before closing teleoperation with `Ctrl+C`.

> [!IMPORTANT]
> Do not run keyboard teleoperation and an autonomous controller simultaneously. Both publish command to `/cmd_vel`.

---

## 6. Controlling MicroDuck Through ROS 2 Topics

### 6.1. Linear and angular velocity

MicroDuck receives locomotion commands through `/cmd_vel`. The most relevant fields are:

| Field | Movement | Unit |
|---|---|---|
| `linear.x` | Forward/backward | m/s |
| `linear.y` | Left/right | m/s |
| `angular.z` | Rotation | rad/s |

```mermaid
flowchart LR

    A["Velocity Command"]

    A --> B["linear.x: Forward / Backward"]
    A --> C["linear.y: Left / Right"]
    A --> D["angular.z: Rotation"]
```
Verify that the topic has a subscriber:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

#### Move forward

```bash
pixi run ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
```

#### Move backward

```bash
pixi run ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: -0.15}}"
```

#### Turn left

```bash
pixi run ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.8}}"
```

#### Turn right

```bash
pixi run ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: -0.8}}"
```

#### Move sideways

```bash
pixi run ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {y: 0.15}}"
```

> [!NOTE]
> Test each command separately. Press `Ctrl+C` to terminate the current publisher before executing another command.

#### Stop MicroDuck

```bash
pixi run ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
```

> [!IMPORTANT]
> Stopping a publisher does not necessarily reset the last velocity command. Explicitly send a zero-velocity command after each test.

The commanded velocity may differ from the actual robot velocity. This depends on the motor policy and the simulated dynamics.

---

## 7. Head and Body Control

Head and body commands are particularly useful for human-robot interaction applications, including greeting, gaze following and joint attention.

### 7.1. Head orientation

The `/microduck/head_cmd/` topic receives four values:

```text
[neck_pitch, head_pitch, head_yaw, head_roll]
```
All values are expressed in radians.

| Parameter | Description |
|---|---|
| `neck_pitch` | Neck inclination |
| `head_pitch` | Head movement up/down |
| `head_yaw` | Head rotation left/right |
| `head_roll` | Lateral head inclination |

#### Rotate the head

```bash
pixi run ros2 topic pub --once /microduck/head_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.3, 0.0]}"
```
Rotate it in the opposite direction:

```bash
pixi run ros2 topic pub --once /microduck/head_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, -0.3, 0.0]}"
```

#### Change head pitch

```bash
pixi run ros2 topic pub --once /microduck/head_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.0, 0.0]}"
```

#### Tilt the head

```bash
pixi run ros2 topic pub --once /microduck/head_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.15]}"
```

#### Return to the neutral head position

```bash
pixi run ros2 topic pub --once /microduck/head_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.0]}"
```

### 7.2. Body posture

The `/microduck/body_cmd` topic receives six values:

```text
[x, y, z, roll, pitch, yaw]
```
Translations are expressed in metres and rotations in radians.

The following example requests a slightly lower body position and a forward/bacward inclination:

```bash
pixi run ros2 topic pub --once /microduck/body_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, -0.02, 0.0, 0.1, 0.0]}"
```
Return to the neutral body posture:

```bash
pixi run ros2 topic pub --once /microduck/body_cmd std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

> [!IMPORTANT]
> Head and body commands are interpreted by the motor policy.
> They are not direct actuator position commands. The response depends on the capabilities and training of the loaded policy.

---

## 8. Executing Predefined Motor Skills

Depending on the downloaded motor policies, MicroDuck can execute additional motor skills through ROS 2 services.

Check which skills are available:

```bash
pixi run ros2 service list | grep microduck
```
Possible services include:

| Service | Action |
|---|---|
| `/microduck/sit` | Sit down |
| `/microduck/stand` | Stand up |
| `/microduck/skill/kick_left` | Kick with the left foot |
| `/microduck/skill/kick_right` | Kick with the right foot |
| `/microduck/skill/ground_pick` | Ground-picking movement |
| `/microduck/skill/roulade` | Roll over |
| `/microduck/reset` | Reset the simulation |

Only execute services that appear in your service list.

#### Sit down

```bash
pixi run ros2 service call /microduck/sit std_srvs/srv/Trigger
```

#### Stand up

```bash
pixi run ros2 service call /microduck/stand std_srvs/srv/Trigger
```

#### Execute a ground-picking movement

```bash
pixi run ros2 service call /microduck/skill/ground_pick std_srvs/srv/Trigger
```
The ground-picking policy can be useful as a starting point for object retrieval projects.

However, executing this skill does not guarantee that an object has been successfully detected, approached or grasped. These capabilities must be evaluated separately.

#### Monitor the current policy

In another terminal:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42

pixi run ros2 topic echo /microduck/policy_state
```
Wait for the current skill to finish before starting another one.

A successful service response does not necessarily indicate that the entire physical movement has been completed.

---

## 9. Monitoring the Robot State

A robot controller should not only send commands but also receive feedback from the robot.

### 9.1. Joint States

```bash
pixi run ros2 topic echo /joint_states --once
```
The message contains information such as:

- Joint names.
- Joint positions.
- Joint velocities, when provided.
- Joint efforts, when provided.

Joint positions are expressed to radians for rotational joints.

### 9.2. Odometry

```bash
pixi run ros2 topic echo /odom --once
```
Odometry provides information about:

- Robot position.
- Robot orientation.
- Linear velocity.
- Angular velocity.

In this simulation, odometry is obtained from the simulated ground-truth state. A physical robot may require independent localization and state estimation.

### 9.3. IMU

```bash
pixi run ros2 topic echo /imu/data --once
```
The IMU provides information about the orientation and motion of the robot's body.

This information can later be used for:

- Fail detection.
- Stability estimation.
- Motion analysis.
- Behaviour supervision.

### 9.4. Topic frequency

Check whether the robot is continuously publishing its state:

```bash
pixi run ros2 topic hz /joint_states
```

```bash
pixi run ros2 topic hz /odom
```

### 9.5. ROS 2 transformations

Inspect the transformation between the odometry and robot frames:

```bash
pixi run ros2 run tf2_ros tf2_echo odom base_footprint
```
This will be useful in future tutorials involving navigation, object localization and spatial interactions.

---

## 10. Implementing a Python Controller

We will now implement a Python ROS 2 node that executes a predefined sequence of movements.

The controller will:

1. Wait until the control topics have subscribers.
2. Move forward.
3. Stop.
4. Turn.
5. Stop.
6. Move its head from side to side.
7. Return to a neutral position.

### 10.1. Project structure

Create the following directory inside the MicroDuck-RL-HRI repository:

```bash
cd ~/RL_HRI

mkdir -p robotics/python_ros2
```
The project structure should now include:

```text
MicroDuck-RL-HRI/
├── docs/
│   └── tutorials/
│       └── robotics/
│           └── 01_microduck_basic_control.md
├── external/
├── reinforcement_learning/
└── robotics/
    └── python_ros2/
        └── basic_control.py
```
Create the file:

```bash
nano robotics/python_ros2/basic_control.py
```

### 10.2. Controller implementation

<details>
<summary><b>View complete implementation — basic_control.py</b></summary>

```python
import time

import rclpy

from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray


class MicroDuckController(Node):

    def __init__(self):
        super().__init__("microduck_basic_controller")

        self.velocity_pub = self.create_publisher(
            Twist,
            "/cmd_vel",
            10,
        )

        self.head_pub = self.create_publisher(
            Float64MultiArray,
            "/microduck/head_cmd",
            10,
        )

        self.body_pub = self.create_publisher(
            Float64MultiArray,
            "/microduck/body_cmd",
            10,
        )

        self.get_logger().info(
            "MicroDuck controller initialized"
        )

    def wait_for_robot(self, timeout=15.0):

        start = time.monotonic()

        publishers = [
            self.velocity_pub,
            self.head_pub,
            self.body_pub,
        ]

        while rclpy.ok():

            if all(
                pub.get_subscription_count() > 0
                for pub in publishers
            ):
                self.get_logger().info(
                    "Robot control topics connected"
                )
                return True

            if time.monotonic() - start > timeout:
                self.get_logger().error(
                    "Required subscribers not found"
                )
                return False

            rclpy.spin_once(
                self,
                timeout_sec=0.1,
            )

        return False

    def send_velocity(
        self,
        vx=0.0,
        vy=0.0,
        wz=0.0,
    ):

        msg = Twist()

        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)

        self.velocity_pub.publish(msg)

    def send_head(
        self,
        neck_pitch=0.0,
        head_pitch=0.0,
        head_yaw=0.0,
        head_roll=0.0,
    ):

        msg = Float64MultiArray()

        msg.data = [
            float(neck_pitch),
            float(head_pitch),
            float(head_yaw),
            float(head_roll),
        ]

        self.head_pub.publish(msg)

    def send_body(
        self,
        x=0.0,
        y=0.0,
        z=0.0,
        roll=0.0,
        pitch=0.0,
        yaw=0.0,
    ):

        msg = Float64MultiArray()

        msg.data = [
            float(x),
            float(y),
            float(z),
            float(roll),
            float(pitch),
            float(yaw),
        ]

        self.body_pub.publish(msg)

    def move(
        self,
        duration,
        vx=0.0,
        vy=0.0,
        wz=0.0,
    ):

        end_time = time.monotonic() + duration

        while (
            rclpy.ok()
            and time.monotonic() < end_time
        ):

            self.send_velocity(vx, vy, wz)

            rclpy.spin_once(
                self,
                timeout_sec=0.0,
            )

            time.sleep(0.1)

        self.stop()

    def stop(self):

        self.send_velocity()

    def look(
        self,
        duration=1.0,
        neck_pitch=0.0,
        head_pitch=0.0,
        head_yaw=0.0,
        head_roll=0.0,
    ):

        self.stop()

        end_time = time.monotonic() + duration

        while (
            rclpy.ok()
            and time.monotonic() < end_time
        ):

            self.send_velocity()

            self.send_head(
                neck_pitch,
                head_pitch,
                head_yaw,
                head_roll,
            )

            rclpy.spin_once(
                self,
                timeout_sec=0.0,
            )

            time.sleep(0.1)

    def neutral(self):

        self.stop()
        self.send_head()
        self.send_body()

    def execute_demo(self):

        self.get_logger().info(
            "Returning to neutral position"
        )

        self.neutral()
        self.move(duration=1.0)

        self.get_logger().info(
            "Moving forward"
        )

        self.move(
            duration=3.0,
            vx=0.2,
        )

        self.move(duration=1.0)

        self.get_logger().info(
            "Turning left"
        )

        self.move(
            duration=2.0,
            wz=0.8,
        )

        self.move(duration=1.0)

        self.get_logger().info(
            "Looking to one side"
        )

        self.look(
            duration=2.0,
            head_yaw=0.3,
        )

        self.get_logger().info(
            "Looking to the opposite side"
        )

        self.look(
            duration=2.0,
            head_yaw=-0.3,
        )

        self.get_logger().info(
            "Returning to neutral position"
        )

        self.neutral()
        self.move(duration=1.0)

        self.get_logger().info(
            "Demonstration completed"
        )


def main():

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    controller = MicroDuckController()

    try:

        if controller.wait_for_robot():
            controller.execute_demo()

    except KeyboardInterrupt:

        controller.get_logger().info(
            "Demonstration interrupted"
        )

    finally:

        if rclpy.ok():

            # Attempt to leave the simulated robot
            # in a neutral, stationary state.

            for _ in range(5):

                controller.neutral()
                time.sleep(0.1)

        controller.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
```

</details>

### 10.3. Running the controller

Make sure that the simulation is running in Terminal 1. In terminal 2:

```bash
export HRI_ROOT="$HOME/RL_HRI"

export MICRODUCK_ROS2="$HRI_ROOT/microduck_ros2"

export ROS_DOMAIN_ID=42

cd "$MICRODUCK_ROS2"
```
Run the controller using the ROS 2 Pixi environment:

```bash
pixi run python "$HRI_ROOT/robotics/python_ros2/basic_control.py"
```
Do not execute the script using a different Python virtual environment, since it may not have ROS 2 installed.

### 10.4. Understanding the limitations

This is an open-loop controller. For example, the movement command does not guarantee that MicroDuck travels exactly those metres.

The actual displacement depends on:

- Locomotion policy accuracy.
- Acceleration and deceleration.
- Robot stability.
- Ground friction.
- Simulation Speed.

The demonstration uses wall-clock time rather than simulation time, so the resulting displacement can also vary with the simulation's real-time performance.

A closed-loop controller using odometry will be necessary for precise position and orientation control.

---

## 11. Recording and Evaluating Robot Movements

ROS 2 allows us to record the robot state and commands for subsequent analysis.

Open another terminal while the simulation is running:

```bash
cd ~/RL_HRI/microduck_ros2

export ROS_DOMAIN_ID=42
```
Check whether rosbag is available:

```bash
pixi run ros2 bag --help
```
If available, record the main control and feedback topics:

```bash
mkdir -p ~/RL_HRI/robotics/recordings

pixi run ros2 bag record \
    -o ~/RL_HRI/robotics/recordings/basic_control \
    /cmd_vel \
    /microduck/head_cmd \
    /microduck/body_cmd \
    /microduck/policy_state \
    /joint_states \
    /odom \
    /imu/data \
    /clock
```
Execute the Python demonstration again. Stop recording with `Ctrl+C` when the demonstration finishes.

Inspect the recorded data:

```bash
pixi run ros2 bag info ~/RL_HRI/robotics/recordings/basic_control
```
Use a different output directory for each recording.

These recordings can be used to evaluate the difference between requested and actual robot behaviour.

---

## 12. Exercises

### Exercise 1 - Automatic movement sequence

Modify `basic_control.py` to make MicroDuck follow an approximately square trajectory.

Combine forward movements and rotations.

Observe how the final position differs from the original position.

### Exercise 2 - Greeting behaviour

Create a sequence that makes MicroDuck:

1. Remain standing.
2. Turn its head towards a person.
3. Perform two short head nods.
4. Tilt its head.
5. Return to a neutral position.

This exercise introduces the motor behaviours required for future human-robot interaction applications.

### Exercise 3 - Head scanning

Implement a head scanning behaviour that progressively changes `head_yaw` between -0.3 and 0.3 radians.

Compare continuous movements with abrupt changes in head orientation.

### Exercise 4 - Robot feedback

Create a ROS 2 subscriber to `/odom`.

Print MicroDuck's current position and calculate the distance travelled after each movement.

### Exercise 5 - Motor Skill execution

Create a controller that:

1. Moves forward.
2. Stops.
3. Requests the sitting skill.
4. Waits for the appropriate policy state.
5. Requests the standing skill.

Use ROS 2 service clients instead of terminal commands.

---

**MicroDuck-RL-HRI — Open Research and Simulation Framework**
