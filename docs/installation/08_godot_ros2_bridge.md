
# Step 08 — Godot and ROS 2 Communication

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Launch MicroDuck and ROSBridge](#2-launch-microduck-and-rosbridge)
- [3. Implement the ROSBridge Client](#3-implement-the-rosbridge-client)
- [4. Implement Keyboard Control](#4-implement-keyboard-control)
- [5. Verify Communication](#5-verify-communication)
- [6. Robot State Synchronization](#6-robot-state-synchronization)
- [7. Troubleshooting](#7-troubleshooting)
- [8. Completion Checklist](#8-completion-checklist)

---

## 1. Overview

This tutorial establishes bidirectional communication between
Godot and the MicroDuck ROS 2 simulation using ROSBridge.

Godot runs natively on Windows, while MicroDuck, MuJoCo,
ROS 2 and ROSBridge run inside Ubuntu (WSL2).

The main objectives are to:

- Connect Godot to ROSBridge.
- Publish ROS 2 messages from Godot.
- Subscribe to robot joint states.
- Control MicroDuck using keyboard input.
- Receive and process robot state information.
- Prepare the infrastructure for future HRI applications.

### Communication Architecture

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

        A["<b>User Input</b><br/>Keyboard · Gamepad · Future VR"]

        B["<b>Godot Engine</b><br/>Interaction Environment"]

        C["<b>ROSBridge Client</b><br/>GDScript · WebSocketPeer"]

        A --> B
        B <--> C

    end

    subgraph WSL["Ubuntu WSL2"]

        D["<b>ROSBridge Server</b><br/>WebSocket · Port 9090"]

        E["<b>ROS 2</b><br/>Topics · Services"]

        F["<b>MicroDuck Policy</b><br/>ONNX Inference"]

        G["<b>MuJoCo</b><br/>Physics Simulation"]

        D <--> E
        E <--> F
        F <--> G

        G -->|Robot State| E

    end

    C <-->|JSON Messages| D

    classDef interaction fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef application fill:#263238,color:#ffffff,stroke:#607d8b
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef policy fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A interaction
    class B application
    class C,D,E communication
    class F policy
    class G simulation
```

<p align="center">
    <img src="../images/08_godot_ros2/godot_mujoco_integration.png"
         alt="Godot and MicroDuck MuJoCo simulation running simultaneously"
         width="850">
</p>

<p align="center">
    <i>Godot running on Windows alongside the MicroDuck simulation in WSL2.</i>
</p>

> [!NOTE]
> MuJoCo remains responsible for robot physics and motor policy
> execution.
>
> Godot acts as an external interaction and visualization environment.
> It does not replace the MuJoCo physics simulation.

---

## 2. Launch MicroDuck and ROSBridge

Three separate terminals will be used to launch and inspect
the simulation infrastructure.

### 2.1. Terminal 1 - MicroDuck Simulation

Open Ubuntu:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```

Launch the simulation:

```bash
pixi run sim
```

The MuJoCo simulation window should appear.

Keep the terminal running.

### 2.2. Terminal 2 - ROSBridge

Open another Ubuntu terminal:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
Launch ROSBridge:

```bash
pixi run ros2 launch rosbridge_server \
    rosbridge_websocket_launch.xml \
    address:=127.0.0.1 \
    port:=9090
```

The server should be accessible from Windows at:

```text
ws://127.0.0.1:9090
```

This assumes that Windows-to-WSL localhost forwarding is working.

### 2.3. Terminal 3 - ROS 2 Inspection

Open another Ubuntu terminal:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
List the available topics:

```bash
pixi run ros2 topic list -t
```

Verify the velocity command topic:

```bash
pixi run ros2 topic type /cmd_vel
```

Expected message type:

```text
geometry_msgs/msg/Twist
```

Verify the robot joint state topic:

```bash
pixi run ros2 topic type /joint_states
```

Expected message type:

```text
sensor_msgs/msg/JointState
```

The following interfaces will be used throughout this tutorial:

| Topic | Message Type | Direction |
| :--- | :--- | :--- |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Godot → ROS 2 |
| `/joint_states` | `sensor_msgs/msg/JointState` | ROS 2 → Godot |

Verify that `/cmd_vel` has an active subscriber:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

> [!IMPORTANT]
> The following scripts assume that these topic names and message
> types match the installed MicroDuck ROS 2 version.
>
> Adapt them if the upstream integration uses different interfaces.

### 2.4. Verify Windows Connectivity

From Windows PowerShell, navigate to the MicroDuck-HRI
repository root and execute:

```powershell
.\scripts\windows\check_rosbridge.ps1
```

Alternatively:

```powershell
Test-NetConnection -ComputerName 127.0.0.1 -Port 9090
```

Expected result:

```text
TcpTestSucceeded : True
```

Do not continue until ROSBridge is accessible from Windows.

---

## 3. Implement the ROSBridge Client

Open the MicroDuck-RL-HRI project in Godot.

Open the main scene created in Step 07:

```text
res://scenes/main.tscn
```

Add a new `Node` as a child of `Main`.

Rename it:

```text
ROSBridge
```

The scene tree should resemble:

```text
Main (Node3D)
├── Ground (MeshInstance3D)
├── TestObject (MeshInstance3D)
├── Camera3D
├── DirectionalLight3D
└── ROSBridge (Node)
```

Attach a new GDScript to the `ROSBridge` node.

Save it as:

```text
res://scripts/communication/rosbridge_client.gd
```

### 3.2. Create the WebSocket Client

Replace the script contents with the following code:

```gdscript
class_name ROSBridgeClient
extends Node

signal connected
signal disconnected
signal message_received(topic: String, message: Dictionary)

@export var server_url: String = "ws://127.0.0.1:9090"
@export var reconnect_interval: float = 3.0
@export var connection_timeout: float = 10.0
@export var debug_messages: bool = false

var socket: WebSocketPeer = WebSocketPeer.new()

var was_connected: bool = false
var retry_timer: float = 0.0
var connection_elapsed: float = 0.0


func _ready() -> void:
    connect_to_rosbridge()


func connect_to_rosbridge() -> void:
    socket = WebSocketPeer.new()
    connection_elapsed = 0.0
    retry_timer = 0.0

    print("[ROSBridge] Connecting to ", server_url)

    var error := socket.connect_to_url(server_url)

    if error != OK:
        push_warning(
            "[ROSBridge] Connection error: " + str(error)
        )


func _process(delta: float) -> void:
    socket.poll()

    var state := socket.get_ready_state()

    match state:

        WebSocketPeer.STATE_CONNECTING:

            connection_elapsed += delta

            if connection_elapsed >= connection_timeout:
                push_warning("[ROSBridge] Connection timed out.")

                socket = WebSocketPeer.new()
                retry_timer = 0.0

        WebSocketPeer.STATE_OPEN:

            retry_timer = 0.0

            if not was_connected:
                was_connected = true

                print("[ROSBridge] Connected successfully.")

                connected.emit()

            while socket.get_available_packet_count() > 0:

                var packet := socket.get_packet()

                process_message(
                    packet.get_string_from_utf8()
                )

        WebSocketPeer.STATE_CLOSING:
            pass

        WebSocketPeer.STATE_CLOSED:

            if was_connected:
                was_connected = false

                print("[ROSBridge] Disconnected.")
                print(
                    "[ROSBridge] Close code: ",
                    socket.get_close_code()
                )

                disconnected.emit()

            retry_timer += delta

            if retry_timer >= reconnect_interval:
                connect_to_rosbridge()


func is_connected_to_rosbridge() -> bool:
    return socket.get_ready_state() == WebSocketPeer.STATE_OPEN


func send_json(data: Dictionary) -> bool:

    if not is_connected_to_rosbridge():

        push_warning(
            "[ROSBridge] Cannot send: socket is not open."
        )

        return false

    var json_message := JSON.stringify(data)

    var error := socket.send_text(json_message)

    if error != OK:

        push_warning(
            "[ROSBridge] Send error: " + str(error)
        )

        return false

    if debug_messages:
        print("[ROSBridge] TX: ", json_message)

    return true


func process_message(raw_message: String) -> void:

    if debug_messages:
        print("[ROSBridge] RX: ", raw_message)

    var parsed: Variant = JSON.parse_string(raw_message)

    if not parsed is Dictionary:
        return

    var data: Dictionary = parsed

    if data.get("op", "") == "status":

        print(
            "[ROSBridge] Status: ",
            data.get("level", ""),
            " ",
            data.get("msg", "")
        )

        return

    if data.get("op", "") != "publish":
        return

    var topic: String = str(data.get("topic", ""))

    var message: Variant = data.get("msg", {})

    if message is Dictionary:
        message_received.emit(topic, message)


func advertise(
    topic: String,
    message_type: String
) -> bool:

    return send_json({
        "op": "advertise",
        "topic": topic,
        "type": message_type
    })


func unadvertise(topic: String) -> bool:

    return send_json({
        "op": "unadvertise",
        "topic": topic
    })


func subscribe(
    topic: String,
    message_type: String,
    throttle_rate: int = 0
) -> bool:

    return send_json({
        "op": "subscribe",
        "topic": topic,
        "type": message_type,
        "throttle_rate": throttle_rate,
        "queue_length": 1
    })


func unsubscribe(topic: String) -> bool:

    return send_json({
        "op": "unsubscribe",
        "topic": topic
    })


func publish(
    topic: String,
    message: Dictionary
) -> bool:

    return send_json({
        "op": "publish",
        "topic": topic,
        "msg": message
    })


func _exit_tree() -> void:

    if is_connected_to_rosbridge():
        socket.close()
```

### 3.3. Client Responsibiltiies

The client provides the following functions:

| Function | Purpose |
| :--- | :--- |
| `connect_to_rosbridge()` | Establish the WebSocket connection |
| `is_connected_to_rosbridge()` | Check the connection state |
| `send_json()` | Send a JSON message |
| `advertise()` | Register a ROS 2 publisher |
| `unadvertise()` | Remove a registered publisher |
| `subscribe()` | Subscribe to a ROS 2 topic |
| `unsubscribe()` | Remove a subscription |
| `publish()` | Publish a ROS 2 message |
| `process_message()` | Process incoming messages |

The client also provides three signals:

| Signal | Purpose |
| :--- | :--- |
| `connected` | WebSocket connection established |
| `disconnected` | Previously established connection lost |
| `message_received` | ROS 2 topic message received |

This architecture allows other Godot nodes to use ROSBridge
without implementing their own WebSocket connections.

### 3.4. Test the Connection

Save the script and run the main scene using `F6`.

The Godot Output panel should display:

```text
[ROSBridge] Connecting to ws://127.0.0.1:9090
[ROSBridge] Connected successfully.
```

<p align="center">
    <img src="../images/08_godot_ros2/rosbridge_connection.png"
         alt="Godot successfully connected to ROSBridge"
         width="800">
</p>

<p align="center">
    <i>Successful WebSocket connection displayed in the Godot Output panel.</i>
</p>

The Ubuntu ROSBridge terminal should also report a new
client connection.

> [!NOTE]
> The WebSocket connection only verifies communication at the
> transport level.
>
> ROS 2 topic publication and subscription must be tested separately.

---

## 4. Implement Keyboard Control

The keyboard controller will publish velocity commands
to `/cmd_vel` through the ROSBridge client.

### 4.1. Add the Keyboard Controller Node

Add another `Node` as a child of `Main`.

Rename it:

```text
KeyboardController
```

Attach a new GDScript:

```text
res://scripts/interaction/keyboard_controller.gd
```

The scene tree should now resemble:

```text
Main (Node3D)
├── Ground
├── TestObject
├── Camera3D
├── DirectionalLight3D
├── ROSBridge
└── KeyboardController
```

### 4.2. Configure the Keyboard Controller

The following controls will be used:

| Key | Action |
| :---: | :--- |
| W | Move forward |
| S | Move backward |
| A | Rotate left |
| D | Rotate right |
| Space | Stop |
| No key pressed | Stop |

The controller uses physical key detection to simplify
the initial debugging process.

A more configurable Input Map can be introduced later
when adding gamepad or VR support.

### 4.3. Implement the Controller

Add the following code to `keyboard_controller.gd`:

```gdscript
extends Node

@export var linear_speed: float = 0.2
@export var angular_speed: float = 0.3
@export var publish_rate: float = 10.0
@export var debug_input: bool = true

@onready var rosbridge: ROSBridgeClient = $"../ROSBridge"

var publish_timer: float = 0.0
var publisher_ready: bool = false

const CMD_VEL_TOPIC: String = "/cmd_vel"
const CMD_VEL_TYPE: String = "geometry_msgs/msg/Twist"


func _ready() -> void:

    rosbridge.connected.connect(_on_rosbridge_connected)

    rosbridge.disconnected.connect(
        _on_rosbridge_disconnected
    )

    if rosbridge.is_connected_to_rosbridge():
        _on_rosbridge_connected()


func _on_rosbridge_connected() -> void:

    publisher_ready = rosbridge.advertise(
        CMD_VEL_TOPIC,
        CMD_VEL_TYPE
    )

    publish_timer = 0.0

    if publisher_ready:
        print("[Keyboard] Velocity publisher requested.")


func _on_rosbridge_disconnected() -> void:

    publisher_ready = false

    print("[Keyboard] Publisher disconnected.")


func _process(delta: float) -> void:

    if not rosbridge.is_connected_to_rosbridge():
        return

    if not publisher_ready:
        return

    publish_timer += delta

    var interval := 1.0 / maxf(publish_rate, 1.0)

    if publish_timer < interval:
        return

    publish_timer = 0.0

    var linear_x: float = 0.0
    var angular_z: float = 0.0

    # Ignore movement input when the Godot window
    # does not have keyboard focus.
    if get_window().has_focus():

        if Input.is_physical_key_pressed(KEY_W):
            linear_x += linear_speed

        if Input.is_physical_key_pressed(KEY_S):
            linear_x -= linear_speed

        if Input.is_physical_key_pressed(KEY_A):
            angular_z += angular_speed

        if Input.is_physical_key_pressed(KEY_D):
            angular_z -= angular_speed

        if Input.is_physical_key_pressed(KEY_SPACE):

            linear_x = 0.0
            angular_z = 0.0

    publish_velocity(linear_x, angular_z)


func publish_velocity(
    linear_x: float,
    angular_z: float
) -> void:

    var message := {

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

    var sent := rosbridge.publish(
        CMD_VEL_TOPIC,
        message
    )

    if debug_input and (
        linear_x != 0.0 or angular_z != 0.0
    ):

        print(
            "[Keyboard] linear.x = ", linear_x,
            " | angular.z = ", angular_z,
            " | sent = ", sent
        )


func _notification(what: int) -> void:

    if what == NOTIFICATION_APPLICATION_FOCUS_OUT:

        if is_instance_valid(rosbridge):

            if publisher_ready and \
                rosbridge.is_connected_to_rosbridge():

                publish_velocity(0.0, 0.0)


func _exit_tree() -> void:

    if is_instance_valid(rosbridge):

        if rosbridge.is_connected_to_rosbridge():

            publish_velocity(0.0, 0.0)

            rosbridge.unadvertise(CMD_VEL_TOPIC)
```

### 4.4. Controller Parameters

The following parameters can be modified directly from
the Godot Inspector:

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| `linear_speed` | `0.2` | Linear velocity in m/s |
| `angular_speed` | `0.3` | Angular velocity in rad/s |
| `publish_rate` | `10.0` | Command publication frequency in Hz |
| `debug_input` | `true` | Display active movement commands |

<p align="center">
    <img src="../images/08_godot_ros2/keyboard_inspector.png"
         alt="Keyboard controller parameters in the Godot Inspector"
         width="750">
</p>

<p align="center">
    <i>Keyboard controller configuration through exported GDScript properties.</i>
</p>

> [!IMPORTANT]
> These velocity values are initial simulation test values.
> Verify that they are within the command range supported by
> the active MicroDuck motor policy.

### 4.5. Understand the Published Messages

When pressing W, Godot sends a ROSBridge message similar to:

```json
{
    "op": "publish",
    "topic": "/cmd_vel",
    "msg": {
        "linear": {
            "x": 0.2,
            "y": 0.0,
            "z": 0.0
        },
        "angular": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0
        }
    }
}
```

When no movement key is pressed, the controller publishes
a zero-velocity command.

Messages are published continuously at the configured rate
rather than once per key press.

> [!WARNING]
> Stop other keyboard controllers, navigation nodes or manual
> velocity publishers before testing Godot control.
>
> Multiple publishers may send conflicting commands to `/cmd_vel`.

> [!CAUTION]
> Sending zero velocity when keys are released does not provide
> a guaranteed emergency stop.
>
> Unexpected application termination or network failure may prevent
> the final message from reaching ROS 2.
>
> A command timeout or watchdog must be implemented on the robot
> control side before physical robot deployment.

---

## 5. Verify Communication

Communication should be verified progressively to identify
whether potential problems originate in Godot, ROSBridge,
ROS 2 or the MicroDuck motor policy.

### 5.1. Verify Keyboard Input

Run the Godot project using `F5`.

Click inside the running Godot game window.

Press and hold W.

The Output panel should display messages similar to:

```text
[ROSBridge] Connected successfully.
[Keyboard] Velocity publisher requested.
[Keyboard] linear.x = 0.2 | angular.z = 0.0 | sent = true
[Keyboard] linear.x = 0.2 | angular.z = 0.0 | sent = true
```

Press A or D to verify angular velocity commands.

If no keyboard messages appear, verify that:

- The game window has keyboard focus.
- The `KeyboardController` node exists.
- The controller script is attached.
- ROSBridge is connected.
- The script contains no execution errors.

A successful `send_text()` operation means the message was
accepted for sending by the local WebSocket client.

It does not guarantee that ROS 2 received or executed it.

### 5.2. Verify ROS 2 Message Reception

Inside Ubuntu, execute:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```


```bash
pixi run ros2 topic echo /cmd_vel
```

Return to the Godot game window and hold W.

The Ubuntu terminal should display:

```yaml
linear:
  x: 0.2
  y: 0.0
  z: 0.0
angular:
  x: 0.0
  y: 0.0
  z: 0.0
```

Release W.

The linear velocity should return to zero:

```yaml
linear:
  x: 0.0
  y: 0.0
  z: 0.0
angular:
  x: 0.0
  y: 0.0
  z: 0.0
```

<p align="center">
    <img src="../images/08_godot_ros2/cmd_vel_verification.png"
         alt="Velocity commands published from Godot and received in ROS 2"
         width="850">
</p>

<p align="center">
    <i>Verification of velocity commands sent from Godot to ROS 2.</i>
</p>

### 5.3. Verify the Publication Frequency

Execute:

```bash
pixi run ros2 topic hz /cmd_vel
```

The publication frequency should be approximately:

```text
average rate: 10.0
```

Minor differences are expected because the controller
depends on Godot's frame processing.

### 5.4. Verify Publishers and Subscribers

Execute:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

Verify that:

- ROSBridge appears as a publisher.
- The MicroDuck control or policy node appears as a subscriber.
- The message type matches the expected interface.
- Publisher and subscriber QoS settings are compatible.

### 5.5. Verify Robot Movement

Keep the Godot game window and MuJoCo simulation open.

Use the following controls:

```text
W — Forward
S — Backward
A — Rotate left
D — Rotate right
Space — Stop
```

Observe the MicroDuck robot inside MuJoCo.

If the motor policy is active and compatible with the
published commands, the robot should respond accordingly.

<p align="center">
    <img src="../images/08_godot_ros2/microduck_keyboard_control.png"
         alt="MicroDuck being controlled from the Godot application"
         width="850">
</p>

<p align="center">
    <i>MicroDuck locomotion controlled through the Godot keyboard interface.</i>
</p>

> [!IMPORTANT]
> Successful message publication and successful robot movement
> are two different validation stages.
>
> Do not consider the complete integration verified until both
> have been tested.

### 5.6. Enable ROSBridge Debug Messages

Select the `ROSBridge` node inside Godot.

Enable the exported parameter:

```text
Debug Messages
```

Run the project again.

The Output panel will display the JSON messages exchanged
through ROSBridge.

Example:

```text
[ROSBridge] TX: {"op":"advertise", ...}
[ROSBridge] TX: {"op":"publish", ...}
[ROSBridge] RX: {"op":"publish", ...}
```

This is useful for detecting:

- Incorrect topic names.
- Incorrect message types.
- Invalid JSON structures.
- Failed topic advertisements.
- Unexpected ROSBridge status messages.

Disable detailed debugging after verifying communication
to avoid excessive console output.

---

## 6. Robot State Synchronization

In addition to sending commands, Godot must receive information
about the physical state of MicroDuck.

The initial implementation subscribes to `/joint_states`
and stores the received joint positions.

### 6.1. Add the Robot State Node

Add another `Node` as a child of `Main`.

Rename it:

```text
RobotState
```

Attach a new GDScript:

```text
res://scripts/robot/robot_state.gd
```

The complete scene tree should now resemble:

```text
Main (Node3D)
├── Ground
├── TestObject
├── Camera3D
├── DirectionalLight3D
├── ROSBridge
├── KeyboardController
└── RobotState
```

### 6.2. Implement the Joint State Subscriber

Add the following code to `robot_state.gd`:

```gdscript
class_name MicroDuckState
extends Node

signal joint_states_updated

@export var debug_joint_states: bool = true
@export var debug_interval: float = 1.0
@export var subscription_interval_ms: int = 50

@onready var rosbridge: ROSBridgeClient = $"../ROSBridge"

const JOINT_STATE_TOPIC: String = "/joint_states"
const JOINT_STATE_TYPE: String = "sensor_msgs/msg/JointState"

var joint_positions: Dictionary = {}
var joint_velocities: Dictionary = {}

var received_messages: int = 0
var last_debug_time: int = 0
var last_received_time: int = -1


func _ready() -> void:

    rosbridge.connected.connect(
        _on_rosbridge_connected
    )

    rosbridge.disconnected.connect(
        _on_rosbridge_disconnected
    )

    rosbridge.message_received.connect(
        _on_message_received
    )

    if rosbridge.is_connected_to_rosbridge():
        _on_rosbridge_connected()


func _on_rosbridge_connected() -> void:

    joint_positions.clear()
    joint_velocities.clear()

    last_received_time = -1

    var subscribed := rosbridge.subscribe(
        JOINT_STATE_TOPIC,
        JOINT_STATE_TYPE,
        subscription_interval_ms
    )

    if subscribed:
        print("[RobotState] Joint state subscription requested.")


func _on_rosbridge_disconnected() -> void:

    joint_positions.clear()
    joint_velocities.clear()

    last_received_time = -1

    print("[RobotState] Robot state is unavailable.")


func _on_message_received(
    topic: String,
    message: Dictionary
) -> void:

    if topic != JOINT_STATE_TOPIC:
        return

    var names: Array = message.get("name", [])
    var positions: Array = message.get("position", [])
    var velocities: Array = message.get("velocity", [])

    if names.is_empty():
        return

    joint_positions.clear()
    joint_velocities.clear()

    for i in range(names.size()):

        var joint_name := str(names[i])

        if i < positions.size():

            joint_positions[joint_name] = float(
                positions[i]
            )

        if i < velocities.size():

            joint_velocities[joint_name] = float(
                velocities[i]
            )

    received_messages += 1

    last_received_time = Time.get_ticks_msec()

    joint_states_updated.emit()

    print_debug_information()


func print_debug_information() -> void:

    if not debug_joint_states:
        return

    var now := Time.get_ticks_msec()

    if now - last_debug_time < debug_interval * 1000.0:
        return

    last_debug_time = now

    print("[RobotState] Messages received: ", received_messages)
    print("[RobotState] Joint positions: ", joint_positions)


func get_joint_position(
    joint_name: String,
    default_value: float = 0.0
) -> float:

    return float(
        joint_positions.get(joint_name, default_value)
    )


func get_joint_velocity(
    joint_name: String,
    default_value: float = 0.0
) -> float:

    return float(
        joint_velocities.get(joint_name, default_value)
    )


func has_joint(joint_name: String) -> bool:

    return joint_positions.has(joint_name)


func has_recent_state(max_age: float = 0.5) -> bool:

    if last_received_time < 0:
        return false

    var age := (
        Time.get_ticks_msec() - last_received_time
    ) / 1000.0

    return age <= max_age


func _exit_tree() -> void:

    if is_instance_valid(rosbridge):

        if rosbridge.is_connected_to_rosbridge():

            rosbridge.unsubscribe(JOINT_STATE_TOPIC)
```

### 6.3. Verify Joint State Reception

Run the Godot project.

The Output panel should display messages similar to:

```text
[ROSBridge] Connected successfully.
[Keyboard] Velocity publisher requested.
[RobotState] Joint state subscription requested.
[RobotState] Messages received: 20
[RobotState] Joint positions: {...}
```

The exact joint names and position values depend on
the installed MicroDuck robot model.

<p align="center">
    <img src="../images/08_godot_ros2/joint_states_received.png"
         alt="MicroDuck joint states received inside Godot"
         width="800">
</p>

<p align="center">
    <i>Live robot joint information received through ROSBridge.</i>
</p>

Compare the received values with the ROS 2 topic:

```bash
pixi run ros2 topic echo /joint_states
```

### 6.4. Access Individual Joint Positions

Robot joint positions are stored in a dictionary using
the joint names provided by ROS 2.

For example, another Godot script can access the robot state:

```gdscript
@onready var robot_state: MicroDuckState = $RobotState
```

Retrieve a joint position:

```gdscript
func _process(_delta: float) -> void:

    if not robot_state.has_recent_state():
        return

    var joint_name := "REPLACE_WITH_ACTUAL_JOINT_NAME"

    if robot_state.has_joint(joint_name):

        var position := robot_state.get_joint_position(
            joint_name
        )

        print(position)
```

Replace the example joint name with an actual joint
identifier received from `/joint_states`.

> [!IMPORTANT]
> Joint names must be used instead of assuming a fixed
> order in the received JointState arrays.

### 6.5. Prepare MicroDuck Visualization

The robot state subscriber provides the information
required for future MicroDuck visualization in Godot.

The intended synchronization architecture is:

```mermaid
flowchart TD

    A["<b>MicroDuck</b><br/>MuJoCo Simulation"]

    A -->|/joint_states| B["<b>ROS 2</b>"]

    B --> C["<b>ROSBridge</b>"]

    C --> D["<b>Godot ROSBridge Client</b>"]

    D --> E["<b>Robot State</b><br/>Joint Names · Positions"]

    E --> F["<b>Joint Mapping</b><br/>ROS Names to Godot Nodes"]

    F --> G["<b>MicroDuck 3D Model</b>"]

    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef state fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef visualization fill:#b45309,color:#ffffff,stroke:#fbbf24

    class A simulation
    class B,C,D communication
    class E,F state
    class G visualization
```

Robot model integration will require:

1. Importing the MicroDuck visual geometry.
2. Creating the articulated node hierarchy.
3. Mapping ROS joint names to Godot nodes.
4. Preserving the original joint transformations.
5. Converting between ROS and Godot coordinate conventions.
6. Applying the received joint positions.
7. Synchronizing the robot base pose.
8. Optionally interpolating received states for smooth visualization.

### 6.6. Robot Description

The following repositories provide useful resources
for developing the robot visualization:

- [MicroDuck Description](https://github.com/adityakamath/microduck_description)
- [MicroDuck RL](https://github.com/pollen-robotics/microduck_rl)

Godot supports 3D model formats such as GLTF and GLB.

Robot descriptions and individual mesh files may require
conversion before they can be imported into Godot.

A possible asset organization is:

```text
assets/
└── models/
    └── microduck/
        ├── body.glb
        ├── head.glb
        ├── left_leg.glb
        ├── right_leg.glb
        └── materials/
```

This is a proposed organization rather than the actual
structure of the upstream MicroDuck model.

> [!NOTE]
> Review the robot model licenses before converting or
> redistributing its geometry.

### 6.7. Coordinate Conventions

ROS and Godot commonly use different coordinate conventions.

| Axis | Standard ROS Body Frame | Godot Convention |
| :---: | :--- | :--- |
| X | Forward | Right |
| Y | Left | Up |
| Z | Up | Backward |

A possible vector conversion for these conventions is:

```gdscript
func ros_to_godot(vector: Vector3) -> Vector3:

    return Vector3(
        -vector.y,
        vector.z,
        -vector.x
    )
```

This example assumes a conventional ROS body frame and a
Godot model whose forward direction is negative Z.

The actual model orientation must be verified before
applying coordinate transformations.

Rotations must also be converted using the corresponding
basis or quaternion transformations.

Do not apply the position conversion directly to
Euler angles.

Joint positions must be interpreted according to their
joint axes, reference transforms and joint types.

### 6.8. Physical Simulation vs Visual Representation

The proposed MicroDuck-RL-HRI architecture separates robot
physics from interactive visualization.

| Component | Responsibility |
| :--- | :--- |
| MuJoCo | Physical dynamics and actuator simulation |
| MicroDuck motor policy | Joint-level motor control |
| ROS 2 | Robot state and command interfaces |
| ROSBridge | Communication between ROS 2 and Godot |
| Godot | Visualization and interaction logic |

Godot should not independently simulate the same robot
dynamics while also receiving the authoritative robot state
from MuJoCo.

For visualization, the imported MicroDuck model should
follow the physical state received from ROS 2.

Joint states alone do not provide the global position
and orientation of a floating-base robot.

An additional pose source, such as compatible odometry
or TF information, will be required to synchronize the
complete robot movement.

> [!IMPORTANT]
> Full articulated MicroDuck visualization and base pose
> synchronization remain under development.
>
> This tutorial establishes the communication and robot state
> infrastructure required for their implementation.

---

## 7. Troubleshooting

### 7.1. Godot Cannot Connect to ROSBridge

Verify that ROSBridge is running inside Ubuntu:

```bash
ss -ltn | grep 9090
```

From Windows PowerShell:

```powershell
Test-NetConnection -ComputerName 127.0.0.1 -Port 9090
```

Verify that the Godot endpoint is:

```text
ws://127.0.0.1:9090
```

If the TCP connection fails, return to:

[Step 06 — ROSBridge Installation](06_rosbridge.md)

### 7.2. Godot Connects but Cannot Publish Messages

Enable the `debug_messages` parameter on the
`ROSBridge` node.

Verify that the following message is sent when
the connection opens:

```json
{
    "op": "advertise",
    "topic": "/cmd_vel",
    "type": "geometry_msgs/msg/Twist"
}
```

Verify that the publication occurs after the WebSocket
connection has been established.

Inspect the ROSBridge terminal for errors.

### 7.3. Pressing W Does Not Produce Any Output

Verify that the running game window has keyboard focus.

The Godot editor and the embedded game window may
handle keyboard input differently.

Temporarily attach the following diagnostic script
to a test node:

```gdscript
extends Node


func _process(_delta: float) -> void:

    if Input.is_physical_key_pressed(KEY_W):
        print("W is pressed")
```

If no output appears, the problem originates in
Godot's input handling rather than ROSBridge.

Remove the diagnostic script after testing.

### 7.4. Godot Detects W but ROS 2 Does Not Receive Messages

Monitor the topic:

```bash
pixi run ros2 topic echo /cmd_vel
```

Enable ROSBridge debugging and verify that the
transmitted message contains:

```json
{
    "linear": {
        "x": 0.2,
        "y": 0.0,
        "z": 0.0
    },
    "angular": {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0
    }
}
```

Check:

- The result returned by `socket.send_text()`.
- The ROSBridge advertisement message.
- The exact ROS 2 topic name.
- The ROS 2 message type.
- ROSBridge server status messages.
- Compatible ROS domain and QoS configurations.

Verify that ROSBridge has created a publisher:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

> [!NOTE]
> Using `send_text()` is recommended when exchanging JSON
> messages with ROSBridge because it sends WebSocket text
> frames rather than binary frames.

### 7.5. ROS 2 Receives Velocity Commands but MicroDuck Does Not Move

Stop the Godot application and any other active controllers.

Test the robot directly from ROS 2:

```bash
pixi run ros2 topic pub -r 10 \
    /cmd_vel geometry_msgs/msg/Twist \
    "{linear: {x: 0.2, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

Stop the publisher using `Ctrl + C`.

Then publish a zero-velocity command:

```bash
pixi run ros2 topic pub -r 10 \
    /cmd_vel geometry_msgs/msg/Twist \
    "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

Stop the zero-velocity publisher after verifying that
the robot has stopped.

If MicroDuck does not respond to direct ROS 2 commands,
inspect the simulation and motor policy configuration.

Verify:

- The motor policy has loaded.
- `/cmd_vel` has an active subscriber.
- The robot is in a locomotion-compatible state.
- The commanded velocity is supported.
- The simulation is not paused.
- Another controller is not overriding the commands.

If direct ROS 2 commands work but Godot commands do not,
the problem is likely located in the communication path
between Godot and ROSBridge.

### 7.6. Godot Does Not Receive Joint States

Verify that MicroDuck publishes joint states:

```bash
pixi run ros2 topic echo /joint_states
```

Inspect the topic configuration:

```bash
pixi run ros2 topic info /joint_states --verbose
```

Check that the Godot subscription uses:

```json
{
    "op": "subscribe",
    "topic": "/joint_states",
    "type": "sensor_msgs/msg/JointState"
}
```

Enable ROSBridge debugging and inspect incoming messages.

If the publisher exists but messages are not received,
investigate QoS compatibility between the ROS 2 publisher
and the ROSBridge subscription.

### 7.7. Too Many Messages Appear in the Godot Console

Disable the following Inspector parameters:

```text
ROSBridge → Debug Messages
KeyboardController → Debug Input
RobotState → Debug Joint States
```

Alternatively, increase the joint state subscription interval:

```text
Subscription Interval Ms: 100
```

An interval of 100 milliseconds limits the requested
joint state message rate to approximately 10 Hz.

This may be sufficient for initial debugging but may
be too slow for smooth robot visualization.

### 7.8. Connection Is Lost During Simulation

The ROSBridge client attempts to reconnect automatically
after the configured reconnection interval.

After reconnection:

- The keyboard controller requests a new publisher.
- The robot state node requests a new subscription.

However, automatic reconnection does not guarantee that
the motor policy remains in a valid state.

Verify the robot state before resuming movement commands.

### 7.9. Troubleshooting Workflow

Use the following sequence to isolate communication problems:

```mermaid
flowchart TD

    A{"Does Godot connect?"}

    A -->|No| B["Check ROSBridge and WSL Networking"]

    A -->|Yes| C{"Does Godot detect keyboard input?"}

    C -->|No| D["Check Window Focus and Input"]

    C -->|Yes| E{"Are JSON messages sent?"}

    E -->|No| F["Check WebSocket Client"]

    E -->|Yes| G{"Does ROS 2 receive cmd_vel?"}

    G -->|No| H["Check Advertisement and ROSBridge"]

    G -->|Yes| I{"Does MicroDuck move?"}

    I -->|No| J["Check Motor Policy and Simulation"]

    I -->|Yes| K["Control Pipeline Verified"]

    classDef decision fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef diagnostic fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef complete fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A,C,E,G,I decision
    class B,D,F,H,J diagnostic
    class K complete
```

Always verify individual components before attempting
to debug the entire integration simultaneously.

---

## 8. Completion Checklist

### Communication

- [ ] MicroDuck runs inside MuJoCo.
- [ ] ROSBridge runs inside Ubuntu.
- [ ] ROSBridge is accessible from Windows.
- [ ] Godot establishes a WebSocket connection.
- [ ] ROSBridge JSON messages can be sent.
- [ ] Incoming messages can be processed.

### Robot Control

- [ ] Keyboard input is detected.
- [ ] `/cmd_vel` is advertised.
- [ ] Linear velocity commands are generated.
- [ ] Angular velocity commands are generated.
- [ ] ROS 2 receives the velocity commands.
- [ ] Velocity commands are published continuously.
- [ ] Zero velocity is published when no keys are pressed.
- [ ] MicroDuck responds to commands inside MuJoCo.

### Robot State

- [ ] Godot subscribes to `/joint_states`.
- [ ] Joint names are received.
- [ ] Joint positions are received.
- [ ] Joint velocities are received when available.
- [ ] Joint information can be accessed by name.
- [ ] Stale robot state information can be identified.

### Project Structure

- [ ] The ROSBridge client is implemented independently.
- [ ] The keyboard controller is implemented independently.
- [ ] The robot state subscriber is implemented independently.
- [ ] Communication scripts are stored under version control.
- [ ] Godot-generated files are excluded from Git.

### Validation Status

| Component | MicroDuck-HRI Validation Status |
| :--- | :--- |
| Godot installation | Tested |
| ROSBridge connection from Godot | Tested |
| Joint state reception from Godot | Tested |
| Modular ROSBridge client presented here | Pending validation |
| Automatic reconnection | Pending validation |
| Keyboard velocity publication | Requires further validation |
| Effective MicroDuck control from Godot | Requires further validation |
| Articulated robot visualization | Under development |
| Complete robot pose synchronization | Planned |
| Gamepad control | Planned |
| Virtual reality interaction | Planned |
| Social reinforcement learning | Step 09 |

---

### References

- [Godot Engine](https://godotengine.org/)
- [Godot WebSocketPeer Documentation](https://docs.godotengine.org/en/stable/classes/class_websocketpeer.html)
- [Godot WebSocket Tutorial](https://docs.godotengine.org/en/stable/tutorials/networking/websocket.html)
- [Godot Input Documentation](https://docs.godotengine.org/en/stable/classes/class_input.html)
- [ROSBridge Suite](https://github.com/RobotWebTools/rosbridge_suite)
- [ROSBridge Protocol Specification](https://github.com/RobotWebTools/rosbridge_suite/blob/ros2/ROSBRIDGE_PROTOCOL.md)
- [MicroDuck ROS 2 Integration](https://github.com/Arjunros/microduck_ros2)
- [MicroDuck Description](https://github.com/adityakamath/microduck_description)
- [MicroDuck RL](https://github.com/pollen-robotics/microduck_rl)
- [ROS 2 Jazzy Documentation](https://docs.ros.org/en/jazzy/)
- [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents)

### Next Step

The next tutorial introduces Godot RL Agents to prepare
the interactive environment for reinforcement learning.

The long-term objective is to combine the motor policies
trained using MJLab with high-level interaction policies
trained in Godot.

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← Godot Installation](07_godot_setup.md) | [Main README](../../README.md) | [Godot RL Agents →](09_godot_rl_agents.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
