
# Step 06 — ROSBridge Installation

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Installation](#2-installation)
- [3. Launch ROSBridge](#3-launch-rosbridge)
- [4. Verify the Connection](#4-verify-the-connection)
- [5. Test ROS 2 Communication](#5-test-ros-2-communication)
- [6. Troubleshooting](#6-troubleshooting)
- [7. Completion Checklist](#7-completion-checklist)

---

## 1. Overview

This tutorial configures ROSBridge to enable communication between the MicroDuck ROS 2 simulation running inside Ubuntu (WSL2) and external applications running natively on Windows.

ROSBridge provides a WebSocket interface that allows external applications to publish and subscribe to ROS 2 topics using JSON messages.

In MicroDuck-RL-HRI, this interface will be used to connect Godot with the MicroDuck simulation.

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

        A["<b>Godot Engine</b><br/>Interactive Environments"]
        B["<b>WebSocket Client</b><br/>JSON Messages"]

        A <--> B

    end

    subgraph WSL["Ubuntu WSL2"]

        C["<b>ROSBridge Server</b><br/>Port 9090"]
        D["<b>ROS 2</b><br/>Topics · Services"]
        E["<b>MicroDuck</b><br/>MuJoCo Simulation"]

        C <--> D
        D <--> E

    end

    B <-->|WebSocket| C

    classDef application fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A application
    class B,C,D communication
    class E simulation
```

The communication architecture will allow external applications to:

- Send velocity commands to MicroDuck.
- Receive robot joint states.
- Access available simulated sensors.
- Interact with ROS 2 services.
- Synchronize robot behavior with interactive environments.

> [!NOTE]
> This tutorial verifies ROSBridge connectivity independently of Godot.
> Godot integration will be covered in Steps 07 and 08.

---

## 2. Installation

Choose either the automated or manual installation method.

### 2.1. Automated Installation (Recommended)

Open Ubuntu and navigate to the MicroDuck-HRI repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```
Execute the installation script:

```bash
bash scripts/linux/install_rosbridge.sh
```

The script is available at:

[`scripts/linux/install_rosbridge.sh`](../../scripts/linux/install_rosbridge.sh)

The script performs the following operations:

1. Verifies that Pixi is available.
2. Locates the MicroDuck ROS 2 repository.
3. Verifies the ROS 2 environment.
4. Installs ROSBridge if necessary.
5. Checks the availability of `rosbridge_server` and `rosapi`.

If MicroDuck ROS 2 was installed in a different directory,
provide its path explicitly:

```bash
bash scripts/linux/install_rosbridge.sh \
    "$HOME/RL_HRI/microduck_ros2"
```

Expected output:

```text
[OK] Pixi is available.
[OK] MicroDuck ROS 2 repository found.
[OK] ROS 2 is available.
[OK] ROSBridge packages are available.

ROSBridge installation completed
```

<p align="center">
    <img src="../images/06_rosbridge/rosbridge_installation.png"
         alt="Successful ROSBridge installation"
         width="750">
</p>

<p align="center">
    <i>ROSBridge installation and package verification.</i>
</p>

If the installation completes successfully, continue to
[Section 3 — Launch ROSBridge](#3-launch-rosbridge).

### 2.2. Manual Installation (Alternative)

Navigate to the MicroDuck ROS 2 repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
Install ROSBridge using Pixi:

```bash
pixi add ros-jazzy-rosbridge-suite
```

Synchronize the project environment:

```bash
pixi install
```

The ROSBridge dependency will be added to the Pixi project
configuration and its dependency lock file.

> [!IMPORTANT]
> Do not use the following installation command for this
> Pixi-based workflow:
>
> `sudo apt install ros-jazzy-rosbridge-suite`
>
> This would target a separate system-wide ROS 2 installation
> rather than the MicroDuck Pixi environment.

### 2.3. Verify the Installation

List ROSBridge-related packages:

```bash
pixi run ros2 pkg list | grep -E "rosbridge|rosapi"
```

Expected packages include:

```text
rosapi
rosapi_msgs
rosbridge_library
rosbridge_msgs
rosbridge_server
rosbridge_suite
```

The exact package list may vary depending on the installed version.

Verify that the ROSBridge server executable is available:

```bash
pixi run ros2 pkg executables rosbridge_server
```

Inspect the available launch arguments:

```bash
pixi run ros2 launch rosbridge_server \
    rosbridge_websocket_launch.xml --show-args
```

---

## 3. Launch ROSBridge

### 3.1. Launch the MicroDuck Simulation

Open the first Ubuntu terminal:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```
Launch MicroDuck:

```bash
pixi run sim
```

Keep this terminal running.

### 3.2. Launch the ROSBridge Server

Open a second Ubuntu terminal:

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

The terminal should display a message similar to:

```text
[INFO] Rosbridge WebSocket server started on port 9090
```

<p align="center">
    <img src="../images/06_rosbridge/rosbridge_server.png"
         alt="ROSBridge WebSocket server running inside Ubuntu"
         width="750">
</p>

<p align="center">
    <i>ROSBridge WebSocket server listening on port 9090.</i>
</p>

The server should be accessible from the Windows host through:

```text
ws://127.0.0.1:9090
```

This assumes that Windows-to-WSL localhost forwarding is working.

### 3.3. Verify the Running Processes

Open a third Ubuntu terminal and execute:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```

```bash
pixi run ros2 node list
```

The output should include the ROSBridge and ROS API nodes,
alongside the active MicroDuck simulation nodes.

Check the listening port:

```bash
ss -ltn | grep 9090
```

Expected output includes a listening socket on port `9090`.

### 3.4. Running Terminal Configuration

During development, the following terminal organization
is recommended:

| Terminal | Operating System | Command |
| :---: | :--- | :--- |
| 1 | Ubuntu WSL2 | `pixi run sim` |
| 2 | Ubuntu WSL2 | `pixi run ros2 launch rosbridge_server rosbridge_websocket_launch.xml address:=127.0.0.1 port:=9090` |
| 3 | Ubuntu WSL2 | ROS 2 inspection commands |
| 4 | Windows PowerShell | WebSocket connectivity tests |

> [!WARNING]
> Keep both the MicroDuck simulation and ROSBridge server running
> while testing communication.
>
> ROSBridge provides access to ROS interfaces. Do not expose its
> port to untrusted networks without appropriate access controls.

---

## 4. Verify the Connection

### 4.1. Verify Connectivity from Ubuntu

Check whether ROSBridge is listening:

```bash
ss -ltnp | grep 9090
```

Alternatively, perform a basic TCP connection test:

```bash
timeout 3 bash -c \
    'true > /dev/tcp/127.0.0.1/9090'
```

Check the exit status:

```bash
echo $?
```

An exit status of `0` indicates that the TCP connection succeeded.

> [!NOTE]
> A successful TCP connection does not verify the WebSocket
> protocol or ROS 2 message communication.

### 4.2. Verify Connectivity from Windows

Open Windows PowerShell.

Execute:

```powershell
Test-NetConnection -ComputerName 127.0.0.1 -Port 9090
```

Expected output:

```text
ComputerName     : 127.0.0.1
RemotePort       : 9090
TcpTestSucceeded : True
```

<p align="center">
    <img src="../images/06_rosbridge/windows_connection.png"
         alt="Successful TCP connection from Windows to ROSBridge"
         width="700">
</p>

<p align="center">
    <i>Windows-to-WSL connectivity verification.</i>
</p>

### 4.3. Automated WebSocket Verification

MicroDuck-RL-HRI provides a Windows connectivity verification script:

[`scripts/windows/check_rosbridge.ps1`](../../scripts/windows/check_rosbridge.ps1)

Open PowerShell in your Windows-accessible copy of the
MicroDuck-RL-HRI repository.

Execute:

```powershell
.\scripts\windows\check_rosbridge.ps1
```

If PowerShell blocks the execution of the script, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\windows\check_rosbridge.ps1
```

This execution policy applies to the new PowerShell process.

The script verifies:

- WSL availability.
- TCP connectivity.
- WebSocket handshake.
- ROSBridge endpoint availability.

Expected output:

```text
[OK] WSL is installed.
[OK] TCP port 9090 is reachable.
[OK] WebSocket connection established.

ROSBridge WebSocket connectivity verified.
```

<p align="center">
    <img src="../images/06_rosbridge/websocket_verification.png"
         alt="Successful ROSBridge WebSocket handshake"
         width="750">
</p>

<p align="center">
    <i>Successful WebSocket connection from the Windows host.</i>
</p>

To test a different endpoint:

```powershell
.\scripts\windows\check_rosbridge.ps1 `
    -ServerAddress "127.0.0.1" `
    -Port 9090
```

> [!IMPORTANT]
> Execute this script using Windows PowerShell, not Ubuntu.
>
> Testing from Windows verifies connectivity from the same
> operating system where Godot will run.

---

## 5. Test ROS 2 Communication

The previous tests verify that ROSBridge is reachable.

The following tests verify that JSON messages can be exchanged with ROS 2 through the WebSocket connection.

### 5.1. Install a Temporary WebSocket Client

For this test, use Python on the Windows host.

Verify Python availability in PowerShell:

```powershell
py --version
```

If Python is not installed, download it from:

[Python Downloads](https://www.python.org/downloads/)

Create an independent test environment:

```powershell
py -m venv .rosbridge-test
```

Install the WebSocket client:

```powershell
.\.rosbridge-test\Scripts\python.exe -m pip install websocket-client
```

> [!NOTE]
> This environment is only used to verify ROSBridge.
> It is independent of the MicroDuck RL and Pixi environments.

### 5.2. Subscribe to Robot Joint States

Create a temporary file named:

```text
test_rosbridge.py
```

Add the following code:

```python
import json
import websocket

URL = "ws://127.0.0.1:9090"

ws = websocket.create_connection(URL, timeout=10)

try:
    print("[OK] Connected to ROSBridge.")

    subscription = {
        "op": "subscribe",
        "id": "joint_state_test",
        "topic": "/joint_states",
        "type": "sensor_msgs/msg/JointState",
        "throttle_rate": 500
    }

    ws.send(json.dumps(subscription))

    print("[INFO] Waiting for joint states...")

    received = 0

    while received < 5:

        response = json.loads(ws.recv())

        if response.get("op") != "publish":
            continue

        if response.get("topic") != "/joint_states":
            continue

        message = response["msg"]

        print("\nJoint names:")
        print(message.get("name", []))

        print("\nJoint positions:")
        print(message.get("position", []))

        received += 1

    print("\n[OK] Joint states received successfully.")

finally:

    if ws.connected:

        ws.send(json.dumps({
            "op": "unsubscribe",
            "id": "joint_state_test",
            "topic": "/joint_states"
        }))

        ws.close()

    print("[INFO] Connection closed.")
```

Execute it from PowerShell:

```powershell
.\.rosbridge-test\Scripts\python.exe test_rosbridge.py
```

Expected output:

```text
[OK] Connected to ROSBridge.
[INFO] Waiting for joint states...

Joint names:
[...]

Joint positions:
[...]

[OK] Joint states received successfully.
[INFO] Connection closed.
```

<p align="center">
    <img src="../images/06_rosbridge/joint_states_test.png"
         alt="MicroDuck joint states received through ROSBridge"
         width="750">
</p>

<p align="center">
    <i>Robot joint states received by a Windows WebSocket client.</i>
</p>

This test verifies the following communication direction:

```text
MicroDuck → ROS 2 → ROSBridge → Windows Client
```

### 5.3. Publish Velocity Commands

First, verify the command topic inside Ubuntu:

```bash
pixi run ros2 topic type /cmd_vel
```

The following example assumes that the message type is:

```text
geometry_msgs/msg/Twist
```

Stop any active keyboard controller before continuing.

Create a second temporary Python file on Windows:

```text
test_cmd_vel.py
```

Add the following code:

```python
import json
import time
import websocket

URL = "ws://127.0.0.1:9090"
TOPIC = "/cmd_vel"

ws = websocket.create_connection(URL, timeout=10)


def publish_velocity(linear_x=0.0, angular_z=0.0):

    message = {
        "op": "publish",
        "topic": TOPIC,
        "msg": {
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
    }

    ws.send(json.dumps(message))


try:

    print("[OK] Connected to ROSBridge.")

    advertise = {
        "op": "advertise",
        "topic": TOPIC,
        "type": "geometry_msgs/msg/Twist"
    }

    ws.send(json.dumps(advertise))

    time.sleep(1.0)

    print("[INFO] Publishing forward velocity commands.")

    for _ in range(30):

        publish_velocity(linear_x=0.2)

        time.sleep(0.1)

finally:

    if ws.connected:

        print("[INFO] Stopping MicroDuck.")

        for _ in range(10):

            publish_velocity()

            time.sleep(0.1)

        ws.send(json.dumps({
            "op": "unadvertise",
            "topic": TOPIC
        }))

        ws.close()

    print("[INFO] Connection closed.")
```

Before executing the script, open another Ubuntu terminal and
monitor the velocity commands:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI/external/microduck_ros2
```

```bash
pixi run ros2 topic echo /cmd_vel
```

Now execute the Windows Python script:

```powershell
.\.rosbridge-test\Scripts\python.exe test_cmd_vel.py
```

The ROS 2 terminal should receive messages similar to:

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

MicroDuck should move forward if its locomotion policy is active
and correctly subscribed to the command topic.

After approximately three seconds, the script sends repeated
zero-velocity commands before closing the connection.

> [!IMPORTANT]
> Execute this test exclusively in simulation.
>
> The example assumes that `/cmd_vel` uses
> `geometry_msgs/msg/Twist`. If the installed integration uses
> a different message type, adapt the example accordingly.

This test verifies the following communication direction:

```text
Windows Client → ROSBridge → ROS 2 → MicroDuck
```

### 5.4. Communication Verification

| Test | Communication Direction | Expected Result |
| :--- | :--- | :--- |
| TCP connection | Windows → WSL2 | Connection successful |
| WebSocket handshake | Windows ↔ ROSBridge | Connection established |
| Joint states | ROS 2 → Windows | Joint information received |
| Velocity publication | Windows → ROS 2 | `/cmd_vel` messages received |
| Robot movement | Windows → MicroDuck | Robot responds to commands |

> [!NOTE]
> Receiving velocity messages does not necessarily mean that
> the robot has executed them successfully.
>
> Robot movement must be verified separately in MuJoCo.

### 5.5. Verify All Linux Dependencies

Return to the MicroDuck-RL-HRI repository:

```bash
cd ~/RL_HRI/MicroDuck-RL-HRI
```
Execute:

```bash
bash scripts/linux/check_dependencies.sh
```

At this stage, the checks associated with MicroDuck RL,
ROS 2 and ROSBridge should pass if all corresponding
components are installed and functional.

---

## 6. Troubleshooting

### 6.1. ROSBridge Package Not Found

Possible error:

```text
Package 'rosbridge_server' not found
```

Verify that you are inside the correct repository:

```bash
pwd
```

Inspect the available packages:

```bash
pixi run ros2 pkg list | grep rosbridge
```

Install ROSBridge if necessary:

```bash
pixi add ros-jazzy-rosbridge-suite
```

If Pixi cannot resolve the package, inspect the project's
configured RoboStack channels:

```bash
cat pixi.toml
```

Verify package availability:

```bash
pixi search -c robostack-jazzy ros-jazzy-rosbridge-suite
```

Do not mix packages from unrelated ROS distributions.

### 6.2. Port 9090 Is Already in Use

Check the listening processes:

```bash
ss -ltnp | grep 9090
```

A ROSBridge server may already be running.

Stop the existing server using `Ctrl + C` in its terminal,
or select an alternative port:

```bash
pixi run ros2 launch rosbridge_server \
    rosbridge_websocket_launch.xml \
    address:=127.0.0.1 \
    port:=9091
```

Update the corresponding WebSocket endpoint:

```text
ws://127.0.0.1:9091
```

### 6.3. Windows Cannot Connect to ROSBridge

Verify that ROSBridge is running inside Ubuntu:

```bash
ss -ltn | grep 9090
```

From PowerShell:

```powershell
Test-NetConnection -ComputerName 127.0.0.1 -Port 9090
```

If the TCP connection fails:

1. Verify that ROSBridge is still running.
2. Verify the server address and port.
3. Check WSL localhost forwarding.
4. Check Windows networking and firewall configuration.
5. Verify that no other application is using the same port.

If necessary, stop active experiments and restart WSL:

```powershell
wsl --shutdown
```

Reopen Ubuntu and launch the simulation and ROSBridge again.

If localhost forwarding remains unavailable, consult the
official WSL networking documentation before changing the
server binding or firewall configuration.

### 6.4. WebSocket Handshake Fails

Possible error:

```text
opening handshake failed

EOFError: stream ends after 0 bytes,
before end of line
```

This can occur when a TCP connection closes without completing
a WebSocket handshake.

Verify that the client uses:

```text
ws://127.0.0.1:9090
```

Do not use:

```text
http://127.0.0.1:9090
```

as a WebSocket client endpoint.

Run the Windows verification script:

```powershell
.\scripts\windows\check_rosbridge.ps1
```

> [!NOTE]
> Basic TCP connectivity tests may themselves generate handshake
> warnings because they do not complete the WebSocket handshake.
>
> An isolated warning does not necessarily indicate that ROSBridge
> is malfunctioning.

### 6.5. WebSocket Connects but No Joint States Are Received

Verify that the simulation is running.

Check the topic inside Ubuntu:

```bash
pixi run ros2 topic list
```

```bash
pixi run ros2 topic info /joint_states --verbose
```

```bash
pixi run ros2 topic echo /joint_states
```

Check that:

- The simulation publishes joint states.
- The topic name is correct.
- The message type matches the subscription.
- ROSBridge and the simulation use compatible ROS domain settings.
- The subscription QoS is compatible with the publisher.

### 6.6. Velocity Commands Are Received but MicroDuck Does Not Move

Inspect the command topic:

```bash
pixi run ros2 topic info /cmd_vel --verbose
```

Verify incoming commands:

```bash
pixi run ros2 topic echo /cmd_vel
```

Check that:

- The command topic has an active subscriber.
- The motor policy has loaded correctly.
- The message type matches the expected type.
- Velocity values are within the supported command range.
- Commands are published at an appropriate frequency.
- No other controller is overriding the commands.

Test movement directly from ROS 2 using the commands
provided in Step 05.

If direct ROS 2 commands work but WebSocket commands do not,
inspect the ROSBridge JSON messages.

If neither method works, investigate the MicroDuck policy
and simulation configuration before modifying ROSBridge.

---

## 7. Completion Checklist

### Installation

- [ ] ROSBridge is installed in the MicroDuck Pixi environment.
- [ ] `rosbridge_server` is available.
- [ ] `rosapi` is available.
- [ ] ROSBridge launches successfully.
- [ ] Port `9090` is listening.

### Connectivity

- [ ] ROSBridge is accessible from Ubuntu.
- [ ] ROSBridge is accessible from Windows.
- [ ] The TCP connection test succeeds.
- [ ] The WebSocket handshake succeeds.
- [ ] The Windows verification script executes successfully.

### ROS 2 Communication

- [ ] Joint states can be received through ROSBridge.
- [ ] Velocity commands can be published through ROSBridge.
- [ ] Velocity commands are visible in ROS 2.
- [ ] MicroDuck responds to compatible velocity commands in simulation.

### References

- [ROSBridge Suite](https://github.com/RobotWebTools/rosbridge_suite)
- [ROSBridge Protocol Specification](https://github.com/RobotWebTools/rosbridge_suite/blob/ros2/ROSBRIDGE_PROTOCOL.md)
- [ROSBridge Server](https://index.ros.org/p/rosbridge_server/)
- [MicroDuck ROS 2 Integration](https://github.com/Arjunros/microduck_ros2)
- [Pixi Documentation](https://pixi.sh/latest/)
- [RoboStack](https://robostack.github.io/)
- [WSL Networking](https://learn.microsoft.com/windows/wsl/networking)
- [Python WebSocket Client](https://github.com/websocket-client/websocket-client)

### Next Step

After verifying ROSBridge connectivity, the next step is to
install Godot on the Windows host.

Godot will subsequently use a WebSocket client to exchange
messages with the MicroDuck ROS 2 simulation.

The integration of these components will be covered in:

- [Step 07 — Godot Installation](07_godot_setup.md)
- [Step 08 — Godot and ROS 2 Communication](08_godot_ros2_bridge.md)

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← MicroDuck ROS 2 Integration](05_ros2_setup.md) | [Main README](../../README.md) | [Godot Installation →](07_godot_setup.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
