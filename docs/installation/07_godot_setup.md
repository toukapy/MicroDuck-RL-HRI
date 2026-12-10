
# Step 07 — Godot Installation

[← Back to the main README](../../README.md)

## Table of Contents

- [1. Overview](#1-overview)
- [2. Install Godot](#2-install-godot)
- [3. Create the MicroDuck-RL-HRI Project](#3-create-the-microduck-rl-hri-project)
- [4. Project Structure](#4-project-structure)
- [5. Create a Test Scene](#5-create-a-test-scene)
- [6. Troubleshooting](#6-troubleshooting)
- [7. Completion Checklist](#7-completion-checklist)

---

## 1. Overview

This tutorial explains how to install and configure Godot Engine on Windows as part of the MicroDuck-RL-HRI framework.

Godot will provide the infrastructure for developing interactive
environments and Human-Robot Interaction applications, including:

- Interactive 3D environments.
- Human-robot collaborative games.
- Robot visualization.
- Keyboard and gamepad control.
- Virtual reality environments.
- High-level reinforcement learning.
- Social behavior simulation.

The initial objective is to prepare a functional Godot project
that will subsequently communicate with MicroDuck through ROSBridge.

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

        A["<b>Godot Engine</b><br/>Interactive 3D Environments"]

        B["<b>User Interaction</b><br/>Keyboard · Gamepad · VR"]

        C["<b>Godot RL Agents</b><br/>Future Social Learning"]

        B --> A
        C <--> A

    end

    subgraph WSL["Ubuntu WSL2"]

        D["<b>ROSBridge</b><br/>WebSocket Server"]

        E["<b>ROS 2</b><br/>Communication Layer"]

        F["<b>MicroDuck</b><br/>MuJoCo Simulation"]

        D <--> E
        E <--> F

    end

    A <-->|WebSocket| D

    classDef application fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef interaction fill:#6b21a8,color:#ffffff,stroke:#c084fc
    classDef communication fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef simulation fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A application
    class B,C interaction
    class D,E communication
    class F simulation
```

> [!NOTE]
> This diagram represents the intended MicroDuck-RL-HRI architecture.
>
> ROS 2 communication, robot visualization, virtual reality and
> reinforcement learning will be addressed in subsequent development
> stages.

> [!IMPORTANT]
> Godot runs natively on Windows, while MicroDuck, MuJoCo,
> ROS 2 and ROSBridge run inside Ubuntu (WSL2).

---

## 2. Install Godot

All instructions in this section must be performed on the Windows host, not inside Ubuntu.

### 2.1. Download Godot

Visit the official Godot download page:

[Download Godot Engine for Windows](https://godotengine.org/download/windows/)

Download a stable Godot 4 release using the Standard edition
for Windows x86-64.

Godot provides two main editions:

| Edition | Description |
| :--- | :--- |
| Standard | Supports GDScript and the standard Godot development workflow |
| .NET | Includes additional C# support and requires the .NET SDK |

For MicroDuck-HRI, select the Standard edition.

<p align="center">
    <img src="../images/07_godot/godot_download.png"
         alt="Godot Engine Windows download page"
         width="750">
</p>

<p align="center">
    <i>Official Godot Engine download page for Windows.</i>
</p>

> [!IMPORTANT]
> Use Godot 4 rather than Godot 3.
>
> The communication scripts and future Godot RL Agents integration
> will use Godot 4 APIs.
>
> Record the exact installed version and verify compatibility with
> the Godot RL Agents release selected in Step 09.

### 2.2. Extract Godot

Extract the downloaded ZIP file into a permanent directory.

For example:

```text
C:\Users\<username>\Applications\Godot\
```

The extracted directory should contain executable files similar to:

```text
Godot_v4.x-stable_win64.exe
Godot_v4.x-stable_win64_console.exe
```

The exact filenames depend on the downloaded release.

Godot is a standalone application and does not require
a conventional installation wizard.

### 2.3. Launch Godot

Double-click the main Godot executable.

The Godot Project Manager should appear.

<p align="center">
    <img src="../images/07_godot/project_manager.png"
         alt="Godot Project Manager"
         width="750">
</p>

<p align="center">
    <i>Godot Project Manager after launching the engine.</i>
</p>

Optionally, create a Windows desktop shortcut for the executable.

### 2.4. Verify the Installed Version

The Godot version is displayed in the Project Manager and
the editor.

It can also be checked from PowerShell by navigating to the
directory containing the executable:

```powershell
.\Godot_v4.x-stable_win64_console.exe --version
```

Replace the example executable name with the actual filename.

Expected output:

```text
4.x.stable.official...
```

Record the installed version for future reproducibility.

---

## 3. Create the MicroDuck-RL-HRI Project

### 3.1. Prepare the Windows Workspace

The Godot project should preferably be stored inside the
native Windows filesystem.

For example:

```text
C:\Users\<username>\Documents\RL_HRI\MicroDuck-RL-HRI\
```

Meanwhile, the Linux simulation repositories should remain
inside the WSL2 filesystem:

```text
~/RL_HRI/MicroDuck-RL-HRI/
```

If MicroDuck-RL-HRI has already been cloned inside Ubuntu,
a separate Windows checkout can be created for Godot development.

From Windows PowerShell, assuming Git for Windows is installed:

```powershell
New-Item -ItemType Directory -Force `
    "$HOME\Documents\RL_HRI"

Set-Location "$HOME\Documents\RL_HRI"
```

Clone the MicroDuck-RL-HRI repository using its actual GitHub URL:

```powershell
git clone "REPLACE_WITH_REPOSITORY_URL" MicroDuck-RL-HRI
```

If the repository already exists on Windows, reuse the existing
checkout instead of cloning it again.

Enter the repository:

```powershell
cd MicroDuck-RL-HRI
```

Create the Godot directory:

```powershell
New-Item -ItemType Directory -Force godot
```

> [!NOTE]
> The Windows and Ubuntu checkouts are separate local copies
> of the same Git repository.
>
> Synchronize source code changes using Git.
> Runtime communication between the two environments will
> take place through ROSBridge.

### 3.2. Create a New Project

If a `project.godot` file already exists in the repository,
import that project using the Godot Project Manager instead
of creating a new one.

Otherwise, open the Godot Project Manager and select:

```text
Create
```

Configure the project as follows:

| Setting | Value |
| :--- | :--- |
| Project Name | MicroDuck-RL-HRI |
| Project Path | `MicroDuck-RL-HRI/godot/MicroDuck_RL_HRI/` |
| Renderer | Compatibility |
| Version Control Metadata | None |

Select the full Windows path corresponding to the project directory.

Version control metadata is set to None because MicroDuck-RL-HRI
is already managed by Git at the repository root.

<p align="center">
    <img src="../images/07_godot/create_project.png"
         alt="MicroDuck-RL-HRI Godot project configuration"
         width="750">
</p>

<p align="center">
    <i>Configuration of the MicroDuck-RL-HRI Godot project.</i>
</p>

Select **Create & Edit** to open the Godot editor.

### 3.3. Select the Rendering Backend

Godot provides three main rendering methods:

| Renderer | Intended Use |
| :--- | :--- |
| Forward+ | Advanced 3D graphics and modern desktop GPUs |
| Mobile | Optimized rendering for less demanding 3D applications |
| Compatibility | Basic 2D and 3D environments with broader hardware support |

For the initial MicroDuck-RL-HRI development, Compatibility
is recommended to reduce unnecessary graphical complexity
and improve hardware compatibility.

Forward+ or Mobile may be considered later, depending on
the requirements of future virtual reality applications.

> [!NOTE]
> The renderer can be changed later.
>
> The Compatibility renderer is an initial development choice,
> not a final decision for the virtual reality infrastructure.

---

## 4. Project Structure

Organizing the Godot project from the beginning will make
future ROS 2 and reinforcement learning integration easier.

### 4.1. Create Project Directories

Inside the Godot project, create the following directories
using the FileSystem panel or Windows File Explorer:

```text
MicroDuck_RL_HRI/
├── assets/
│   ├── models/
│   ├── textures/
│   ├── materials/
│   └── audio/
├── scenes/
│   ├── environments/
│   ├── robots/
│   └── ui/
├── scripts/
│   ├── communication/
│   ├── robot/
│   └── interaction/
├── addons/
├── project.godot
└── icon.svg
```

Alternatively, execute the following commands from PowerShell
inside the Godot project directory:

```powershell
$folders = @(
    "assets/models",
    "assets/textures",
    "assets/materials",
    "assets/audio",
    "scenes/environments",
    "scenes/robots",
    "scenes/ui",
    "scripts/communication",
    "scripts/robot",
    "scripts/interaction",
    "addons"
)

foreach ($folder in $folders) {
    New-Item -ItemType Directory -Force -Path $folder
}
```

### 4.2. Directory Responsibilities

| Directory | Purpose |
| :--- | :--- |
| `assets/models/` | MicroDuck and environmental 3D models |
| `assets/textures/` | Robot and environment textures |
| `assets/materials/` | Godot material resources |
| `assets/audio/` | Speech, sounds and interaction feedback |
| `scenes/environments/` | Interactive environments and games |
| `scenes/robots/` | Robot visualization scenes |
| `scenes/ui/` | User interfaces |
| `scripts/communication/` | ROSBridge and WebSocket communication |
| `scripts/robot/` | Robot state and visualization management |
| `scripts/interaction/` | Human-robot interaction logic |
| `addons/` | Godot plugins and future RL integration |

The complete repository will progressively follow this structure:

```text
MicroDuck-RL-HRI/
├── docs/
├── scripts/
│   ├── linux/
│   └── windows/
├── external/
├── godot/
│   └── MicroDuck_RL_HRI/
│       ├── assets/
│       ├── scenes/
│       ├── scripts/
│       ├── addons/
│       └── project.godot
├── reinforcement_learning/
└── README.md
```

### 4.3. Godot Resource Paths

Godot references files inside the project using the `res://`
prefix.

Examples:

```text
res://scenes/main.tscn
res://assets/models/
res://scripts/communication/
```

This allows the same project to be opened on different
computers without modifying absolute file paths.

> [!IMPORTANT]
> Use relative Godot resource paths rather than absolute
> Windows paths inside scenes and GDScript files.

### 4.4. Configure Git

Godot automatically generates a `.godot/` directory containing
imported assets, editor metadata and local cache files.

This directory should not be committed to Git.

Add the following entries to the main MicroDuck-RL-HRI `.gitignore`
file:

```gitignore
# Godot generated files
.godot/
*.translation

# Local Python environments
.venv/
.rosbridge-test/
__pycache__/
*.pyc

# Exported builds
builds/
exports/
```

Godot source files should remain under version control.

| File Type | Commit to Git |
| :--- | :---: |
| `project.godot` | Yes |
| `.gd` | Yes |
| `.gd.uid` | Yes |
| `.tscn` | Yes |
| `.tres` | Yes |
| Source assets | Yes, subject to licensing |
| Asset `.import` settings | Yes |
| `.godot/` | No |
| Generated application builds | No |

Git does not track empty directories. If an empty directory
must be preserved, add a `.gitkeep` file.

---

## 5. Create a Test Scene

Before integrating MicroDuck or connecting Godot to ROS 2,
create a simple 3D scene to verify that the engine is
working correctly.

### 5.1. Create the Main Scene

Inside the Godot editor:

1. Select **3D Scene**.
2. Rename the root node to `Main`.
3. Save the scene as:

```text
res://scenes/main.tscn
```

The root node should be of type `Node3D`.

### 5.2. Add a Ground Plane

Select the `Main` node and add a `MeshInstance3D` child node.

Rename it:

```text
Ground
```

In the Inspector, locate the Mesh property and select:

```text
New PlaneMesh
```

Configure the plane size:

| Property | Value |
| :--- | :--- |
| Size X | 10 |
| Size Y | 10 |
| Position X | 0 |
| Position Y | 0 |
| Position Z | 0 |

This plane will represent the floor of the initial
interactive environment.

### 5.3. Add a Test Object

Add another `MeshInstance3D` node as a child of `Main`.

Rename it:

```text
TestObject
```

Set its Mesh property to:

```text
New BoxMesh
```

Configure its position:

| Property | Value |
| :--- | :--- |
| Position X | 0 |
| Position Y | 0.5 |
| Position Z | 0 |

The cube should appear above the ground plane.

This object will be used to verify rendering before
importing the actual MicroDuck model.

> [!NOTE]
> The ground and cube are visual meshes only.
> Physical collision objects are not required for this test.

### 5.4. Add a Camera

Add a `Camera3D` node as a child of `Main`.

Configure its Transform properties:

| Property | Value |
| :--- | :--- |
| Position X | 4 |
| Position Y | 3 |
| Position Z | 6 |
| Rotation X | -20° |
| Rotation Y | 34° |
| Rotation Z | 0° |

Enable the camera's Current property.

The camera should provide a view of the ground plane
and the test object.

### 5.5. Add Lighting

Add a `DirectionalLight3D` node as a child of `Main`.

Configure its rotation:

| Property | Value |
| :--- | :--- |
| Rotation X | -45° |
| Rotation Y | -30° |
| Rotation Z | 0° |

Enable shadows if desired.

The scene tree should now resemble:

```text
Main (Node3D)
├── Ground (MeshInstance3D)
├── TestObject (MeshInstance3D)
├── Camera3D
└── DirectionalLight3D
```

<p align="center">
    <img src="../images/07_godot/main_scene.png"
         alt="Godot initial 3D scene and scene tree"
         width="850">
</p>

<p align="center">
    <i>Initial MicroDuck-HRI test environment inside the Godot editor.</i>
</p>

### 5.6. Test GDScript Execution

Select the `Main` node and attach a new GDScript.

Save the script as:

```text
res://scripts/main.gd
```

Replace its contents with:

```gdscript
extends Node3D


func _ready() -> void:
    print("====================================")
    print("MicroDuck-HRI")
    print("Godot environment initialized.")
    print("Godot version: ", Engine.get_version_info()["string"])
    print("====================================")


func _process(delta: float) -> void:
    $TestObject.rotate_y(delta)
```

The script performs two simple operations:

- Displays an initialization message.
- Rotates the test object continuously.

This verifies that Godot can execute GDScript and update
the scene during runtime.

### 5.7. Run the Project

Save all changes.

Press:

```text
F6
```

To run the current scene.

Alternatively, press:

```text
F5
```

To run the complete project.

If Godot requests a main scene, select the current scene.

A window containing the ground plane and a rotating cube
should appear.

<p align="center">
    <img src="../images/07_godot/running_scene.png"
         alt="Running MicroDuck-HRI Godot test environment"
         width="800">
</p>

<p align="center">
    <i>Successful execution of the initial Godot 3D environment.</i>
</p>

The Output panel should display:

```text
====================================
MicroDuck-RL-HRI
Godot environment initialized.
Godot version: 4.x.stable...
====================================
```

Press `F8` to stop the running project.

### 5.8. Prepare the Communication Environment

Godot 4 provides a built-in `WebSocketPeer` class.

Therefore, no external ROSBridge plugin is required for
the initial communication implementation.

The following script will be developed in Step 08:

```text
res://scripts/communication/rosbridge_client.gd
```

The intended ROSBridge endpoint is:

```text
ws://127.0.0.1:9090
```

Before continuing to Step 08, verify that ROSBridge is
accessible from Windows using the script introduced
in Step 06:

```powershell
.\scripts\windows\check_rosbridge.ps1
```

Execute this command from the main MicroDuck-RL-HRI repository
root while ROSBridge is running inside Ubuntu.

> [!NOTE]
> The Godot test scene does not require ROSBridge to be running.
>
> ROSBridge connectivity is only required when testing
> communication with ROS 2.

### 5.9. Verify the Final Project Structure

At the end of this tutorial, the Godot project should contain
at least the following files:

```text
MicroDuck_RL_HRI/
├── assets/
├── scenes/
│   ├── environments/
│   ├── robots/
│   ├── ui/
│   └── main.tscn
├── scripts/
│   ├── communication/
│   ├── robot/
│   ├── interaction/
│   ├── main.gd
│   └── main.gd.uid
├── addons/
├── project.godot
└── icon.svg
```

The `.gd.uid` file is generated automatically by Godot
versions that support script resource UIDs.

---

## 6. Troubleshooting

### 6.1. Godot Does Not Start

Verify that:

- The downloaded executable matches the Windows architecture.
- The ZIP archive has been completely extracted.
- Windows graphics drivers are installed.
- The executable is the Standard Godot edition.

Try downloading the engine again from the official website
if the archive appears to be incomplete or damaged.

### 6.2. Vulkan or Rendering Errors

Possible errors include:

```text
Unable to initialize Vulkan
```

Or:

```text
Your video card driver does not support the required features
```

Use the Compatibility renderer.

Godot can also be launched from PowerShell using:

```powershell
.\Godot_v4.x-stable_win64.exe --rendering-method gl_compatibility
```

Replace the executable name with the actual downloaded filename.

If the problem persists, verify the NVIDIA or other graphics
drivers installed on the Windows host.

### 6.3. Godot Cannot Open the Project

Verify that the project directory contains:

```text
project.godot
```

From the Godot Project Manager, select **Import** and
navigate to the corresponding project directory.

If an existing project was created using a different Godot
version, verify compatibility before upgrading it.

Back up the project before performing a major engine upgrade.

### 6.4. The Scene Appears Black

Verify that:

- A `Camera3D` node exists.
- The camera is enabled as the current camera.
- The camera is pointing towards the test object.
- A light source exists.
- The mesh resources have been assigned correctly.

Check the camera preview inside the Godot editor.

### 6.5. GDScript Reports a Missing Node

Possible error:

```text
Node not found: "TestObject"
```

The test script expects a node named exactly:

```text
TestObject
```

Verify that it is a direct child of the `Main` node.

The scene tree should resemble:

```text
Main
└── TestObject
```

Godot node names and resource paths are case-sensitive
in relevant contexts.

### 6.6. The Wrong Scene Runs When Pressing F5

Open:

```text
Project → Project Settings
```

Locate the main scene configuration under Application
and Run settings.

Select:

```text
res://scenes/main.tscn
```

Alternatively, use `F6` to run the currently opened scene.

### 6.7. The Project Contains Too Many Generated Files

Verify that the `.godot/` directory is excluded from Git.

Check the repository status:

```powershell
git status
```

Do not commit generated cache files or local editor data.

### 6.8. Godot Cannot Connect to ROSBridge

ROSBridge communication will be implemented in Step 08.

If the Windows connectivity verification fails, verify that:

- Ubuntu WSL2 is running.
- The MicroDuck ROS 2 environment is available.
- ROSBridge is running.
- Port `9090` is listening.
- The Windows-to-WSL localhost connection works.

Run:

```powershell
Test-NetConnection -ComputerName 127.0.0.1 -Port 9090
```

Refer to:

[Step 06 — ROSBridge Installation](06_rosbridge.md)

---

## 7. Completion Checklist

### Godot Installation

- [ ] Godot 4 Standard edition has been downloaded.
- [ ] Godot has been extracted into a permanent directory.
- [ ] The Godot Project Manager opens successfully.
- [ ] The installed Godot version has been recorded.

### Project Configuration

- [ ] The MicroDuck-HRI Godot project has been created or imported.
- [ ] The project is stored inside the Windows filesystem.
- [ ] The Compatibility renderer has been configured.
- [ ] The project directory structure has been created.
- [ ] Godot-generated cache files are excluded from Git.

### Scene Verification

- [ ] The main 3D scene has been created.
- [ ] A ground plane has been added.
- [ ] A test object has been added.
- [ ] A camera has been configured.
- [ ] A light source has been configured.
- [ ] GDScript executes successfully.
- [ ] The test object rotates during runtime.
- [ ] The project runs without fatal errors.

### Communication Preparation

- [ ] ROSBridge is accessible from Windows.
- [ ] The WebSocket endpoint has been identified.
- [ ] The project is ready for ROS 2 communication development.

### References

- [Godot Engine](https://godotengine.org/)
- [Godot Windows Downloads](https://godotengine.org/download/windows/)
- [Godot Official Documentation](https://docs.godotengine.org/en/stable/)
- [Godot Project Manager](https://docs.godotengine.org/en/stable/tutorials/editor/project_manager.html)
- [Godot Rendering Methods](https://docs.godotengine.org/en/stable/tutorials/rendering/renderers.html)
- [Godot Project Organization](https://docs.godotengine.org/en/stable/tutorials/best_practices/project_organization.html)
- [Godot Version Control](https://docs.godotengine.org/en/stable/tutorials/best_practices/version_control_systems.html)
- [Godot WebSocketPeer](https://docs.godotengine.org/en/stable/classes/class_websocketpeer.html)
- [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents)
- [ROSBridge Suite](https://github.com/RobotWebTools/rosbridge_suite)

### Next Step

After successfully installing Godot and verifying the initial
3D environment, the next step is to establish communication
between Godot and ROS 2.

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| [← ROSBridge Installation](06_rosbridge.md) | [Main README](../../README.md) | [Godot and ROS 2 Communication →](08_godot_ros2_bridge.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
