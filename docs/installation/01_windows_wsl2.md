
# Step 01 — Windows and WSL2 Setup

[← Back to the main README](../../README.md)

## 1. Overview

This tutorial prepares a Windows computer to run the Linux components of **MicroDuck-RL-HRI** using Windows Subsystem for Linux 2 (WSL2).

WSL2 allows developers to run a Linux environment directly within Windows without requiring a traditional virtual machine, dual-boot configuration or a separate Linux computer.

MicroDuck-RL-HRI uses a hybrid development architecture in which simulation, robotic communication and motor policy training are primarily executed inside Ubuntu, while interactive environments and visualization tools run natively on Windows.

| Windows (Host) | Ubuntu (WSL2) |
| :--- | :--- |
| Godot Engine | MuJoCo |
| Godot RL Agents | MuJoCo Warp |
| Stable Baselines 3 | MJLab |
| Blender (optional) | MicroDuck RL |
| OpenXR (future integration) | ROS 2 |
| Interactive environments | ROSBridge |

```mermaid
flowchart TD

    A["Windows 11"]

    A --> B["Native Windows Environment"]
    A --> C["WSL2 - Ubuntu 24.04 LTS"]

    B --> D["Godot Engine"]
    B --> E["Godot RL Agents"]
    B --> F["Blender / OpenXR"]

    C --> G["MuJoCo / MuJoCo Warp"]
    C --> H["MJLab / MicroDuck RL"]
    C --> I["ROS 2 / ROSBridge"]

    D <--> I

    classDef host fill:#263238,color:#ffffff,stroke:#607d8b
    classDef windows fill:#1e40af,color:#ffffff,stroke:#60a5fa
    classDef linux fill:#b45309,color:#ffffff,stroke:#fbbf24
    classDef software fill:#0f766e,color:#ffffff,stroke:#5eead4

    class A host
    class B windows
    class C linux
    class D,E,F,G,H,I software
```

At the end of this tutorial, Ubuntu should be running under WSL2 and ready for the NVIDIA GPU and CUDA configuration described in Step 02.

---

## 2. Requirements

### Hardware Requirements

| Component | Recommended Configuration |
| :--- | :--- |
| CPU | Intel or AMD processor with hardware virtualization and SLAT support |
| Architecture | x86-64 |
| RAM | 16 GB minimum recommended |
| RAM for larger experiments | 32 GB or more |
| Storage | At least 50 GB of available disk space for the complete framework |
| GPU | CUDA-capable NVIDIA GPU for GPU-accelerated motor training |
| Internet connection | Required |

### Software Requirements

| Software | Recommended Version |
| :--- | :--- |
| Windows | Windows 11 |
| WSL | WSL2 |
| Linux distribution | Ubuntu 24.04 LTS |
| Terminal | Windows PowerShell or Windows Terminal |

Administrator permissions are required to enable Windows optional components and install WSL2.

> [!NOTE]
> The hardware specifications above are recommendations for the complete MicroDuck-RL-HRI framework rather than official minimum requirements for WSL2 itself.

> [!IMPORTANT]
> An NVIDIA GPU is not required to install WSL2. However, the GPU-accelerated reinforcement learning workflow described in later tutorials requires a compatible NVIDIA GPU.

Ubuntu 24.04 LTS is recommended because it provides a suitable baseline for ROS 2 Jazzy and the dependencies used throughout this framework.

Other Linux distributions and Ubuntu versions may also work, but they have not been systematically validated with this installation workflow.

---

## 3. Understanding the Development Environment

Throughout the installation tutorials, commands are divided into two different terminal environments.

### Windows PowerShell

PowerShell is used to configure Windows, install WSL2 and execute Windows-specific commands.

Example:

```powershell
wsl --status
```
A typical Powershell prompt looks like:

```text
PS C:\Users\username>
```

### Ubuntu Bash

Bash is used inside Ubuntu to install Linux packages, configure Python environments, install ROS 2 and execute the simulation and training tools.

Example:

```bash
cat /etc/os-release
```
A typical Ubuntu terminal prompt looks like:

```text
username@computer:~$
```

### Differences Between Windows and Ubuntu

| Operation | Windows PowerShell | Ubuntu Bash |
| :--- | :--- | :--- |
| Display current directory | `Get-Location` | `pwd` |
| List files | `Get-Children` | `ls` |
| Create a directory | `mkdir` | `mkdir` |
| Environment variables | `$env:VARIABLE` | `$VARIABLE` |
| Home directory | `$HOME` | `~` |
| Python launcher | `py` | `python3` |
| Python virtual environment | `.venv\Scripts\` | `.venv/bin/` |
| Path separator | `\` | `/` |

> [!WARNING]
> Do not execute Windows-specific commands inside Ubuntu or Linux-specific commands directly inside PowerShell.
>
> Always check the terminal indicated in each tutorial before executing a command.

---

## 4. Check Hardware Virtualization

WSL2 requires hardware virtualization to execute its lightweight Linux Virtual machine.

### 4.1. Check Virtualization Status

1. Press `Ctrl + Shift + Esc` to open the Windows Task Manager.
2. Select the **Performance** tab.
3. Select **CPU**.
4. Locate the **Virtualization** field.

The expected result is:

```text
Virtualization: Enabled
```
If virtualization is already enabled, continue to Section 5.

### 4.2 Enable Virtualization in BIOS/UEFI

If virtualization is disabled, it must be anebled in the computer's BIOS or UEFI firmware settings.

The setting depends on the processor manufacturer.

| Processor | Common Virtualization Setting |
| :--- | :--- |
| Intel | Intel Virtualization Technology |
| Intel | VT-x |
| Intel | VMX |
| AMD | SVM Mode |
| AMD | AMD-V |

These settings are commonly located under:

- Advanced Settings
- CPU Configuration
- CPU features
- Advanced CPU Configuration

On Windows 11, UEFI settings may also be accessed through:

```text
Settings
    → System
        → Recovery
            → Advanced startup
                → Restart now
                    → Troubleshoot
                        → Advanced options
                            → UEFI Firmware Settings
```

Enable hardware virtualization, save the chnages and restart the computer.

After restarting, verify the virtualization status again using Task Manager.

> [!CAUTION]
> BIOS and UEFI menus differ between motherboard manufacturers.
> Do not modify unrelated firmware settings.

---

## 5. Install WSL2 and Ubuntu

### 5.1. Open Powershell as Administrator

Open the Windows Start menu and search for: 

```text
PowerShell
```
Right-click the application and select:

```text
Run as administrator
```
Alternatively, open Windows Terminal as administrator and select a PowerShell tab.

### 5.2. Check Existing WSL Distribution

Execute:

```powershell
wsl --liost --verbose
```
Alternatively:

```powershell
wsl -l -v
```
If WSL and Ubuntu are already installed, the output may look similar to:

```text
  NAME            STATE           VERSION
* Ubuntu-24.04    Stopped         2
```
If Ubuntu 24.04 is laready installed and uses WSL2, skip to Section 6.

If not Linux distributions are installed, continue with the following steps.

## 5.3. List Available Linux Distribution

Execute:

```powershell
wsl --list --online
```

Example output:

```text
NAME             FRIENDLY NAME
Ubuntu           Ubuntu
Ubuntu-24.04     Ubuntu 24.04 LTS
Ubuntu-22.04     Ubuntu 22.04 LTS
Debian           Debian GNU/Linux
```
The available distributions may vary depending on the installed WSL version and the current Microsoft distribution catalog.

For MicroDuck-RL-HRI, select:

```text
Ubuntu-24.04
```

### 5.4. Install Ubuntu 24.04 LTS

Execute the following command in administrator PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
```
Windows will enable the required optional components, download ubuntu and prepare the Linux environment.

During installation, Windows may display messages such as:

```text
Installing optional Windows component:
VirtualMachinePlatform
```
Followed by:

```text
The requested operation completed succesfully.
Changes will not be effective until the system is rebooted.
```

> [!IMPORTANT]
> If windows requests a restart, restart the computer before continuing.
>
> At this stage, Windows may have enabled the virutalization components without completing the Ubuntu installation.

After restarting, check whether Ubuntu is installed:

```powershell
wsl -l -v
```
If no distribution is available, repeat:

```powershell
wsl --install -d Ubuntu-24.04
```

## 5.5. Alternative Download Method

If Ubuntu cannot be downloaded through the default installation method, try downloading it directly:

```powershell
wsl --install --web-download -d Ubuntu-24.04
```

### 5.6. Update WSL

Once WSL is installed, execute:

```powershell
wsl --update
```
Set WSL2 as the default version for future distirbutions:

```powershell
wsl --set-default-version 2
```
Check the WSL configuration:

```powershell
wsl --status
```
The default version should be:

```text
Default Version: 2
```

> [!NOTE]
> Setting WSL2 as the default version does not automatically convert existing WSL1 distributions.

---

## 6. Initialize Ubuntu

### 6.1. Launch Ubuntu

Open Ubuntu 24.04 from the Windows Start menu.

Alternatively, execute the following command in PowerShell:

```powershell
wsl -d Ubuntu-24.04
```
During the first execution, Ubuntu will complete its intiialization and request a Linux username. Choose a username for your Ubuntu environment, and later, choose a password.

> [!NOTE]
> The password will not be displayed while typing. This is normal behavior in Linux terminals.

After completing the initialization, the terminal should display a prompt similar to:

```text
username@computer:~$
```

### 6.2. Update Ubuntu

From this point, execute the following commands inside the **Ubuntu terminal**, not PowerShell.

Update the package index:

```bash
sudo apt update
```
Upgrade installed packages:

```bash
sudo apt upograde -y
```

### 6.3. Install Basic Development Tools

Install the tools required by the following installation tutorials:

```bash
sudo apt install -y \
    git \
    curl \
    ca-certificates \
    build-essential
```

| Package | Purpose |
| :--- | :--- |
| `git` | Download and manage Git repositories |
| `curl` | Download files and access HTTP endpoints |
| `ca-certificates` | Verify HTTPS connections |
| `build-essential` | Compile software and native dependencies |

Additional simulation, Python and ROS 2 dpeendencies willl be installed in subsequent tutorials.

---

## 7. Verify the Installation

### 7.1. Verify WSL2 from Windows

Open a separate PowerShell terminal and execute:

```powershell
wsl -l -v
```

Expected output:

```text
  NAME            STATE           VERSION
* Ubuntu-24.04    Running         2
```

The `STATE` field may also display `Stopped` when Ubuntu is not running.

The important value is:

```text
VERSION: 2
```
If Ubuntu is using WSL1, convert it using:

```powershell
wsl --set-version Ubuntu-24.04 2
```
Back up important data before converting an existing distirbution.

Check the installed WSL version:

```powershell
wsl --version
```
Check the current WSL configuration:

```powershell
wsl --status
```

### 7.2. VErify the Ubuntu Distribution

Inside Ubuntu, execute:

```bash
cat /etc/os-release
```
The output should identify Ubuntu 24.04 LTS.

Check the Linux kernel:

```bash
uname -r
```
The kernel name will typically contain a string similar to:

```text
microsoft-standard-WSL2
```
Check teh system architecture:

```bash
uname -m
```
For the recommended installation workflow, the expected result is:

```text
x86_64
```

### 7.3. Verify Development Tools

```bash
git --version
```

```bash
curl --version
```

```bash
gcc --version
```
Each command should display its corresponding installed version.

### 7.4. Verify Internet Connectivity

Several components of MicroDuck-RL-HRI must be downloaded from external repositories.

Check HTTPS connectivity to GitHub:

```bash
curl -I --connect-timeout 15 https://github.com
```
An HTTP response indicates that GitHub is reachable.

If the command fails or times out, refer to Section 10.5.

### 7.5. Verify Graphical Application Support

WSL supports Linux graphical applications through WSLg.

This functionality is useful for opening the native MuJoCo viewer
directly from Ubuntu.

Check the display environment variables:

```bash
echo $DISPLAY
```

```bash
echo $WAYLAND_DISPLAY
```

Typical output:

```text
:0
```

```text
wayland-0
```

Install the OpenGL diagnostic tools:

```bash
sudo apt install -y mesa-utils
```

Check the OpenGL configuration:

```bash
glxinfo -B
```

This command displays information about the available graphics renderer
and OpenGL implementation.

> [!NOTE]
> Graphical rendering and CUDA computation are different capabilities.
> A successful OpenGL check does not guarantee that PyTorch or NVIDIA
> Warp can access the GPU.
>
> GPU configuration will be covered in Step 02.

---

## 6. Expected Output

## 7. Troubleshooting

## 8. References

---

[Next Step: NVIDIA GPU and CUDA Configuration →](02_cuda_setup.md)
