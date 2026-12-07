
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

## 8. Prepare the project WorkSpace

Linux repositories and Python environments should preferably be stored
inside the Linux filesystem rather than the mounted Windows filesystem.

For example, use:

```text
/home/username/RL_HRI/
```

Instead of:

```text
/mnt/c/Users/username/
```

Keeping Linux projects inside the Linux filesystem can improve
filesystem performance during package installation, compilation and
reinforcement learning experiments.

### 8.1. Create the Workspace

Inside Ubuntu:

```bash
mkdir -p ~/RL_HRI
```

Enter the workspace:

```bash
cd ~/RL_HRI
```

### 8.2. Clone MicroDuck-RL-HRI

If the repository has not already been downloaded, copy its HTTPS clone
URL from GitHub and execute:

```bash
git clone <REPOSITORY_URL> MicroDuck-RL-HRI
```

Replace `<REPOSITORY_URL>` with the actual GitHub repository URL before
executing the command.

Enter the repository:

```bash
cd MicroDuck-RL-HRI
```

### 8.3. Project Directory Structure

The framework will progressively create the following directory structure:

```text
RL_HRI/
└── MicroDuck-RL-HRI/
    ├── README.md
    ├── docs/
    ├── scripts/
    │   ├── linux/
    │   └── windows/
    ├── external/
    │   ├── microduck_rl/
    │   └── microduck_ros2/
    ├── godot/
    ├── examples/
    └── tests/
```

The external repositories will be downloaded during subsequent
installation steps.

| Directory | Purpose |
| :--- | :--- |
| `docs/` | Installation guides and tutorials |
| `scripts/` | Automated installation and verification scripts |
| `external/` | Third-party repositories and dependencies |
| `godot/` | Godot projects and communication scripts |
| `examples/` | Example applications and experiments |
| `tests/` | Framework verification and integration tests |

> [!IMPORTANT]
> Do not share Python virtual environments between Windows and Ubuntu.
> Each operating system requires its own compatible Python environment.

### 8.4. Access Ubuntu Files from Windows

To open the current Ubuntu directory in Windows File Explorer:

```bash
explorer.exe .
```

This allows users to access the Linux workspace from the Windows desktop.

---

## 9. Useful WSL Commands

The following commands must be executed in Windows PowerShell.

| Command | Description |
| :--- | :--- |
| `wsl --list --online` | List available Linux distributions |
| `wsl -l -v` | List installed distributions |
| `wsl --status` | Display WSL configuration |
| `wsl --version` | Display installed WSL version |
| `wsl --update` | Update WSL |
| `wsl -d Ubuntu-24.04` | Launch Ubuntu |
| `wsl --set-default-version 2` | Set WSL2 as the default version |
| `wsl --terminate Ubuntu-24.04` | Stop the Ubuntu distribution |
| `wsl --shutdown` | Stop all running WSL distributions |

To exit an Ubuntu terminal normally, execute inside Ubuntu:

```bash
exit
```

> [!WARNING]
> The `wsl --shutdown` and `wsl --terminate` commands stop running Linux
> processes, including simulations, ROS 2 nodes and reinforcement learning
> experiments.
>
> Save your work and stop active training jobs before executing them.

---

## 10. Troubleshooting

This section documents common problems that may occur during the
installation and configuration of WSL2.

### 10.1. WSL Is Installed but No Linux Distribution Is Available

When executing:

```powershell
wsl -l -v
```

Windows may display:

```text
Windows Subsystem for Linux has no installed distributions.
```

This commonly occurs when Windows has enabled the required optional
components but has not yet completed the distribution installation.

If Windows has requested a restart, restart the computer.

After restarting, execute:

```powershell
wsl --install -d Ubuntu-24.04
```

Verify the result:

```powershell
wsl -l -v
```

If Ubuntu is already listed, launch the existing distribution instead
of reinstalling it.

---

### 10.2. WslRegisterDistribution Failed with Error 0x80370114

The following error may appear during Ubuntu initialization:

```text
WslRegisterDistribution failed with error: 0x80370114

The operation could not be started because a required
feature is not installed.
```

A similar virtualization-related startup problem may produce error
`0x80370102`.

These errors may indicate that the virtualization components required
by WSL2 are unavailable, disabled or incorrectly configured.

#### Solution 1: Verify Hardware Virtualization

Open:

```text
Task Manager → Performance → CPU
```

Check that:

```text
Virtualization: Enabled
```

If virtualization is disabled, follow Section 4.

#### Solution 2: Check Windows Optional Features

Open administrator PowerShell.

Check the Virtual Machine Platform:

```powershell
Get-WindowsOptionalFeature -Online -FeatureName VirtualMachinePlatform
```

Check the Windows Subsystem for Linux feature:

```powershell
Get-WindowsOptionalFeature -Online -FeatureName Microsoft-Windows-Subsystem-Linux
```

If Virtual Machine Platform is disabled, enable it:

```powershell
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
```

If the Windows Subsystem for Linux optional component is disabled,
enable it as part of the troubleshooting process:

```powershell
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
```

Alternatively, allow WSL to install its required components:

```powershell
wsl --install --no-distribution
```

Restart Windows.

After restarting:

```powershell
wsl --status
```

Try launching Ubuntu again:

```powershell
wsl -d Ubuntu-24.04
```

> [!NOTE]
> The full Hyper-V Windows role is not required for WSL2.
> WSL2 can also run on compatible Windows Home installations.

---

### 10.3. Virtualization Is Enabled but WSL2 Cannot Start

In some cases, Task Manager reports that hardware virtualization is
enabled, but WSL still displays a virtualization error.

The Windows hypervisor may not be configured to start during boot.

Open administrator PowerShell.

Inspect the boot configuration:

```powershell
bcdedit /enum
```

Alternatively, filter the relevant setting:

```powershell
bcdedit /enum | findstr /i hypervisorlaunchtype
```

If the hypervisor launch type is set to:

```text
hypervisorlaunchtype    Off
```

Enable automatic hypervisor startup:

```powershell
bcdedit /set hypervisorlaunchtype auto
```

Restart the computer.

Check whether the Windows hypervisor is active:

```powershell
Get-CimInstance Win32_ComputerSystem | Select-Object HypervisorPresent
```

The expected result on a functioning WSL2 host is normally:

```text
HypervisorPresent
-----------------
True
```

Check WSL again:

```powershell
wsl --status
```

---

### 10.4. Hyper-V Host Compute Service Is Missing

When executing:

```powershell
Get-Service vmcompute
```

Windows may display:

```text
Cannot find any service with service name 'vmcompute'.
```

This may indicate that some virtualization components are unavailable
or incorrectly configured.

Inspect the relevant Windows optional features:

```powershell
Get-WindowsOptionalFeature -Online | Where-Object {
    $_.FeatureName -match "VirtualMachinePlatform|Hyper-V|Subsystem-Linux|HypervisorPlatform"
} | Format-Table FeatureName, State
```

If Windows components appear damaged, consider running the Windows
component repair tools.

Execute in administrator PowerShell:

```powershell
DISM /Online /Cleanup-Image /RestoreHealth
```

After DISM completes, execute:

```powershell
sfc /scannow
```

Restart Windows and verify WSL again:

```powershell
wsl --status
```

> [!NOTE]
> A missing `vmcompute` service is a diagnostic clue rather than
> definitive proof of a particular problem.
>
> If the problem persists, consult Microsoft's official WSL
> troubleshooting documentation or your system administrator.

> [!CAUTION]
> Do not use `wsl --unregister` as a routine troubleshooting command.
> It permanently deletes the selected Linux distribution and its data.

---

### 10.5. Network Connection Errors Inside Ubuntu

When downloading packages or external installation scripts, the
following error may occur:

```text
curl: (28) Failed to connect to server
```

This can be caused by:

- Temporary server unavailability.
- DNS resolution problems.
- WSL networking problems.
- Proxy configuration.
- VPN or organizational network restrictions.

First, check whether the same website is accessible from Windows.

Then, inside Ubuntu, check hostname resolution:

```bash
getent hosts github.com
```

Check GitHub connectivity:

```bash
curl -I --connect-timeout 15 https://github.com
```

Check another website:

```bash
curl -I --connect-timeout 15 https://ubuntu.com
```

| Result | Possible Cause |
| :--- | :--- |
| All websites fail | General networking problem |
| Hostnames cannot be resolved | DNS configuration problem |
| Only one website fails | Server-specific connectivity problem |
| DNS works but connections time out | Routing, proxy or network policy problem |

A WSL restart may resolve temporary networking problems.

Save your work, close Ubuntu and execute in PowerShell:

```powershell
wsl --shutdown
```

Reopen Ubuntu:

```powershell
wsl -d Ubuntu-24.04
```

Repeat the connectivity checks.

> [!WARNING]
> Do not disable the Windows firewall or modify DNS settings without
> first identifying the cause of the connectivity problem.

---

### 10.6. Linux Graphical Applications Do Not Open

If graphical Linux applications cannot be opened, update WSL from
PowerShell:

```powershell
wsl --update
```

Save your work and restart the WSL environment:

```powershell
wsl --shutdown
```

Reopen Ubuntu and check:

```bash
echo $DISPLAY
```

```bash
echo $WAYLAND_DISPLAY
```

Verify OpenGL:

```bash
glxinfo -B
```

Make sure that the Windows graphics drivers are up to date.

Do not manually override display environment variables unless
diagnosing a specific display configuration problem.

Headless reinforcement learning may still be possible even when
graphical applications are unavailable.

---

### 10.7. Windows Python Commands Do Not Work Inside Ubuntu

Executing the following command inside Ubuntu:

```bash
py -3.12 -m venv .venv
```

May produce:

```text
Command 'py' not found
```

The `py` command is commonly used as the Windows Python launcher.

It is not the standard Python launcher in Ubuntu.

Inside Ubuntu, use:

```bash
python3 --version
```

For a standard Linux Python virtual environment, use:

```bash
python3 -m venv .venv
```

The corresponding activation command is:

```bash
source .venv/bin/activate
```

In Windows PowerShell, the corresponding commands are:

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

> [!IMPORTANT]
> Installing the Ubuntu package `pythonpy` does not install the
> Windows Python launcher.

The MicroDuck RL installation tutorial will use `uv` to manage its
Python version and virtual environment independently.

---

## 11. Completion Checklist

Before proceeding to the next installation tutorial, verify that the
following requirements have been completed:

### Windows Configuration

- [ ] Hardware virtualization is enabled.
- [ ] Virtual Machine Platform is available.
- [ ] WSL is installed.
- [ ] WSL has been updated.
- [ ] Ubuntu uses WSL2.

### Ubuntu Configuration

- [ ] Ubuntu 24.04 LTS is installed.
- [ ] Ubuntu starts successfully.
- [ ] A Linux username and password have been configured.
- [ ] Ubuntu packages have been updated.
- [ ] Git is available.
- [ ] curl is available.
- [ ] Basic development tools are installed.

### Development Environment

- [ ] Ubuntu can access external repositories over HTTPS.
- [ ] The MicroDuck-HRI workspace has been created.
- [ ] The difference between PowerShell and Bash is understood.
- [ ] Graphical application support has been checked (optional).

The following components will be configured in subsequent tutorials:

| Component | Installation Step |
| :--- | :--- |
| NVIDIA GPU and CUDA | Step 02 |
| MicroDuck and MuJoCo | Step 03 |
| MJLab and Reinforcement Learning | Step 04 |
| ROS 2 | Step 05 |
| ROSBridge | Step 06 |
| Godot | Step 07 |
| Godot and ROS 2 Communication | Step 08 |
| Godot RL Agents | Step 09 |

---

## 12. References

- [Microsoft Learn — Install WSL](https://learn.microsoft.com/windows/wsl/install)
- [Microsoft Learn — Basic Commands for WSL](https://learn.microsoft.com/windows/wsl/basic-commands)
- [Microsoft Learn — Troubleshooting WSL](https://learn.microsoft.com/windows/wsl/troubleshooting)
- [Microsoft Learn — Run Linux GUI Applications with WSL](https://learn.microsoft.com/windows/wsl/tutorials/gui-apps)
- [Microsoft Learn — Working Across Windows and Linux File Systems](https://learn.microsoft.com/windows/wsl/filesystems)
- [Ubuntu — Official Website](https://ubuntu.com/)
- [ROS 2 Jazzy Documentation](https://docs.ros.org/en/jazzy/)

---

## 13. Next Step

After successfully installing and configuring WSL2, the next step is
to configure NVIDIA GPU access from Ubuntu.

This will allow the Linux environment to use the GPU for:

- PyTorch computation.
- NVIDIA Warp.
- MuJoCo Warp.
- Parallel simulation environments.
- Reinforcement learning with MJLab.
- PPO policy training.

> [!IMPORTANT]
> Do not install Linux NVIDIA display drivers inside WSL2.
> WSL2 uses the compatible NVIDIA driver installed on the Windows host.
>
> Follow Step 02 before installing GPU-accelerated simulation and
> reinforcement learning dependencies.

---

| Previous | Home | Next |
| :--- | :---: | ---: |
| — | [Main README](../../README.md) | [Step 02 — NVIDIA GPU and CUDA Configuration →](02_cuda_setup.md) |

---

**MicroDuck-RL-HRI** — Open Research and Simulation Framework for Human-Robot Interaction.
