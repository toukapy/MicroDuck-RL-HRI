#!/usr/bin/env bash

set -uo pipefail

# ============================================================
# MicroDuck-HRI
# Linux dependency verification script
# ============================================================

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

RL_DIR="${MICRODUCK_RL_DIR:-$ROOT/external/microduck_rl}"
ROS2_DIR="${MICRODUCK_ROS2_DIR:-$ROOT/external/microduck_ros2}"

export PATH="$HOME/.local/bin:$HOME/.pixi/bin:$PATH"

# Terminal colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PASSED=0
FAILED=0
WARNINGS=0

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

success() {
    echo -e "${GREEN}[OK]${NC} $1"
    PASSED=$((PASSED + 1))
}

failure() {
    echo -e "${RED}[ERROR]${NC} $1"
    FAILED=$((FAILED + 1))
}

warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
    WARNINGS=$((WARNINGS + 1))
}

section() {
    echo ""
    echo -e "${BLUE}------------------------------------------${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}------------------------------------------${NC}"
}

check_command() {
    if command -v "$1" >/dev/null 2>&1; then
        success "$1 is installed."
    else
        failure "$1 is not installed."
    fi
}

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE} MicroDuck-HRI | Dependency Checker${NC}"
echo -e "${BLUE}==========================================${NC}"

# ------------------------------------------------------------
# Operating system
# ------------------------------------------------------------

section "1. Operating System"

if [ "$(uname -s)" = "Linux" ]; then
    success "Linux operating system detected."
else
    failure "This script requires Linux."
fi

if grep -qi microsoft /proc/sys/kernel/osrelease; then
    success "Windows Subsystem for Linux detected."

    if grep -qi wsl2 /proc/sys/kernel/osrelease; then
        success "WSL2 kernel detected."
    else
        warning "Could not explicitly identify the WSL2 kernel."
    fi
else
    warning "WSL was not detected. Native Linux may be in use."
fi

if [ -f /etc/os-release ]; then
    grep '^PRETTY_NAME=' /etc/os-release
fi

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------

section "2. System Dependencies"

check_command git
check_command curl
check_command gcc
check_command python3
check_command uv
check_command pixi

# ------------------------------------------------------------
# NVIDIA GPU
# ------------------------------------------------------------

section "3. NVIDIA GPU"

if command -v nvidia-smi >/dev/null 2>&1; then

    if nvidia-smi >/dev/null 2>&1; then

        success "NVIDIA GPU is accessible."

        nvidia-smi \
            --query-gpu=name,driver_version,memory.total \
            --format=csv

    else

        failure "nvidia-smi could not access the GPU."

    fi

else

    failure "nvidia-smi was not found."

fi

# ------------------------------------------------------------
# MicroDuck RL repository
# ------------------------------------------------------------

section "4. MicroDuck RL"

if [ -d "$RL_DIR" ]; then

    success "MicroDuck RL repository found."

    echo "Location: $RL_DIR"

    if git -C "$RL_DIR" rev-parse HEAD >/dev/null 2>&1; then
        echo "Git commit: $(git -C "$RL_DIR" rev-parse HEAD)"
    fi

    if [ -x "$RL_DIR/.venv/bin/python" ]; then

        success "MicroDuck RL virtual environment found."

        RL_PYTHON="$RL_DIR/.venv/bin/python"

        "$RL_PYTHON" --version

        # MuJoCo
        if "$RL_PYTHON" -c \
            "import mujoco; print('MuJoCo:', mujoco.__version__)"; then

            success "MuJoCo is available."

        else

            failure "MuJoCo import failed."

        fi

        # PyTorch
        if "$RL_PYTHON" -c \
            "import torch; print('PyTorch:', torch.__version__)"; then

            success "PyTorch is available."

        else

            failure "PyTorch import failed."

        fi

        # CUDA
        if "$RL_PYTHON" -c \
            "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"; then

            success "PyTorch CUDA support is available."

        else

            failure "PyTorch cannot access CUDA."

        fi

        # Warp
        if "$RL_PYTHON" -c \
            "import warp as wp; wp.init(); assert wp.is_cuda_available(); print(wp.get_devices())"; then

            success "NVIDIA Warp CUDA support is available."

        else

            failure "NVIDIA Warp GPU initialization failed."

        fi

        # MuJoCo Warp
        if "$RL_PYTHON" -c "import mujoco_warp"; then

            success "MuJoCo Warp is available."

        else

            failure "MuJoCo Warp import failed."

        fi

        # MJLab
        if "$RL_PYTHON" -c "import mjlab"; then

            success "MJLab is available."

        else

            failure "MJLab import failed."

        fi

        # Registered environments
        if [ -x "$RL_DIR/.venv/bin/list-envs" ] &&
            (
                cd "$RL_DIR"
                .venv/bin/list-envs
            ); then

            success "MicroDuck RL environments are available."

        else

            failure "Could not list MicroDuck RL environments."

        fi

    else

        failure "MicroDuck RL virtual environment was not found."

    fi

else

    failure "MicroDuck RL repository was not found."
    echo "Expected location: $RL_DIR"

fi

# ------------------------------------------------------------
# MicroDuck ROS 2
# ------------------------------------------------------------

section "5. MicroDuck ROS 2"

if [ -d "$ROS2_DIR" ]; then

    success "MicroDuck ROS 2 repository found."

    echo "Location: $ROS2_DIR"

    if git -C "$ROS2_DIR" rev-parse HEAD >/dev/null 2>&1; then
        echo "Git commit: $(git -C "$ROS2_DIR" rev-parse HEAD)"
    fi

    if command -v pixi >/dev/null 2>&1; then

        ROS_PACKAGES="$(
            cd "$ROS2_DIR"
            pixi run ros2 pkg list 2>/dev/null
        )"

        if [ -n "$ROS_PACKAGES" ]; then

            success "ROS 2 is available."

            if grep -Fxq "rosbridge_server" <<< "$ROS_PACKAGES"; then
                success "ROSBridge server is installed."
            else
                failure "ROSBridge server is not installed."
            fi

            if grep -Fxq "rosapi" <<< "$ROS_PACKAGES"; then
                success "ROS API is installed."
            else
                failure "ROS API is not installed."
            fi

        else

            failure "Could not access ROS 2 packages."

        fi

        SETUP_FILE="$(
            find "$ROS2_DIR" \
                -path "$ROS2_DIR/.pixi" -prune -o \
                -path '*/install/setup.bash' -print -quit
        )"

        if [ -n "$SETUP_FILE" ]; then
            success "Compiled ROS 2 workspace found."
            echo "$SETUP_FILE"
        else
            warning "ROS 2 workspace setup.bash was not found."
            echo "Run pixi run build and verify its output."
        fi

    fi

else

    failure "MicroDuck ROS 2 repository was not found."
    echo "Expected location: $ROS2_DIR"

fi

# ------------------------------------------------------------
# ROSBridge WebSocket
# ------------------------------------------------------------

section "6. ROSBridge Server"

if timeout 3 bash -c \
    'echo > /dev/tcp/127.0.0.1/9090' 2>/dev/null; then

    success "TCP port 9090 is reachable."

else

    warning "ROSBridge port 9090 is not reachable."
    echo "ROSBridge may not be running."

fi

# ------------------------------------------------------------
# Graphical environment
# ------------------------------------------------------------

section "7. Graphical Environment"

if [ -n "${DISPLAY:-}" ]; then

    success "DISPLAY is configured."
    echo "DISPLAY=$DISPLAY"

else

    warning "DISPLAY is not configured."

fi

if [ -n "${WAYLAND_DISPLAY:-}" ]; then

    success "Wayland display is available."

else

    warning "Wayland display was not detected."

fi

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

section "Dependency Verification Summary"

echo -e "${GREEN}Passed:   $PASSED${NC}"
echo -e "${YELLOW}Warnings: $WARNINGS${NC}"
echo -e "${RED}Failed:   $FAILED${NC}"

echo ""

if [ "$FAILED" -eq 0 ]; then

    echo -e "${GREEN}All required dependency checks passed.${NC}"
    exit 0

else

    echo -e "${RED}Some dependency checks failed.${NC}"
    echo "Review the errors before continuing."
    exit 1

fi
