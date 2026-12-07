#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# MicroDuck-HRI
# ROSBridge installation script
# ============================================================

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ROS2_DIR="${1:-$ROOT/external/microduck_ros2}"

PACKAGE="ros-jazzy-rosbridge-suite"

# Terminal colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE} MicroDuck-HRI | ROSBridge Installation${NC}"
echo -e "${BLUE}==========================================${NC}"

# ------------------------------------------------------------
# Check Pixi installation
# ------------------------------------------------------------

if ! command -v pixi >/dev/null 2>&1; then
    export PATH="$HOME/.pixi/bin:$PATH"
fi

if ! command -v pixi >/dev/null 2>&1; then
    echo -e "${RED}[ERROR] Pixi is not installed.${NC}"
    echo "Install MicroDuck ROS 2 before running this script."
    exit 1
fi

echo -e "${GREEN}[OK] Pixi is available.${NC}"

# ------------------------------------------------------------
# Check MicroDuck ROS 2 repository
# ------------------------------------------------------------

if [ ! -d "$ROS2_DIR" ]; then
    echo -e "${RED}[ERROR] MicroDuck ROS 2 repository not found.${NC}"
    echo "Expected directory: $ROS2_DIR"
    echo "Run install_microduck_ros2.sh first."
    exit 1
fi

cd "$ROS2_DIR"

echo -e "${GREEN}[OK] MicroDuck ROS 2 repository found.${NC}"

# ------------------------------------------------------------
# Check ROS 2 environment
# ------------------------------------------------------------

echo -e "${BLUE}[INFO] Checking ROS 2 environment...${NC}"

if ! pixi run ros2 pkg list >/dev/null 2>&1; then
    echo -e "${RED}[ERROR] ROS 2 is not available in Pixi.${NC}"
    echo "Try running:"
    echo "  pixi install"
    echo "  pixi run build"
    exit 1
fi

echo -e "${GREEN}[OK] ROS 2 is available.${NC}"

# ------------------------------------------------------------
# Install ROSBridge
# ------------------------------------------------------------

echo -e "${BLUE}[INFO] Checking ROSBridge installation...${NC}"

if pixi run ros2 pkg list | grep -Fxq "rosbridge_server"; then

    echo -e "${GREEN}[OK] ROSBridge is already installed.${NC}"

else

    echo -e "${BLUE}[INFO] Installing ROSBridge...${NC}"

    if ! pixi add "$PACKAGE"; then
        echo -e "${RED}[ERROR] ROSBridge installation failed.${NC}"
        echo "Check the Pixi channels and ROS 2 distribution."
        exit 1
    fi

fi

# ------------------------------------------------------------
# Verify installation
# ------------------------------------------------------------

echo -e "${BLUE}[INFO] Verifying ROSBridge packages...${NC}"

PACKAGES="$(pixi run ros2 pkg list)"

if ! grep -Fxq "rosbridge_server" <<< "$PACKAGES"; then
    echo -e "${RED}[ERROR] rosbridge_server was not found.${NC}"
    exit 1
fi

if ! grep -Fxq "rosapi" <<< "$PACKAGES"; then
    echo -e "${RED}[ERROR] rosapi was not found.${NC}"
    exit 1
fi

echo -e "${GREEN}[OK] ROSBridge packages are available.${NC}"

# ------------------------------------------------------------
# Installation completed
# ------------------------------------------------------------

echo ""
echo -e "${GREEN}==========================================${NC}"
echo -e "${GREEN} ROSBridge installation completed${NC}"
echo -e "${GREEN}==========================================${NC}"

echo ""
echo "To start ROSBridge:"
echo ""
echo "  cd \"$ROS2_DIR\""
echo "  pixi run ros2 launch rosbridge_server rosbridge_websocket_launch.xml"
echo ""
echo "Default WebSocket endpoint:"
echo ""
echo "  ws://127.0.0.1:9090"
echo ""
echo "Keep ROSBridge running while using Godot."
