#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "Installing MicroDuck ROS 2..."

if ! command -v pixi >/dev/null 2>&1; then
    curl -fsSL https://pixi.sh/install.sh | bash
    export PATH="$HOME/.pixi/bin:$PATH"
fi

mkdir -p "$ROOT/external"

cd "$ROOT/external"

if [ ! -d microduck_ros2 ]; then
    git clone https://github.com/Arjunros/microduck_ros2.git
fi

cd microduck_ros2

pixi install
pixi run fetch
pixi run build

echo "MicroDuck ROS 2 installation completed."
