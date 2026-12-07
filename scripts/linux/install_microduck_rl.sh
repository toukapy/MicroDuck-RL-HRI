#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "Installing MicroDuck RL..."

sudo apt update

sudo apt install -y \
    git \
    curl \
    build-essential \
    libgl1 \
    libglfw3 \
    libegl1 \
    mesa-utils

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.12

mkdir -p "$ROOT/external"

cd "$ROOT/external"

if [ ! -d microduck_rl ]; then
    git clone https://github.com/pollen-robotics/microduck_rl.git
fi

cd microduck_rl

export UV_HTTP_TIMEOUT=600

uv sync --python 3.12

echo "Checking installation..."

uv run python -c "import mujoco; print(mujoco.__version__)"

uv run list-envs

echo "MicroDuck RL installation completed."
