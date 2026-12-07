$ErrorActionPreference = "Stop"

$Root = (Resolve-Path "$PSScriptRoot\..\..").Path

Set-Location $Root

New-Item -ItemType Directory -Force external | Out-Null

Set-Location external

if (!(Test-Path "godot_rl_agents")) {
    git clone --recursive https://github.com/edbeeching/godot_rl_agents.git

    if ($LASTEXITCODE -ne 0) {
        throw "Git clone failed"
    }
}

Set-Location godot_rl_agents

py -3.12 -m venv .venv

if ($LASTEXITCODE -ne 0) {
    throw "Virtual environment creation failed"
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip

.\.venv\Scripts\python.exe -m pip install `
    godot-rl `
    stable-baselines3 `
    gymnasium `
    tensorboard `
    wandb `
    onnx `
    onnxruntime

if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed"
}

Write-Host "Godot RL Agents installation completed."
