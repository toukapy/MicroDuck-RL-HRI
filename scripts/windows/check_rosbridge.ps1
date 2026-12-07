# ============================================================
# MicroDuck-HRI
# Windows ROSBridge connectivity checker
# ============================================================

param(
    [string]$ServerAddress = "127.0.0.1",
    [int]$Port = 9090,
    [int]$TimeoutSeconds = 5
)

$ErrorActionPreference = "Stop"

$Passed = 0
$Failed = 0

$WebSocketURL = "ws://${ServerAddress}:${Port}"

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

function Write-Success {
    param([string]$Message)

    Write-Host "[OK] $Message" -ForegroundColor Green
    $script:Passed++
}

function Write-Failure {
    param([string]$Message)

    Write-Host "[ERROR] $Message" -ForegroundColor Red
    $script:Failed++
}

function Write-InformationMessage {
    param([string]$Message)

    Write-Host "[INFO] $Message" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host " MicroDuck-HRI | ROSBridge Checker" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

Write-InformationMessage "Target: $WebSocketURL"

# ------------------------------------------------------------
# Check WSL
# ------------------------------------------------------------

Write-Host ""
Write-Host "1. Checking WSL installation" -ForegroundColor Cyan

if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {

    Write-Success "WSL is installed."

    wsl.exe --list --verbose

} else {

    Write-Failure "WSL was not found."

}

# ------------------------------------------------------------
# TCP connectivity
# ------------------------------------------------------------

Write-Host ""
Write-Host "2. Checking TCP connectivity" -ForegroundColor Cyan

$TCPResult = Test-NetConnection `
    -ComputerName $ServerAddress `
    -Port $Port `
    -WarningAction SilentlyContinue

if ($TCPResult.TcpTestSucceeded) {

    Write-Success "TCP port $Port is reachable."

} else {

    Write-Failure "TCP port $Port is not reachable."

    Write-Host ""
    Write-Host "Make sure ROSBridge is running inside Ubuntu:"
    Write-Host ""
    Write-Host "  cd ~/MicroDuck-HRI/external/microduck_ros2"
    Write-Host "  pixi run ros2 launch rosbridge_server rosbridge_websocket_launch.xml"

    Write-Host ""
    Write-Host "If ROSBridge is already running, check WSL networking."

    exit 1
}

# ------------------------------------------------------------
# WebSocket handshake
# ------------------------------------------------------------

Write-Host ""
Write-Host "3. Checking WebSocket handshake" -ForegroundColor Cyan

$Socket = [System.Net.WebSockets.ClientWebSocket]::new()

$Cancellation = [System.Threading.CancellationTokenSource]::new()

$Cancellation.CancelAfter(
    [TimeSpan]::FromSeconds($TimeoutSeconds)
)

try {

    $Socket.ConnectAsync(
        [Uri]$WebSocketURL,
        $Cancellation.Token
    ).GetAwaiter().GetResult()

    if ($Socket.State -eq [System.Net.WebSockets.WebSocketState]::Open) {

        Write-Success "WebSocket connection established."

    } else {

        Write-Failure "Unexpected WebSocket state: $($Socket.State)"

    }

} catch {

    Write-Failure "WebSocket handshake failed."
    Write-Host $_.Exception.Message

} finally {

    $Socket.Dispose()
    $Cancellation.Dispose()

}

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host " Connection Verification Summary" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

Write-Host "Passed: $Passed" -ForegroundColor Green
Write-Host "Failed: $Failed" -ForegroundColor Red

Write-Host ""

if ($Failed -eq 0) {

    Write-Host "ROSBridge WebSocket connectivity verified." -ForegroundColor Green

    Write-Host ""
    Write-Host "Use the following endpoint in Godot:"
    Write-Host ""
    Write-Host "  $WebSocketURL" -ForegroundColor Yellow

    Write-Host ""
    Write-Host "GDScript example:"
    Write-Host ""
    Write-Host "  socket.connect_to_url(`"$WebSocketURL`")"

    exit 0

} else {

    Write-Host "ROSBridge connectivity verification failed." -ForegroundColor Red

    exit 1

}
