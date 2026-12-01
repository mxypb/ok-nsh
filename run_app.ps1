param(
    [switch]$DebugMode,
    [switch]$Mcp,
    [int]$Port = 8765
)

$ErrorActionPreference = 'Stop'

$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$sharedRoot = Join-Path (Split-Path $PSScriptRoot -Parent) 'ok-script-app\data\apps\ok-script-app'
$sharedPython = Join-Path $sharedRoot 'python\python.exe'
$sharedRepo = Join-Path $sharedRoot 'repo'

if (Test-Path $venvPython) {
    $pythonExe = $venvPython
} elseif (Test-Path $sharedPython) {
    $pythonExe = $sharedPython
    if (Test-Path (Join-Path $sharedRepo 'ok')) {
        $env:PYTHONPATH = if ($env:PYTHONPATH) { "$sharedRepo;$env:PYTHONPATH" } else { $sharedRepo }
    }
} else {
    $pythonExe = 'python'
}

$env:PYTHONIOENCODING = 'utf-8'

Push-Location $PSScriptRoot
try {
    if ($Mcp) {
        & $pythonExe "$PSScriptRoot\start_mcp.py" --port $Port
    } elseif ($DebugMode) {
        & $pythonExe "$PSScriptRoot\main_debug.py"
    } else {
        & $pythonExe "$PSScriptRoot\main.py"
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
