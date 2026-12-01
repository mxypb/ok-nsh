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
    Get-ChildItem -Path '.\tests\*.py' | Sort-Object Name | ForEach-Object {
        Write-Host "Running tests in $($_.Name)"
        & $pythonExe -m unittest $_.FullName
        if ($LASTEXITCODE -ne 0) {
            throw "Tests failed in $($_.FullName)"
        }
    }
    Write-Host 'All ok-nsh tests passed.'
} finally {
    Pop-Location
}
