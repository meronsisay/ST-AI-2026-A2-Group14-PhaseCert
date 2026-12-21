param(
    [switch]$PreflightOnly,
    [string]$ProjectRoot
)

$ErrorActionPreference = 'Stop'
if (-not $ProjectRoot) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Pinned Python environment unavailable at $python"
}

$logDir = Join-Path $projectRoot 'runs/raw/cpu-gptq-completion-v1/launcher'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$runId = [Guid]::NewGuid().ToString('N').Substring(0, 8)
$logFile = Join-Path $logDir "$stamp-$runId.log"
$mode = if ($PreflightOnly) { 'preflight' } else { 'run' }
$previousPythonPath = $env:PYTHONPATH

Push-Location -LiteralPath $projectRoot
try {
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    "Launcher log $logFile" | Tee-Object -FilePath $logFile
    & $python -B -u -m phasecert.cpu_gptq_completion $mode 2>&1 | Tee-Object -FilePath $logFile -Append
    $result = $LASTEXITCODE
    if (-not $PreflightOnly -and $result -eq 0) {
        & $python -B -u -m phasecert.cpu_gptq_completion report 2>&1 | Tee-Object -FilePath $logFile -Append
        $result = $LASTEXITCODE
    }
    "Launcher exit code $result" | Tee-Object -FilePath $logFile -Append
    exit $result
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
