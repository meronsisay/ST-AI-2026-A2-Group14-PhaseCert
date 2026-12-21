@echo off
setlocal
set "PHASECERT_LAUNCHER_PATH=%~dp0run_cpu_gptq_completion.ps1"
set "PHASECERT_LAUNCHER_ROOT=%~dp0.."
set "PHASECERT_LAUNCHER_MODE=%~1"
powershell.exe -NoLogo -NoProfile -Command "$source = Get-Content -LiteralPath $env:PHASECERT_LAUNCHER_PATH -Raw; & ([ScriptBlock]::Create($source)) -ProjectRoot $env:PHASECERT_LAUNCHER_ROOT -PreflightOnly:($env:PHASECERT_LAUNCHER_MODE -eq '-PreflightOnly'); exit $LASTEXITCODE"
exit /b %errorlevel%
