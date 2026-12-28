@echo off
setlocal
cd /d "%~dp0"
title Asilo - Rithmomachia

set "PORT=8765"
set "URL=http://127.0.0.1:%PORT%"

REM Pick Python interpreter
where python >nul 2>&1
if %errorlevel%==0 (
    set "PY=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "PY=py -3"
    ) else (
        echo Python 3 was not found on PATH. Please install Python 3.11+ and retry.
        pause
        exit /b 1
    )
)

REM Build C++ engine once if missing (optional; GUI also runs without it)
if not exist "engine\bin\asilo.exe" (
    echo Building Asilo C++20/NNUE engine for live eval bar...
    powershell -ExecutionPolicy Bypass -File "engine\build.ps1" -Config Release
    if %errorlevel% neq 0 (
        echo Warning: Asilo build failed. Starting GUI without live eval bar.
    )
)

REM Check if port 8765 is already serving
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri '%URL%/api/state' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
if %errorlevel%==0 (
    echo Asilo is already running at %URL%. Opening window...
    goto :open_browser
)

REM Start local server in this console after launching browser in background
echo Starting Asilo (Rithmomachia) at %URL% ...
echo Close this window or press Ctrl+C to stop the server.
echo.

start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri '%URL%/api/state' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { break } } catch { Start-Sleep -Milliseconds 150 } }; $edge = @((Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe'), (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe')) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1; if ($edge) { Start-Process $edge -ArgumentList '--app=%URL%' } else { Start-Process '%URL%' }"

%PY% "game\server.py"
echo.
echo Server stopped.
pause
exit /b 0

:open_browser
powershell -NoProfile -Command "$edge = @((Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe'), (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe')) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1; if ($edge) { Start-Process $edge -ArgumentList '--app=%URL%' } else { Start-Process '%URL%' }"
exit /b 0
