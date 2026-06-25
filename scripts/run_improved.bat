@echo off
setlocal
set PYTHONUNBUFFERED=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8

REM Run from the project root so configs and data paths resolve correctly.
cd /d "%~dp0.."

echo [Improved] build and train short horizon
python train.py --model improved --config configs\improved_short.yaml --rebuild-windows
if errorlevel 1 goto :error

echo [Improved] build and train long horizon
python train.py --model improved --config configs\improved_long.yaml --rebuild-windows
if errorlevel 1 goto :error

echo [Improved] finished
exit /b 0

:error
echo [Improved] failed
exit /b 1
