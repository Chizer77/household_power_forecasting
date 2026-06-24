@echo off
setlocal
set PYTHONUNBUFFERED=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8

REM Run from the project root so configs and data paths resolve correctly.
cd /d "%~dp0.."

echo [Transformer] build and train short horizon
python train.py --model transformer --config configs\transformer_short.yaml --rebuild-windows
if errorlevel 1 goto :error

echo [Transformer] build and train long horizon
python train.py --model transformer --config configs\transformer_long.yaml --rebuild-windows
if errorlevel 1 goto :error

echo [Transformer] finished
exit /b 0

:error
echo [Transformer] failed
exit /b 1
