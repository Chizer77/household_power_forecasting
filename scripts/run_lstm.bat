@echo off
setlocal
set PYTHONUNBUFFERED=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8

REM Run from the project root so configs and data paths resolve correctly.
cd /d "%~dp0.."

echo [LSTM] build and train short horizon
python train.py --model lstm --config configs\lstm_short.yaml --rebuild-windows
if errorlevel 1 goto :error

echo [LSTM] build and train long horizon
python train.py --model lstm --config configs\lstm_long.yaml --rebuild-windows
if errorlevel 1 goto :error

echo [LSTM] finished
exit /b 0

:error
echo [LSTM] failed
exit /b 1
