@echo off
setlocal
set PYTHONUNBUFFERED=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8

REM Run all LSTM and Transformer workflows.
cd /d "%~dp0.."

call scripts\run_lstm.bat
if errorlevel 1 goto :error

call scripts\run_transformer.bat
if errorlevel 1 goto :error

call scripts\run_improved.bat
if errorlevel 1 goto :error

echo [All] finished
exit /b 0

:error
echo [All] failed
exit /b 1
