@echo off
setlocal

set MODEL=improved

for %%T in (short long) do (
  for %%A in (without_wavelet without_seasonal_prior without_trend) do (
    echo.
    echo ==== Running ablation %%T %%A ====
    python train.py --config configs/ablation_%%T_%%A.yaml --model %MODEL% --rebuild-windows
    if errorlevel 1 exit /b 1
  )
)

endlocal
