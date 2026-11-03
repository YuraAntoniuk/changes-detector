@echo off
rem E9: fully spiking E6 - integer input spikes floor(4x+u) (shared noise) instead
rem of raw pixels, so the first layer also does accumulates only (no MACs anywhere).
rem I-LIF D=4, T=1. Early stopping, max 100 epochs; then test (3 seeds) and train.
rem Results: results\E9_snn_ilif_D4_multilevel\ and results\summary.csv
rem Running it again after it finished only re-evaluates (training is skipped).
cd /d "%~dp0"
rem use the venv interpreter directly: activate.bat keeps the old path if the folder is moved
set PY=.venv\Scripts\python.exe
set RUN=E9_snn_ilif_D4_multilevel

if exist checkpoints\%RUN%\last.pt (
    echo Resuming %RUN%...
    %PY% train.py --resume checkpoints\%RUN%\last.pt --num-workers 0
) else (
    %PY% train.py --model snn --encoding multilevel --input-levels 4 --time-steps 1 --neuron ilif --levels 4 --run-name %RUN% --num-workers 0
)
if errorlevel 1 goto failed

%PY% evaluate.py --checkpoint checkpoints\%RUN%\best.pt --split test --seeds 0 1 2 --num-workers 0
if errorlevel 1 goto failed
%PY% evaluate.py --checkpoint checkpoints\%RUN%\best.pt --split train --num-workers 0
if errorlevel 1 goto failed

echo.
echo DONE. Results are in results\%RUN%\
pause
exit /b 0

:failed
echo.
echo FAILED - see the error above.
pause
exit /b 1
