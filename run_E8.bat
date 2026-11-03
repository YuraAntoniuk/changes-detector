@echo off
rem E8: as E6 but D=1 (binary spikes, I-LIF with one level), direct coding, T=1
rem Early stopping, max 100 epochs; then test (3 seeds) and train evaluation.
rem Results: results\E8_snn_ilif_D1\ and results\summary.csv
rem Running it again after it finished only re-evaluates (training is skipped).
cd /d "%~dp0"
rem use the venv interpreter directly: activate.bat keeps the old path if the folder is moved
set PY=.venv\Scripts\python.exe
set RUN=E8_snn_ilif_D1

if exist checkpoints\%RUN%\last.pt (
    echo Resuming %RUN%...
    %PY% train.py --resume checkpoints\%RUN%\last.pt --num-workers 0
) else (
    %PY% train.py --model snn --encoding direct --time-steps 1 --neuron ilif --levels 1 --run-name %RUN% --num-workers 0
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
