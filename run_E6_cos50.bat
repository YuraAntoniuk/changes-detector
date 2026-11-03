@echo off
rem E6_cos50: E6 (I-LIF D=4, direct, T=1) with the cosine schedule, fixed 50 epochs,
rem the same protocol as E1_baseline_50ep (F1 0.801) - pair for the sensitivity check.
rem Results: results\E6_snn_ilif_D4_cos50\ and results\summary.csv
rem Running it again after it finished only re-evaluates (training is skipped).
cd /d "%~dp0"
rem use the venv interpreter directly: activate.bat keeps the old path if the folder is moved
set PY=.venv\Scripts\python.exe
set RUN=E6_snn_ilif_D4_cos50

if exist checkpoints\%RUN%\last.pt (
    echo Resuming %RUN%...
    %PY% train.py --resume checkpoints\%RUN%\last.pt --num-workers 0
) else (
    %PY% train.py --model snn --encoding direct --time-steps 1 --neuron ilif --levels 4 --scheduler cosine --epochs 50 --run-name %RUN% --num-workers 0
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
