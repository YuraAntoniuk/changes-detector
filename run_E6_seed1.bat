@echo off
rem E6_seed1: E6 repeated with training seed 1 - run-to-run spread of the proposed method
rem Trained to convergence (early stopping, max 100 epochs), then evaluated on
rem test (3 seeds) and train. Results: results\E3_ann_twin_g4\ and results\summary.csv
rem Running it again after it finished only re-evaluates (training is skipped).
rem If CUDA runs out of memory, add --use-checkpointing to the train line.
cd /d "%~dp0"
rem use the venv interpreter directly: activate.bat keeps the old path if the folder is moved
set PY=.venv\Scripts\python.exe
set RUN=E6_snn_ilif_D4_seed1

if exist checkpoints\%RUN%\last.pt (
    echo Resuming %RUN%...
    %PY% train.py --resume checkpoints\%RUN%\last.pt --num-workers 0
) else (
    %PY% train.py --model snn --encoding direct --time-steps 1 --neuron ilif --levels 4 --seed 1 --run-name %RUN% --num-workers 0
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
