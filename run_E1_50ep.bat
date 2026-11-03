@echo off
rem E1: FC-Siam-diff, 50 epochs, then test (3 seeds) and train evaluation.
rem Results: results\E1_baseline_50ep\ and results\summary.csv
cd /d "%~dp0"
call .venv\Scripts\activate.bat

if exist checkpoints\E1_baseline_50ep\last.pt (
    echo Resuming interrupted run...
    python train.py --resume checkpoints\E1_baseline_50ep\last.pt --num-workers 0
) else (
    python train.py --model baseline --epochs 50 --run-name E1_baseline_50ep --num-workers 0
)
if errorlevel 1 goto failed

python evaluate.py --checkpoint checkpoints\E1_baseline_50ep\best.pt --split test --seeds 0 1 2 --num-workers 0
if errorlevel 1 goto failed
python evaluate.py --checkpoint checkpoints\E1_baseline_50ep\best.pt --split train --num-workers 0
if errorlevel 1 goto failed

echo.
echo DONE. Results are in results\E1_baseline_50ep\
pause
exit /b 0

:failed
echo.
echo FAILED - see the error above.
pause
exit /b 1
