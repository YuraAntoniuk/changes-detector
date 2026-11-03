@echo off
rem Zone analysis (evaluation only, no training): activity inside change zones
rem vs. unchanged zones, and operations per tile by share of changed pixels.
rem Results: results\<run>\spike_zones_test.json, results\spike_zones_layers.csv,
rem results\spike_zones_tiles.csv
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe

for %%R in (E6_snn_ilif_D4 E6_snn_ilif_D4_seed1 E7_snn_ilif_D2 E1_baseline_es) do (
    echo.
    echo ===== %%R =====
    %PY% spike_zones.py --checkpoint checkpoints\%%R\best.pt --split test --num-workers 0
    if errorlevel 1 goto failed
)

echo.
echo DONE. Results are in results\spike_zones_layers.csv and results\spike_zones_tiles.csv
pause
exit /b 0

:failed
echo.
echo FAILED - see the error above.
pause
exit /b 1
