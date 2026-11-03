@echo off
rem Event density of LEVIR-CD (no model, no training): share of pixels with
rem events / inside the gated mask and share of true changes the mask covers,
rem for several thresholds and mask dilations. A few minutes.
rem Results: results\event_density_val.csv, results\event_density_train.csv
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
%PY% event_density.py --split val
if errorlevel 1 goto failed
%PY% event_density.py --split train
if errorlevel 1 goto failed
echo.
echo DONE.
pause
exit /b 0
:failed
echo FAILED - see the error above.
pause
exit /b 1
