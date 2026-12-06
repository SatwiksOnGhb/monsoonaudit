@echo off
setlocal
cd /d "%~dp0"
title Phase 3 runs - do not close
echo Started %date% %time% >> run_phase3.log
echo OLLAMA_CONTEXT_LENGTH=%OLLAMA_CONTEXT_LENGTH% >> run_phase3.log
echo The Phase 3 runs are going (about 4 to 5 hours). Do not close this window. Keep the laptop plugged in.
echo Progress is written to run_phase3.log. If it stops, double-click this file again: it continues.
set PYTHONUNBUFFERED=1
python -c "import pandas, numpy, scipy, yaml, openai, pydantic, requests" >> run_phase3.log 2>&1
if errorlevel 1 python -m pip install -r requirements.txt >> run_phase3.log 2>&1
python -m p4_eval.run_phase3 >> run_phase3.log 2>&1
echo Ended with code %errorlevel% at %date% %time% >> run_phase3.log
echo The runs have ended. Go back to Claude.
pause
