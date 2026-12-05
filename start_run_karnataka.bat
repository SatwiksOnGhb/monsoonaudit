@echo off
setlocal
cd /d "%~dp0"
title Karnataka agent runs - do not close
echo Started %date% %time% >> run_karnataka.log
echo OLLAMA_CONTEXT_LENGTH=%OLLAMA_CONTEXT_LENGTH% >> run_karnataka.log
echo The Karnataka runs are going (normal, planted, no verifier). Do not close this window.
echo Progress is written to run_karnataka.log
set PYTHONUNBUFFERED=1
python -c "import pandas, numpy, scipy, yaml, openai, pydantic, requests" >> run_karnataka.log 2>&1
if errorlevel 1 python -m pip install -r requirements.txt >> run_karnataka.log 2>&1
python -m p4_eval.run_karnataka >> run_karnataka.log 2>&1
echo Ended with code %errorlevel% at %date% %time% >> run_karnataka.log
echo The runs have ended. Go back to Claude.
pause
