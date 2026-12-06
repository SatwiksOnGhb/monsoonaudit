@echo off
setlocal
cd /d "%~dp0"
set LOG=db_setup.log
echo MonsoonAudit database setup > %LOG%
echo.
echo Docker Desktop must be running before you continue.
echo.
echo Choose a NEW database password: letters and digits only, no spaces or symbols.
echo It is used only on this laptop. Use the same one every time you run this file.
set /p EL_DB_PASSWORD=Password: 
set EL_DB_HOST=localhost
set EL_DB_PORT=5432
set EL_DB_NAME=EL
set EL_DB_USER=postgres

echo.
echo [1/5] Starting PostgreSQL + PostGIS (the first time it downloads the image) ...
docker compose up -d >> %LOG% 2>&1
if errorlevel 1 goto fail

echo [2/5] Waiting for the database ...
set /a tries=0
:wait
docker compose exec -T db pg_isready -h 127.0.0.1 -U postgres -d EL >nul 2>&1
if not errorlevel 1 goto ready
set /a tries+=1
if %tries% GEQ 60 goto fail
timeout /t 3 /nobreak >nul
goto wait
:ready

echo [3/5] Setting up a separate Python environment (the Karnataka run is not touched) ...
if not exist .venv_db\Scripts\python.exe python -m venv .venv_db >> %LOG% 2>&1
if errorlevel 1 goto fail
.venv_db\Scripts\python.exe -m pip install -q psycopg2-binary streamlit folium streamlit-folium branca pandas numpy scipy matplotlib pyyaml >> %LOG% 2>&1
if errorlevel 1 goto fail

echo [4/5] Loading the data (a few minutes) ...
.venv_db\Scripts\python.exe db\load.py --schema --p1 data\p1 --alias data\district_crosswalk.csv --claims ..\person4_agents\data\processed --run ka_normal ..\person4_agents\runs\ka_normal --run ka_planted ..\person4_agents\runs\ka_planted --run ka_noverifier ..\person4_agents\runs\ka_noverifier --eval ..\person4_agents\runs\30sep --keys ..\p5_scoring\p3_keys >> %LOG% 2>&1
if errorlevel 1 goto fail
if exist ..\p5_scoring\karnataka_labels_scored\system_scores.csv .venv_db\Scripts\python.exe db\load.py --karnataka-labels ..\p5_scoring\karnataka_labels_scored >> %LOG% 2>&1
if errorlevel 1 goto fail
if exist ..\p5_scoring\phase3_results\phase3_system_scores.csv .venv_db\Scripts\python.exe db\load.py --phase3 ..\p5_scoring\phase3_results >> %LOG% 2>&1
if errorlevel 1 goto fail
if exist ..\p2_compatibility\claim_level_results.csv .venv_db\Scripts\python.exe db\load.py --p2-windows ..\p2_compatibility >> %LOG% 2>&1
if errorlevel 1 goto fail

echo Checking the dashboard queries (read-only) ...
.venv_db\Scripts\python.exe scripts\check_dashboard_queries.py >> %LOG% 2>&1
echo (the result is at the end of db_setup.log)

echo [5/5] Starting the dashboard. Your browser opens; close this window to stop it.
.venv_db\Scripts\streamlit.exe run dashboard\app.py
goto end

:fail
echo.
echo Something failed. Details are in db_setup.log in this folder.
echo Tell Claude: check db_setup.log
pause
:end
