@echo off
setlocal
cd /d "%~dp0"
set LOG=online_load.log
echo Load MonsoonAudit into an ONLINE database > %LOG%
echo.
echo This copies the results from this laptop into a hosted PostgreSQL (with PostGIS).
echo Use the connection details from the database site (host, user, database, password).
echo.
set /p EL_DB_HOST=Host (for example ep-xxxx.neon.tech): 
set /p EL_DB_USER=User: 
set /p EL_DB_NAME=Database name: 
set /p EL_DB_PASSWORD=Password: 
set EL_DB_PORT=5432
set EL_DB_SSLMODE=require

echo.
echo [1/3] Python environment ...
if not exist .venv_db\Scripts\python.exe python -m venv .venv_db >> %LOG% 2>&1
if errorlevel 1 goto fail
.venv_db\Scripts\python.exe -m pip install -q psycopg2-binary streamlit folium streamlit-folium branca pandas numpy scipy matplotlib pyyaml >> %LOG% 2>&1
if errorlevel 1 goto fail

echo [2/3] Loading the data (a few minutes; it is slower over the internet) ...
.venv_db\Scripts\python.exe db\load.py --schema --p1 data\p1 --alias data\district_crosswalk.csv --claims ..\person4_agents\data\processed --run ka_normal ..\person4_agents\runs\ka_normal --run ka_planted ..\person4_agents\runs\ka_planted --run ka_noverifier ..\person4_agents\runs\ka_noverifier --eval ..\person4_agents\runs\30sep --keys ..\p5_scoring\p3_keys >> %LOG% 2>&1
if errorlevel 1 goto fail
if exist ..\p5_scoring\karnataka_labels_scored\system_scores.csv .venv_db\Scripts\python.exe db\load.py --karnataka-labels ..\p5_scoring\karnataka_labels_scored >> %LOG% 2>&1
if errorlevel 1 goto fail
if exist ..\p5_scoring\phase3_results\phase3_system_scores.csv .venv_db\Scripts\python.exe db\load.py --phase3 ..\p5_scoring\phase3_results >> %LOG% 2>&1
if errorlevel 1 goto fail
if exist ..\p2_compatibility\claim_level_results.csv .venv_db\Scripts\python.exe db\load.py --p2-windows ..\p2_compatibility >> %LOG% 2>&1
if errorlevel 1 goto fail

echo [3/3] Checking the dashboard queries (read-only) ...
.venv_db\Scripts\python.exe scripts\check_dashboard_queries.py >> %LOG% 2>&1
echo.
echo Finished. Open online_load.log and look at the last lines, or tell Claude: check online_load.log
goto end

:fail
echo.
echo Something failed. Details are in online_load.log in this folder.
echo Tell Claude: check online_load.log
:end
pause
