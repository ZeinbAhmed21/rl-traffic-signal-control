@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo  Intelligent Adaptive Traffic Signal Control
echo  One-command start for Windows
echo ============================================================
echo.

rem ---------------------------------------------------------------- 1. Python
echo [1/4] Looking for Python 3.10-3.13 ...
set "PY_CMD="
where py >nul 2>nul
if not errorlevel 1 set "PY_CMD=py -3"
if not defined PY_CMD (
  where python >nul 2>nul
  if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
  echo.
  echo [ERROR] No Python was found on PATH.
  echo         Install 64-bit Python 3.10-3.13 from
  echo         https://www.python.org/downloads/windows/
  echo         and tick "Add python.exe to PATH" in the installer,
  echo         then run start.cmd again.
  echo.
  pause
  exit /b 1
)
%PY_CMD% -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"
if errorlevel 1 (
  echo.
  echo [ERROR] The Python found on PATH is outside the supported range.
  echo         This project needs 64-bit Python 3.10-3.13; the pinned
  echo         SUMO and PyTorch wheels are not built for other versions.
  echo         Found:
  %PY_CMD% --version
  echo         Install a supported version from python.org and run start.cmd again.
  echo.
  pause
  exit /b 1
)
%PY_CMD% --version

rem ------------------------------------------------------------- 2. venv
if exist ".venv\Scripts\python.exe" (
  echo [2/4] Using the existing virtual environment in .venv
) else (
  echo [2/4] Creating the virtual environment in .venv ...
  %PY_CMD% -m venv .venv
  if errorlevel 1 (
    echo.
    echo [ERROR] Could not create .venv.
    echo         Check that you have write permission in this folder, and that
    echo         the Python install includes the venv module ^(the python.org
    echo         installer does^). Delete .venv if it exists and is broken,
    echo         then run start.cmd again.
    echo.
    pause
    exit /b 1
  )
)
set "VPY=.venv\Scripts\python.exe"
if not exist "%VPY%" (
  echo.
  echo [ERROR] .venv\Scripts\python.exe is missing after setup.
  echo         Delete the .venv folder and run start.cmd again.
  echo.
  pause
  exit /b 1
)

rem -------------------------------------------------- 3. dependencies
echo [3/4] Installing the dependencies in requirements.txt ...
"%VPY%" -m pip install --upgrade pip --quiet --disable-pip-version-check
"%VPY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 (
  echo.
  echo [ERROR] Installing requirements.txt failed.
  echo         The pinned set is: SUMO 1.29, TraCI, PyTorch, NumPy, matplotlib.
  echo         Common causes: no internet, a proxy, or a Python version outside
  echo         3.10-3.13. Fix the message above and run start.cmd again.
  echo.
  pause
  exit /b 1
)

rem -------------------------------------------- 4. environment check
echo [4/4] Checking the environment, the network and the signal programs ...
"%VPY%" scripts\check_environment.py
if errorlevel 1 (
  echo.
  echo [ERROR] The environment check failed, so the project was not started.
  echo         The line above says which check failed. The usual cause is SUMO:
  echo         the pinned wheel eclipse-sumo supplies the simulator, so if it is
  echo         missing, reinstall it with
  echo             .venv\Scripts\python.exe -m pip install eclipse-sumo==1.29.0
  echo         The check also needs the committed files in net\ and rltsc\;
  echo         if one is missing, re-copy the project folder.
  echo.
  pause
  exit /b 1
)

rem --------------------------------------------------- 5. start the project
if /i "%~1"=="full" goto :full
if /i "%~1"=="--full" goto :full

echo.
echo Building the interactive replay page and opening it in your browser ...
"%VPY%" gui\build_page.py
if errorlevel 1 (
  echo.
  echo [ERROR] Building gui\index.html failed. The page is generated from
  echo         gui\data.json; if that file is missing, the project folder is
  echo         incomplete.
  echo.
  pause
  exit /b 1
)
start "Replay server" /min "%VPY%" -m http.server 8000 --directory gui
timeout /t 3 /nobreak >nul
start "" http://localhost:8000/index.html
echo.
echo The replay page is open at http://localhost:8000/index.html
echo It runs in the minimised "Replay server" window; close that window to stop it.
echo.
echo For the full pipeline ^(checks, five-seed comparison, both explanations,
echo the ablation and the rebuilt report^), run:  start.cmd full
echo.
pause
exit /b 0

:full
echo.
echo Running the whole pipeline ^(this takes a while: training and evaluation^) ...
"%VPY%" scripts\reproduce.py --quick --skip-network
if errorlevel 1 (
  echo.
  echo [ERROR] The pipeline stopped at the stage named above. Nothing later in
  echo         the chain ran, so no results are half-written. Fix that stage and
  echo         run start.cmd full again.
  echo.
  pause
  exit /b 1
)
echo.
echo Done. The report is at docs\final-report.md ^(and .pdf when Pandoc and
echo wkhtmltopdf are installed^).
pause
exit /b 0
