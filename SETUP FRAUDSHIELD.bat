@echo off
setlocal
title FraudShield Setup
cd /d "%~dp0" || goto failed
for %%F in (requirements.txt backend\main.py backend\database.py frontend\package.json frontend\package-lock.json models\fraud_model.pkl) do (
    if not exist "%%F" (
        echo Missing project file: %%F
        goto failed
    )
)
echo Checking Python 3.14.3 and Node.js 22...
set "PYTHON_EXE="
call :find_python
if not defined PYTHON_EXE (
    echo Python 3.14.3 x64 is missing. Attempting installation with winget...
    where winget >nul 2>&1 || goto manual
    winget install --id Python.Python.3.14 --exact --version 3.14.3 --source winget --accept-package-agreements --accept-source-agreements || goto manual
    call :refresh_path
    call :find_python
    if not defined PYTHON_EXE goto manual
)
node -e "process.exit(process.versions.node.split('.')[0] === '22' && process.arch === 'x64' ? 0 : 1)" >nul 2>&1
if errorlevel 1 (
    echo Node.js 22 x64 is missing or not selected. Attempting installation...
    where winget >nul 2>&1 || goto manual
    winget install --id OpenJS.NodeJS.22 --exact --source winget --accept-package-agreements --accept-source-agreements || goto manual
    call :refresh_path
)
node -e "process.exit(process.versions.node.split('.')[0] === '22' && process.arch === 'x64' ? 0 : 1)" || goto manual
call npm --version || goto manual
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys,struct;sys.exit(not(sys.version_info[:3]==(3,14,3) and struct.calcsize('P')==8))" || goto badvenv
) else (
    "%PYTHON_EXE%" -m venv .venv || goto failed
)
echo Installing Python dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
".venv\Scripts\python.exe" -m pip check || goto failed
".venv\Scripts\python.exe" -c "import fastapi,uvicorn,pydantic,numpy,pandas,scipy,openpyxl,sklearn,xgboost,joblib,shap,matplotlib,tzdata,sqlite3; from backend.main import app" || goto failed
pushd frontend || goto failed
call npm ci
if errorlevel 1 (popd & goto failed)
call npm run build
if errorlevel 1 (popd & goto failed)
popd
echo Setup complete. Run START FRAUDSHIELD.bat.
pause
exit /b 0
:find_python
for /f "delims=" %%P in ('py -3.14 -c "import sys; print(sys.executable)" 2^>nul') do call :check_python "%%P"
for /f "delims=" %%P in ('where python 2^>nul') do call :check_python "%%P"
if exist "%LocalAppData%\Programs\Python\Python314\python.exe" call :check_python "%LocalAppData%\Programs\Python\Python314\python.exe"
exit /b 0
:check_python
if defined PYTHON_EXE exit /b 0
%1 -c "import sys,struct;sys.exit(not(sys.version_info[:3]==(3,14,3) and struct.calcsize('P')==8))" >nul 2>&1
if not errorlevel 1 set "PYTHON_EXE=%~1"
exit /b 0
:refresh_path
for /f "delims=" %%P in ('powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User')"') do set "PATH=%%P"
exit /b 0
:badvenv
echo Existing .venv is incompatible. Rename or remove it, then rerun setup.
goto failed
:manual
echo Install Python 3.14.3 x64 and Node.js 22 x64 from python.org and nodejs.org.
echo Ensure they are on PATH, then reopen this script.
:failed
echo Setup failed. Review the error above.
pause
exit /b 1
