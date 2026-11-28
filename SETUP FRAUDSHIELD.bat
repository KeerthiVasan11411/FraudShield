@echo off
setlocal
title FraudShield Setup
cd /d "%~dp0"

echo Checking prerequisites...
python --version || goto failed
node --version || goto failed
call npm --version || goto failed

python -c "import sys; sys.exit(sys.version_info[:3] != (3,14,3))"
if errorlevel 1 (
    echo Please install Python 3.14.3.
    goto failed
)

echo Creating Python virtual environment...
python -m venv .venv || goto failed

echo Installing Python dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
".venv\Scripts\python.exe" -m pip check || goto failed

echo Installing frontend dependencies...
pushd frontend
call npm ci
if errorlevel 1 (
    popd
    goto failed
)
call npm run build
if errorlevel 1 (
    popd
    goto failed
)
popd

echo.
echo FraudShield setup completed successfully.
echo Run START FRAUDSHIELD.bat to launch the application.
pause
exit /b 0

:failed
echo.
echo Setup failed. Review the error above.
pause
exit /b 1
