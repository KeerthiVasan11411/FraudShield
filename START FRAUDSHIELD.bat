@echo off
setlocal
title FraudShield Launcher
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Please run SETUP FRAUDSHIELD.bat first.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo Frontend dependencies are missing.
    echo Please run SETUP FRAUDSHIELD.bat first.
    pause
    exit /b 1
)

node -e "process.exit(process.versions.node.split('.')[0] === '22' && process.arch === 'x64' ? 0 : 1)" || goto failed
call npm --version || goto failed
".venv\Scripts\python.exe" -c "import sys,struct;sys.exit(not(sys.version_info[:3]==(3,14,3) and struct.calcsize('P')==8))" || goto failed
".venv\Scripts\python.exe" -c "import socket,sys; sockets=[]; exec('for port in (8000,5173):\n s=socket.socket(); sockets.append(s); s.bind((\'127.0.0.1\',port))')" || goto ports
set "FRAUDSHIELD_AUTO_DRIFT=1"

echo Starting FraudShield Backend...
start "FraudShield Backend" cmd /k .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo Starting FraudShield Frontend...
start "FraudShield Frontend" /D "%~dp0frontend" cmd /k npm run dev -- --strictPort

echo Waiting for application startup...
powershell -NoProfile -Command "$ready=$false; for($i=0;$i -lt 60;$i++){try{$a=Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health -TimeoutSec 2; $b=Invoke-WebRequest -UseBasicParsing http://127.0.0.1:5173 -TimeoutSec 2; if($a.StatusCode -eq 200 -and $b.StatusCode -eq 200){$ready=$true;break}}catch{}; Start-Sleep -Seconds 1}; if(-not $ready){exit 1}"

if errorlevel 1 (
    echo Startup failed. Check the backend and frontend windows.
    pause
    exit /b 1
)

start "" "http://127.0.0.1:5173"
exit /b 0

:ports
echo Port 8000 or 5173 is unavailable. Stop existing servers and retry.
pause
exit /b 1
:failed
echo Runtime check failed. Run SETUP FRAUDSHIELD.bat first.
pause
exit /b 1
