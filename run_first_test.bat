@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :error

    echo [2/3] Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 goto :error

    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

echo [3/3] Analyzing input\report.png...
".venv\Scripts\python.exe" main.py --keep-debug
echo.
pause
exit /b 0

:error
echo.
echo Installation or execution failed.
pause
exit /b 1
