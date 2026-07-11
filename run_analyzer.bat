@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating Python environment...
  py -3 -m venv .venv || goto :error
)

echo [2/3] Installing/updating dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error

echo [3/3] Analyzing all images in input\...
.venv\Scripts\python.exe main.py --keep-debug
set EXITCODE=%ERRORLEVEL%

echo.
pause
exit /b %EXITCODE%

:error
echo.
echo Installation or execution failed.
pause
exit /b 1
