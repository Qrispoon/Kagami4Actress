@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0"
set "PYW=.venv\pythonw.exe"
set "PY=.venv\python.exe"
set "APP=app\desktop_qt.py"

if /i "%~1"=="--legacy" goto :legacy
if /i "%~1"=="--console" goto :console
goto :launch

:legacy
set "APP=app\desktop_tool.py"
shift
if /i "%~1"=="--console" goto :console
goto :launch_shifted

:launch
if not exist "%APP%" goto :missing_app
if exist "%PYW%" (
    start "" "%PYW%" "%APP%" %*
    popd
    exit /b 0
)
if exist "%PY%" (
    "%PY%" "%APP%" %*
    set "EC=%ERRORLEVEL%"
    popd
    exit /b %EC%
)
goto :missing_py

:launch_shifted
if not exist "%APP%" goto :missing_app
if exist "%PYW%" (
    start "" "%PYW%" "%APP%" %1 %2 %3 %4 %5 %6 %7 %8 %9
    popd
    exit /b 0
)
if exist "%PY%" (
    "%PY%" "%APP%" %1 %2 %3 %4 %5 %6 %7 %8 %9
    set "EC=%ERRORLEVEL%"
    popd
    exit /b %EC%
)
goto :missing_py

:console
if not exist "%APP%" goto :missing_app
if not exist "%PY%" goto :missing_py
shift
"%PY%" "%APP%" %1 %2 %3 %4 %5 %6 %7 %8 %9
set "EC=%ERRORLEVEL%"
popd
exit /b %EC%

:missing_app
echo [ERROR] Missing entry script: %APP%
pause
popd
exit /b 1

:missing_py
echo [ERROR] Missing .venv\pythonw.exe or .venv\python.exe
pause
popd
exit /b 1
