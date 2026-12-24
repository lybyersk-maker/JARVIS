@echo off
setlocal
cd /d "%~dp0" || goto failed
echo Setting up JARVIS shortcuts...
if not exist "JARVIS\install.py" goto missing
if exist "%LOCALAPPDATA%\JarvisSpeech2\runtime\Scripts\python.exe" (
    "%LOCALAPPDATA%\JarvisSpeech2\runtime\Scripts\python.exe" -I "JARVIS\install.py"
    goto done
)
py -3 -V >nul 2>&1
if not errorlevel 1 (
    py -3 -I "JARVIS\install.py"
    goto done
)
python -I "JARVIS\install.py"
:done
if errorlevel 1 goto failed
exit /b 0
:missing
echo Extract the entire ZIP before running Install_JARVIS.cmd.
:failed
echo Setup could not finish. Check the message above and make sure Python is installed.
pause
exit /b 1
