@echo off
setlocal
cd /d "%~dp0" || goto failed
echo Starting JARVIS...
if exist "%LOCALAPPDATA%\JarvisSpeech2\voice-runtime-v2\Scripts\python.exe" (
    "%LOCALAPPDATA%\JarvisSpeech2\voice-runtime-v2\Scripts\python.exe" "jarvis_restored.py"
    goto done
)
if exist "%LOCALAPPDATA%\JarvisSpeech2\runtime\Scripts\python.exe" (
    "%LOCALAPPDATA%\JarvisSpeech2\runtime\Scripts\python.exe" "jarvis_restored.py"
    goto done
)
py -3 -V >nul 2>&1
if not errorlevel 1 (
    py -3 "jarvis_restored.py"
    goto done
)
python "jarvis_restored.py"
:done
if errorlevel 1 goto failed
exit /b 0
:failed
echo JARVIS could not start. Check the message above and make sure Python is installed.
pause
exit /b 1
