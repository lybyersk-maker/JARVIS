"""Build the one-file Windows installer from the private kit. Never publish the output."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HEADER = r"""@echo off
setlocal DisableDelayedExpansion
echo Setting up JARVIS...
if exist "%LOCALAPPDATA%\JarvisSpeech2\runtime\Scripts\python.exe" goto runtime
py -3 -V >nul 2>&1
if not errorlevel 1 goto launcher
python -V >nul 2>&1
if errorlevel 1 goto missing
python -I "%~f0"
goto done
:runtime
"%LOCALAPPDATA%\JarvisSpeech2\runtime\Scripts\python.exe" -I "%~f0"
goto done
:launcher
py -3 -I "%~f0"
:done
if not errorlevel 1 exit /b 0
echo Setup failed. Please keep the error above for troubleshooting.
pause
exit /b 1
:missing
echo Python was not found. Install Python 3.11 for Windows and run this file again.
pause
exit /b 1
"""

def build():
    source = Path(__file__).resolve().parent
    target = Path.cwd() / "JARVIS_Voice_2.cmd"
    entry = (source / "install.py").read_text(encoding="utf-8")
    entry = entry.replace("source = Path(__file__).resolve().parent",
                          "from zipfile import Path as ArchivePath\n    source = ArchivePath(sys.argv[0])")
    if "source = ArchivePath" not in entry:
        raise RuntimeError("Check installer entry point")
    entry = entry.replace("Extract the ZIP again.", "Download the installer again.")
    with target.open("xb") as output:
        output.write(HEADER.replace("\n", "\r\n").encode("ascii"))
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            archive.writestr("__main__.py", entry)
            for name in ("jarvis_restored.py", "reference_voice.py", "voice_runtime.py", "british.py", "local_routes.json", "jarvis_reference.wav", "Start_JARVIS.cmd"):
                archive.write(source / name, name)

if __name__ == "__main__":
    build()
