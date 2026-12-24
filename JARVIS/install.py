"""Install the private Windows build and launch it for the current user."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

FILES = ("jarvis_restored.py", "reference_voice.py", "voice_runtime.py", "british.py", "Start_JARVIS.cmd")
LINKS = r"""
$ErrorActionPreference = 'Stop'
$ws = New-Object -ComObject WScript.Shell
foreach ($folder in @('Desktop','Programs')) {
    $dir = [Environment]::GetFolderPath([Environment+SpecialFolder]$folder)
    if (!$dir) { throw "No Windows folder for $folder" }
    for ($i = 1; $i -le 100; $i++) {
        $name = if ($i -eq 1) { 'JARVIS Voice 2' } else { "JARVIS Voice 2 ($i)" }
        $path = Join-Path $dir ($name + '.lnk')
        $link = $ws.CreateShortcut($path)
        if (Test-Path -LiteralPath $path) {
            if ($link.TargetPath -ne $env:JARVIS_TARGET) { continue }
        }
        $link.TargetPath = $env:JARVIS_TARGET
        $link.WorkingDirectory = Split-Path -Parent $env:JARVIS_TARGET
        $link.Description = 'Start JARVIS voice assistant'
        $link.WindowStyle = 7
        $link.Save()
        if (!(Test-Path -LiteralPath $path)) { throw "Failed to create $path" }
        Write-Host "Ready - $path"
        break
    }
    if ($i -gt 100) { throw "Shortcut names in use in $dir" }
}
"""


def install(source, root):
    data = {name: (source / name).read_bytes() for name in FILES}
    for name in ("local_routes.json", "jarvis_reference.wav"):
        if (source / name).is_file():
            data[name] = (source / name).read_bytes()
    if "jarvis_reference.wav" in data and hashlib.sha256(data["jarvis_reference.wav"]).hexdigest() != "ea8d023372e67b044007a59bd2f424c2230af6d8cabdb465349ec86e231406d7":
        raise ValueError("Invalid optional reference recording.")
    root.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256(b"".join(data.values())).hexdigest()[:12]
    folder = root / version
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / "app"
            staged.mkdir()
            for name, content in data.items():
                (staged / name).write_bytes(content)
            staged.rename(folder)
    for name, content in data.items():
        if (folder / name).read_bytes() != content:
            raise RuntimeError("Different existing installation. Files left intact.")
    return folder / "Start_JARVIS.cmd"


def main():
    source = Path(__file__).resolve().parent
    root = Path(os.environ["LOCALAPPDATA"]) / "JarvisSpeech2" / "apps"
    target = install(source, root)
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-Command", LINKS],
                   env=dict(os.environ, JARVIS_TARGET=str(target)), check=True)
    print("Starting JARVIS. First setup may download models.", flush=True)
    os.startfile(str(target), cwd=str(target.parent))


if __name__ == "__main__":
    main()
