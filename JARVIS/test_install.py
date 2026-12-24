import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import install


class InstallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "Test & Space"
        self.source = Path(__file__).resolve().parent
        if not all((self.source / name).exists() for name in install.FILES):
            self.skipTest("Requires private kit")

    def test_repeat(self):
        target = install.install(self.source, self.root)
        self.assertEqual(target, install.install(self.source, self.root))
        self.assertEqual(set(p.name for p in target.parent.iterdir()), set(install.FILES))

    def test_preserve(self):
        target = install.install(self.source, self.root)
        target.write_bytes(b"custom")
        with self.assertRaises(RuntimeError):
            install.install(self.source, self.root)
        self.assertEqual(target.read_bytes(), b"custom")

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            install.install(self.root, self.root)
        self.assertFalse(self.root.exists())

    def test_launch(self):
        with patch.dict(os.environ, LOCALAPPDATA=str(self.root), SystemRoot="Windows"), patch(
            "subprocess.run"
        ) as shell, patch.object(os, "startfile", create=True) as start:
            install.main()
            target = shell.call_args.kwargs["env"]["JARVIS_TARGET"]
            self.assertTrue(Path(target).is_file())
            start.assert_called_once_with(target, cwd=str(Path(target).parent))
