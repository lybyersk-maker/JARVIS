import io
import unittest
from unittest.mock import patch
import wave
import numpy as np
import jarvis_restored as app


class AppTests(unittest.TestCase):
    def test_preview(self):
        with patch.object(app, "setup"), patch.object(app, "engine") as engine, patch.object(
            app, "play"
        ) as play, patch("sys.argv", ["app", "--preview"]):
            engine.return_value.return_value = np.ones(2400, dtype="float32"), 24000
            app.run()
            self.assertTrue(engine.return_value.call_args.args[0].startswith(app.GREETING))
            with wave.open(io.BytesIO(play.call_args.args[0])) as data:
                self.assertEqual(data.getparams()[:4], (1, 2, 24000, 2400))

    def test_cancel(self):
        self.assertIsNone(app.synth(self.fail, app.GREETING, lambda: True))

    def test_chunking(self):
        text = "Test. " * 80
        self.assertGreater(len(list(app.chunks(text))), 1)
        self.assertTrue(all(len(x) <= 180 for x in app.chunks(text)))

    def test_no_title(self):
        with patch.object(app, "profile", return_value={}):
            self.assertEqual(app.address(), "")
            self.assertEqual(app.identity("who am i"), "I don't know your name yet.")
            self.assertEqual(app.GREETING, "Welcome back, sir. All systems online.")

    def test_ready_runtime(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / "voice-runtime-v2"
            exe = env / "Scripts" / "python.exe"
            exe.parent.mkdir(parents=True)
            exe.touch()
            (env / "installed-british-v2").touch()
            with patch.object(app, "CACHE", Path(tmp)), patch("sys.executable", str(exe)), patch("subprocess.run") as run:
                app.setup()
                run.assert_not_called()
