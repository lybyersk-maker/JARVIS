from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import reference_voice as voice


class VoiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.path = Path(__file__).with_name("jarvis_reference.wav")

    def test_invalid_reference(self):
        bad = self.cache / "bad.wav"
        bad.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            voice.engine(self.cache, self.fail, bad)

    def test_missing_reference(self):
        with self.assertRaises(FileNotFoundError):
            voice.engine(self.cache, self.fail, self.cache / "missing.wav")

    def test_pause(self):
        samples = np.r_[np.ones(100), np.zeros(800), np.ones(100)]
        self.assertEqual(len(voice.join_pauses(samples, 1000)), 440)

    def test_reference(self):
        if not self.path.exists():
            self.skipTest("Private reference required")
        rate, x = voice.reference(self.path)
        self.assertEqual((rate, len(x)), (24000, 165120))
        self.assertGreater(np.max(abs(x)), .01)

    def render(self):
        for name in voice.FILES:
            (self.cache / name).write_bytes(b"placeholder")
        model = MagicMock()
        self.generate = model.OfflineTts.return_value.generate
        self.params = model.GenerationConfig.return_value
        def fetch(group, name):
            path = self.cache / name
            path.touch()
            return path
        with patch.dict(sys.modules, sherpa_onnx=model), patch.object(
            voice, "reference", return_value=(24000, np.ones(100))
        ):
            return voice.engine(self.cache, fetch, self.path)

    def test_silence_and_invalid_samples(self):
        render = self.render()
        for samples in ([], [0.0], [float("nan")]):
            self.generate.return_value = SimpleNamespace(samples=samples, sample_rate=24000)
            with self.assertRaises(ValueError):
                render("Test")

    def test_same_reference_for_replies(self):
        render = self.render()
        self.generate.return_value = SimpleNamespace(samples=np.ones(4800), sample_rate=24000)
        for text in (voice.GREETING, "Ready, Captain."):
            samples, rate = render(text)
            self.generate.assert_called_with(text, self.params)
            self.assertEqual(rate, 24000)
            self.assertTrue(np.isfinite(samples).all())
            self.assertEqual(self.params.reference_sample_rate, 24000)
            self.assertIn("I am Jarvis", self.params.reference_text)


if __name__ == "__main__":
    unittest.main()
