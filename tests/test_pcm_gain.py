import hashlib
import tempfile
import unittest
import wave
from pathlib import Path

from tts import SpeechSynthesizer
from test_tts import FakeBackend


class GainTest(unittest.TestCase):
    def test_gain_preserves_frames_rate_pauses_and_final_hash(self):
        class EdgeBackend(FakeBackend):
            def synthesize(self, text, path, rate):
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\x00\x80\xff\x7f\x00\x00\x04\x00" * 100)
                return {}
        with tempfile.TemporaryDirectory() as folder:
            row = SpeechSynthesizer(folder, backend=EdgeBackend(), pcm_gain=0.75).synthesize("钥匙、水杯。")
            self.assertEqual(row["status"], "ok")
            self.assertEqual((row["pcm_gain"], row["sample_rate"], row["frames"]), (0.75, 16000, 800 + 2880))
            with wave.open(row["audio"], "rb") as audio:
                pcm = audio.readframes(audio.getnframes())
            self.assertEqual(pcm[:8], b"\x00\xa0\xff\x5f\x00\x00\x03\x00")
            self.assertEqual(pcm[800:800 + 5760], b"\x00" * 5760)
            self.assertEqual(row["sha256"], hashlib.sha256(Path(row["audio"]).read_bytes()).hexdigest())
            self.assertEqual(row["peak"], 24576)

    def test_default_and_explicit_unity_gain_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            first = SpeechSynthesizer(folder, backend=FakeBackend()).synthesize("你好")
            second = SpeechSynthesizer(folder, backend=FakeBackend(), pcm_gain=1).synthesize("你好")
            self.assertEqual(first["sha256"], second["sha256"])

    def test_invalid_gains_rejected_before_backend_or_file_creation(self):
        for gain in (True, None, "0.75", 0, -1, 1.01, float("nan"), float("inf")):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                SpeechSynthesizer(backend=FakeBackend(), pcm_gain=gain)


if __name__ == "__main__":
    unittest.main()
