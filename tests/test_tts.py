import io
import json
import subprocess
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

from tts import SpeechSynthesizer
from tts.__main__ import run
from tts.engine import inspect_wav
from tts.text import normalize, prepare


class FakeBackend:
    name = "test-wave"

    def __init__(self, *, fail_at=None, timeout=False, silence=False):
        self.calls = []
        self.fail_at, self.timeout, self.silence = fail_at, timeout, silence

    def synthesize(self, text, path, rate):
        self.calls.append((text, rate))
        if self.timeout:
            raise subprocess.TimeoutExpired("test-backend", 0.01)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("injected backend failure")
        count = 1600 if rate == "normal" else 2400
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes((b"\x00\x00" if self.silence else b"\x10\x01") * count)
        return {"voice": "fake-for-unit-tests-only"}


class TtsTest(unittest.TestCase):
    def test_phone_readout_steps_and_decimal_preservation(self):
        self.assertIn("一三八零零一三八零零零", normalize("电话是13800138000。"))
        self.assertEqual(normalize("1. 带钥匙；2. 带水杯。"), "第一步，带钥匙;第二步，带水杯。")
        self.assertEqual(normalize("3.14米"), "3.14米")
        self.assertEqual(normalize("2.5个"), "2.5个")
        self.assertEqual(normalize("按#确认"), "按井号确认")

    def test_segmentation_preserves_all_normalized_characters(self):
        text = "清单里有钥匙、水杯、雨伞。然后带上手机和纸巾。"
        segments = prepare(text)
        self.assertEqual("".join(x["text"] for x in segments), normalize(text))
        self.assertTrue(any(x["pause_ms"] > 0 for x in segments))
        self.assertEqual(segments[-1]["pause_ms"], 0)
        self.assertTrue(all(len(x["text"]) <= 48 for x in prepare("水杯" * 100)))

    def test_invalid_text_rate_and_event_do_not_call_backend(self):
        backend = FakeBackend()
        engine = SpeechSynthesizer(backend=backend)
        for text in ("", "  ", None, "。！？", "字" * 4001):
            with self.subTest(text=str(text)[:20]), self.assertRaises(ValueError):
                engine.synthesize(text)
        for rate in (None, [], "fast"):
            with self.assertRaises(ValueError):
                engine.synthesize("你好", rate)
        for event in ([], {"action": []}, {"action": "delete"}, {"action": "repeat"}):
            with self.assertRaises(ValueError):
                engine.handle_dialogue(event)
        self.assertEqual(backend.calls, [])

    def test_joined_wav_contains_exact_silence_and_rate_is_forwarded(self):
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as folder:
            result = SpeechSynthesizer(folder, backend=backend).synthesize("水杯、雨伞。", "slow", turn_id="t1")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["turn_id"], "t1")
            self.assertEqual(result["frames"], 2400 * 2 + 16000 * 180 // 1000)
            with wave.open(result["audio"], "rb") as audio:
                pcm = audio.readframes(audio.getnframes())
            self.assertEqual(pcm[4800:4800 + 5760], b"\x00" * 5760)
            self.assertEqual(backend.calls, [("水杯、", "slow"), ("雨伞。", "slow")])

    def test_failure_timeout_or_silence_never_returns_partial_audio(self):
        for backend in (FakeBackend(fail_at=2), FakeBackend(timeout=True), FakeBackend(silence=True)):
            with tempfile.TemporaryDirectory() as folder:
                result = SpeechSynthesizer(folder, backend=backend).synthesize("水杯、雨伞。")
                self.assertEqual(result["status"], "error")
                self.assertIsNone(result["audio"])
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_control_actions_are_silent_without_initializing_backend(self):
        engine = SpeechSynthesizer(backend="not-installed")
        for action in ("stop", "set_rate"):
            result = engine.handle_dialogue({"action": action, "speech_rate": "slow"})
            self.assertEqual(result["status"], "control")
            self.assertIsNone(result["audio"])

    def test_repeat_uses_the_text_supplied_by_d(self):
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as folder:
            result = SpeechSynthesizer(folder, backend=backend).handle_dialogue({
                "turn_id": "repeat1", "reply_text": None, "action": "repeat",
                "repeat_text": "清单里有雨伞。", "speech_rate": "slow",
            })
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["text"], "清单里有雨伞。")
            self.assertEqual(backend.calls, [("清单里有雨伞。", "slow")])

    def test_jsonl_invalid_line_does_not_drop_following_valid_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            with redirect_stdout(output):
                code = run(SpeechSynthesizer(folder, backend=FakeBackend()), io.StringIO(
                    '{bad json}\n' + json.dumps({"text": "你好", "turn_id": "valid"}) + '\n'))
            rows = [json.loads(x) for x in output.getvalue().splitlines()]
            self.assertEqual(code, 2)
            self.assertEqual(rows[0]["status"], "error")
            self.assertEqual(rows[1]["status"], "ok")

    def test_truncated_wave_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.wav"
            FakeBackend().synthesize("你好", path, "normal")
            path.write_bytes(path.read_bytes()[:-10])
            with self.assertRaisesRegex(ValueError, "truncated"):
                inspect_wav(path)

    def test_missing_neural_interpreter_is_an_explicit_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            result = SpeechSynthesizer(folder, backend="tacotron2", python="missing-mingtu-python-123").synthesize("你好")
            self.assertEqual(result["status"], "error")
            self.assertIsNone(result["audio"])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_batch_backend_joins_the_same_segments(self):
        class BatchBackend(FakeBackend):
            def synthesize_batch(self, segments, folder, rate):
                return [self.synthesize(segment["text"], folder / f"part-{index}.wav", rate)
                        for index, segment in enumerate(segments)]
        with tempfile.TemporaryDirectory() as folder:
            backend = BatchBackend()
            result = SpeechSynthesizer(folder, backend=backend).synthesize("钥匙、水杯。")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(backend.calls), 2)


if __name__ == "__main__":
    unittest.main()
