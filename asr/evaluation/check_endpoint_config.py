"""Exercise all three timing settings through the streaming entry point."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from asr.endpoint import detect_utterance
from asr.wake_stream import WakeAsrAdapter, load_config


class WakeStub:
    def recognize_wav(self, path, turn_id, *, decoder):
        return {"status": "ok", "text": "小途小途"}


class EndpointConfigTest(unittest.TestCase):
    def first_event(self, *, voiced_frames=20, **overrides):
        config = load_config(Path(__file__).resolve().parents[1] / "wake_config.json")
        config.update(wake_min_ms=1, **overrides)
        levels = [0] * 20 + [6000] * voiced_frames + [0] * 65
        frames = (np.full(320, level, dtype="<i2").tobytes() for level in levels)
        with tempfile.TemporaryDirectory() as output:
            adapter = WakeAsrAdapter(config, output, recognizer=WakeStub())
            return next(adapter.run(frames))

    def test_end_silence(self):
        self.assertEqual(self.first_event(end_silence_ms=500)["end_ms"], 1300)
        self.assertEqual(self.first_event(end_silence_ms=1000)["end_ms"], 1800)

    def test_pre_roll(self):
        for pre_roll in (0, 55, 200):
            with self.subTest(pre_roll=pre_roll):
                event = self.first_event(pre_roll_ms=pre_roll)
                self.assertEqual(event["start_ms"], 400 - pre_roll)
                self.assertEqual(event["end_ms"], 1300)

    def test_trigger(self):
        self.assertEqual(self.first_event(voiced_frames=4, trigger_ms=60)["event"], "wake")
        self.assertEqual(self.first_event(voiced_frames=4, trigger_ms=100)["event"], "no_wake")

    def test_short_final_frame(self):
        loud = np.full(320, 6000, dtype="<i2").tobytes()
        samples = [bytes(640)] * 3 + [loud, loud[:320]]
        segment = detect_utterance(samples, trigger_ms=30, pre_roll_ms=5)
        self.assertEqual(segment.start_sample, 55 * 16)
        self.assertEqual(segment.pcm, bytes(5 * 32) + loud + loud[:320])

    def test_invalid_timings(self):
        for settings in ({"trigger_ms": 0}, {"pre_roll_ms": -1}, {"end_silence_ms": float("nan")},
                         {"trigger_ms": 80, "wait_ms": 70}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                detect_utterance([], **settings)


if __name__ == "__main__":
    unittest.main()
