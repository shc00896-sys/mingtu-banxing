"""Offline unit tests for emotion perception, speaker registry, and evaluation."""

from array import array
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

from paralinguistics.evaluate import evaluate_rows
from paralinguistics.perceive import Emotion2VecPerception, SAMPLE_RATE
from paralinguistics.speaker import SpeakerRegistry


def make_tone_wav_bytes(freq_hz, duration_s=0.6, amplitude=8000):
    n = int(SAMPLE_RATE * duration_s)
    samples = [int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE)) for i in range(n)]
    pcm = array("h", samples)
    if sys.byteorder == "big":
        pcm.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _FakeSession:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)
        self.calls = 0

    def get_inputs(self):
        return [type("Input", (), {"name": "feats"})()]

    def get_outputs(self):
        return [type("Output", (), {"name": "logits"})()]

    def run(self, output_names, feed_dict):
        self.calls += 1
        return [self.scores[None, :]]


def make_fake_detector(scores, labels=None, emotion_threshold=0.75, speaker_registry=None, speaker_threshold=0.85):
    det = Emotion2VecPerception.__new__(Emotion2VecPerception)
    det.labels = labels or ["angry", "happy", "neutral", "sad", "other", "<unk>"]
    det.session = _FakeSession(scores)
    det.input_name = "feats"
    det.output_name = "logits"
    det.emotion_threshold = emotion_threshold
    det.speaker_registry = speaker_registry
    det.speaker_threshold = speaker_threshold
    return det


class SpeakerRegistryTests(unittest.TestCase):
    def test_enroll_identify_and_guest_fallback(self):
        s01_enroll = make_tone_wav_bytes(220.0)
        s01_test = make_tone_wav_bytes(220.0, amplitude=5000)
        s02_enroll = make_tone_wav_bytes(520.0)
        guest_wav = make_tone_wav_bytes(1100.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            reg_path = Path(tmpdir) / "speakers.json"
            reg = SpeakerRegistry(reg_path)
            reg.enroll("S01", [s01_enroll])
            reg.enroll("S02", [s02_enroll])

            reloaded = SpeakerRegistry(reg_path)
            spk1, conf1 = reloaded.identify(s01_test, threshold=0.85)
            self.assertEqual(spk1, "S01")
            self.assertGreaterEqual(conf1, 0.85)

            guest_spk, guest_conf = reloaded.identify(guest_wav, threshold=0.85)
            self.assertEqual(guest_spk, "unknown")
            self.assertLess(guest_conf, 0.85)


class PerceiveIntegrationTests(unittest.TestCase):
    def test_silence_and_thresholds(self):
        silent_wav = make_tone_wav_bytes(0.0, amplitude=0)
        det = make_fake_detector([0.05, 0.05, 0.85, 0.05, 0.0, 0.0])
        res = det.predict(silent_wav)
        self.assertEqual(det.session.calls, 0)
        self.assertEqual(res["emotion"], "unknown")
        self.assertEqual(res["speaker"], "unknown")

        speech_wav = make_tone_wav_bytes(240.0)
        low_det = make_fake_detector([0.1, 0.6, 0.2, 0.1, 0.0, 0.0], emotion_threshold=0.75)
        low_res = low_det.predict(speech_wav)
        self.assertEqual(low_res["emotion"], "unknown")
        self.assertEqual(low_res["model_emotion"], "happy")

    def test_with_speaker_registry_and_evaluate(self):
        s01_wav = make_tone_wav_bytes(220.0)
        guest_wav = make_tone_wav_bytes(1100.0)
        reg = SpeakerRegistry()
        reg.enroll("S01", [s01_wav])

        det = make_fake_detector(
            [0.02, 0.02, 0.02, 0.94, 0.0, 0.0],
            speaker_registry=reg,
            speaker_threshold=0.85,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "s01.wav"
            p2 = Path(tmpdir) / "guest.wav"
            p1.write_bytes(s01_wav)
            p2.write_bytes(guest_wav)

            rows = [
                {"wav": "s01.wav", "expected_emotion": "sad", "expected_speaker": "S01"},
                {"wav": "guest.wav", "expected_emotion": "sad", "expected_speaker": "unknown"},
            ]
            _, summary = evaluate_rows(rows, detector=det, base_dir=Path(tmpdir))
            self.assertEqual(summary["emotion_accuracy"], 1.0)
            self.assertEqual(summary["enrolled_accuracy"], 1.0)
            self.assertEqual(summary["guest_false_accept_rate"], 0.0)

    def test_speaker_only_fallback_mode(self):
        s01_wav = make_tone_wav_bytes(220.0)
        guest_wav = make_tone_wav_bytes(1100.0)
        reg = SpeakerRegistry()
        reg.enroll("S01", [s01_wav])

        with self.assertRaises(ValueError):
            Emotion2VecPerception(None, speaker_registry=None, emotion_enabled=False)

        det = Emotion2VecPerception(
            None,
            speaker_registry=reg,
            speaker_threshold=0.85,
            emotion_enabled=False,
        )
        res_s01 = det.predict(s01_wav)
        self.assertEqual(res_s01["emotion"], "unknown")
        self.assertIsNone(res_s01["emotion_confidence"])
        self.assertIsNone(res_s01["model_emotion"])
        self.assertEqual(res_s01["speaker"], "S01")
        self.assertGreaterEqual(res_s01["speaker_confidence"], 0.85)

        res_guest = det.predict(guest_wav)
        self.assertEqual(res_guest["emotion"], "unknown")
        self.assertEqual(res_guest["speaker"], "unknown")
        self.assertLess(res_guest["speaker_confidence"], 0.85)


if __name__ == "__main__":
    unittest.main()
