"""Unit tests for the Kaldi-compatible Fbank frontend."""

import importlib.util
from pathlib import Path
import unittest
import wave

import numpy as np

from paralinguistics.frontend import kaldi_log_fbank, mel_filterbank, subtract_mean

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16000


def speech_like(duration=1.0, seed=0):
    """Harmonic signal with syllable-like envelope, closer to speech than a sine."""
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    signal = sum(np.sin(2 * np.pi * k * 140.0 * t) / k for k in range(1, 25))
    signal *= 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)
    signal += 0.01 * np.random.default_rng(seed).standard_normal(n)
    return (0.4 * signal / np.max(np.abs(signal))).astype(np.float32)


class FrameTests(unittest.TestCase):
    def test_frame_count_follows_kaldi_snip_rule(self):
        frame_length, shift = 400, 160
        for n in (1000, 16000, 22050, 38080):
            features = kaldi_log_fbank(speech_like(n / SAMPLE_RATE)[:n], sample_rate=SAMPLE_RATE)
            expected = max(0, 1 + (n - frame_length) // shift)
            self.assertEqual(features.shape, (expected, 80))
            self.assertEqual(features.dtype, np.float32)

    def test_short_audio_below_one_frame_is_empty(self):
        self.assertEqual(kaldi_log_fbank(np.ones(300, np.float32)).shape, (0, 80))

    def test_empty_audio(self):
        self.assertEqual(kaldi_log_fbank(np.zeros(0, np.float32)).shape, (0, 80))

    def test_deterministic_without_dither(self):
        x = speech_like(0.5)
        np.testing.assert_array_equal(kaldi_log_fbank(x), kaldi_log_fbank(x))

    def test_int16_scale_offsets_log_energy(self):
        x = speech_like(0.4)
        scaled = kaldi_log_fbank(x, int16_scale=True)
        unscaled = kaldi_log_fbank(x, int16_scale=False)
        # [-1, 1] amplitudes lower every log energy by 2*ln(32768) in loud frames
        loud = scaled.max(axis=1) > -10
        difference = (scaled[loud] - unscaled[loud]).mean()
        self.assertAlmostEqual(difference, 2 * np.log(32768.0), places=1)


class MelBankTests(unittest.TestCase):
    def test_shape_and_non_negative(self):
        bank = mel_filterbank(SAMPLE_RATE, 512, 80, 20.0, 7600.0)
        self.assertEqual(bank.shape, (80, 256))
        self.assertTrue(np.all(bank >= 0.0))
        self.assertTrue(np.all(bank.sum(axis=1) > 0))

    def test_subtract_mean_zeroes_each_dimension(self):
        features = subtract_mean(kaldi_log_fbank(speech_like(0.5)))
        self.assertLess(np.max(np.abs(features.mean(axis=0))), 1e-4)


@unittest.skipUnless(
    importlib.util.find_spec("torchaudio") is not None,
    "torchaudio is not installed (only needed for the parity check)",
)
class KaldiParityTests(unittest.TestCase):
    """Compare against torchaudio's Kaldi implementation on a real course sample."""

    WAV = REPO_ROOT / "speech/语音识别/wenet_school/examples/s1/data/BAC009S0724W0121.wav"

    def test_matches_torchaudio_kaldi_fbank(self):
        if not self.WAV.is_file():
            self.skipTest(f"missing sample: {self.WAV}")
        import torch
        import torchaudio.compliance.kaldi as kaldi

        with wave.open(str(self.WAV), "rb") as stream:
            pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        waveform = pcm.astype(np.float32) / 32768.0

        reference = kaldi.fbank(
            torch.from_numpy(waveform * 32768.0).unsqueeze(0),
            num_mel_bins=80,
            sample_frequency=16000.0,
            frame_length=25.0,
            frame_shift=10.0,
            low_freq=20.0,
            high_freq=8000.0,
            preemphasis_coefficient=0.97,
            remove_dc_offset=True,
            window_type="hamming",
            snip_edges=True,
            dither=0.0,
            use_energy=False,
            use_log_fbank=True,
            use_power=True,
            round_to_power_of_two=True,
        ).numpy()

        ours = kaldi_log_fbank(waveform)
        self.assertEqual(reference.shape, ours.shape)
        self.assertLess(float(np.abs(reference - ours).max()), 5e-3)


if __name__ == "__main__":
    unittest.main()
