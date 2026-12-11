"""Kaldi-compatible log-mel Fbank frontend (numpy only).

The WeSpeaker / 3D-Speaker ONNX speaker models are trained on Kaldi-style
80-dim log-mel Fbank features, not on raw waveforms.  Feeding them anything
else (a different window, other edge handling, a different log floor) shifts
every embedding and silently shrinks the margin between the enrolled speaker
and a guest.

Parameters follow WeSpeaker's own ONNX inference code
(``wespeaker/bin/infer_onnx.py:compute_fbank``): waveform scaled by 32768,
``kaldi.fbank(num_mel_bins=80, frame_length=25, frame_shift=10, dither=0,
window_type="hamming", use_energy=False)`` with torchaudio/Kaldi defaults
(20 Hz .. Nyquist, snip_edges=True, pre-emphasis 0.97, DC offset removal,
512-point FFT, ``log(max(energy, FLT_EPSILON))``), then per-dimension CMN
(mean subtraction only).

The implementation is checked against ``torchaudio.compliance.kaldi.fbank``
in ``test_frontend.py`` (max abs difference < 5e-3).
"""

import numpy as np

FLT_EPSILON = np.float32(1.1920929e-07)


def _next_pow2(n):
    power = 1
    while power < n:
        power <<= 1
    return power


def _mel(freq):
    """Kaldi's Mel scale (not HTK)."""
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def mel_filterbank(sample_rate, n_fft, num_bins, low_freq, high_freq):
    """Triangular Mel filters with unit peak height, shape (num_bins, n_fft // 2)."""
    if high_freq <= 0:
        high_freq = sample_rate / 2.0 + high_freq
    n_fft_bins = n_fft // 2
    bin_width = float(sample_rate) / n_fft
    mel_low = _mel(low_freq)
    mel_high = _mel(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)

    bank = np.zeros((num_bins, n_fft_bins), dtype=np.float64)
    freqs = bin_width * np.arange(n_fft_bins, dtype=np.float64)
    mel_freqs = _mel(freqs)
    for index in range(num_bins):
        left = mel_low + index * delta
        center = left + delta
        right = center + delta
        rising = (mel_freqs - left) / (center - left)
        falling = (right - mel_freqs) / (right - center)
        weights = np.where(mel_freqs <= center, rising, falling)
        weights = np.where((mel_freqs > left) & (mel_freqs < right), weights, 0.0)
        bank[index] = weights
    return bank


def _frame_starts(num_samples, frame_length, frame_shift, snip_edges):
    if snip_edges:
        count = max(0, 1 + (num_samples - frame_length) // frame_shift)
    else:
        count = max(0, (num_samples + (frame_shift // 2)) // frame_shift)
    starts = np.arange(count, dtype=np.int64) * frame_shift
    if not snip_edges:
        starts -= (frame_length - frame_shift) // 2
    return starts


def _take_with_mirror(samples, indices):
    """Kaldi's edge rule: s < 0 -> -s - 1; s >= n -> 2n - 1 - s."""
    count = samples.size
    indices = np.asarray(indices, dtype=np.int64)
    if count > 1:
        indices = np.where(indices < 0, -indices - 1, indices)
        indices = np.where(indices >= count, 2 * count - 1 - indices, indices)
    return samples[np.clip(indices, 0, count - 1)]


def kaldi_log_fbank(samples,
                    sample_rate=16000,
                    num_bins=80,
                    frame_length_ms=25.0,
                    frame_shift_ms=10.0,
                    low_freq=20.0,
                    high_freq=None,
                    window="hamming",
                    preemph=0.97,
                    remove_dc_offset=True,
                    snip_edges=True,
                    int16_scale=True):
    """Compute Kaldi log-mel Fbank for a 1-D waveform, shape ``(frames, num_bins)``.

    ``samples`` is expected in [-1, 1]; ``int16_scale=True`` multiplies by
    32768 first, which is what Kaldi and WeSpeaker do internally, so the log
    energies land in the range the models were trained on.

    ``high_freq=None`` means Nyquist, ``window`` is ``"hamming"`` (WeSpeaker)
    or ``"povey"`` (Kaldi default), ``snip_edges=True`` drops the edge frames
    that a Kaldi default pipeline would keep.
    """
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        return np.zeros((0, num_bins), dtype=np.float32)
    if int16_scale:
        samples = samples * 32768.0

    frame_length = int(round(sample_rate * frame_length_ms / 1000.0))
    frame_shift = int(round(sample_rate * frame_shift_ms / 1000.0))
    n_fft = _next_pow2(frame_length)

    starts = _frame_starts(samples.size, frame_length, frame_shift, snip_edges)
    if starts.size == 0:
        return np.zeros((0, num_bins), dtype=np.float32)

    offsets = np.arange(frame_length, dtype=np.int64)
    frames = _take_with_mirror(samples, starts[:, None] + offsets[None, :])

    if remove_dc_offset:
        frames = frames - frames.mean(axis=1, keepdims=True)

    if preemph:
        # Kaldi's Preemphasize(): inside the frame only, the first sample is
        # treated as its own predecessor (no sample from the previous frame).
        emphasized = frames.copy()
        emphasized[:, 1:] = frames[:, 1:] - preemph * frames[:, :-1]
        emphasized[:, 0] = frames[:, 0] - preemph * frames[:, 0]
        frames = emphasized

    positions = np.arange(frame_length, dtype=np.float64)
    base = 0.5 - 0.5 * np.cos(2.0 * np.pi * positions / (frame_length - 1))
    win = np.power(base, 0.85) if window == "povey" else 0.54 - 0.46 * np.cos(
        2.0 * np.pi * positions / (frame_length - 1))
    frames = frames * win

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2)[:, : n_fft // 2]

    bank = mel_filterbank(sample_rate, n_fft, num_bins, low_freq,
                          sample_rate / 2.0 if high_freq is None else high_freq)
    # einsum avoids a spurious divide-by-zero warning that some numpy + BLAS
    # builds raise from matmul; the numbers are identical.
    mel_energy = np.einsum("tf,mf->tm", power, bank, optimize=False)
    return np.log(np.maximum(mel_energy, FLT_EPSILON)).astype(np.float32)


def subtract_mean(features):
    """Per-dimension utterance mean subtraction (the CMVN step at inference)."""
    if features.size == 0:
        return features
    return (features - features.mean(axis=0, keepdims=True)).astype(np.float32)
