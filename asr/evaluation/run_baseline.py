"""Repeat the file-only ASR and endpoint checks on the supplied AISHELL example."""

import hashlib
import json
import platform
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio

from asr.endpoint import FRAME_BYTES, detect_utterance
from asr.recognize import DEFAULT_S1, REPO, SAMPLE_RATE, WenetRecognizer, read_pcm


UTT = "BAC009S0724W0121"
WAV = DEFAULT_S1 / "data" / (UTT + ".wav")
REFERENCE = REPO / "speech/语音识别/wenet_school/examples/s1/fbank/dev/text"
SEED = 20261130


def write_pcm(path, samples, rate=SAMPLE_RATE):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def with_noise(clean, noise, snr_db):
    # Reuse one noise realization. Joint attenuation preserves SNR and avoids clipping.
    signal_rms = np.sqrt(np.mean(clean ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    mixed = clean + noise * (signal_rms / (noise_rms * 10 ** (snr_db / 20)))
    scale = min(1.0, 32767 / np.max(np.abs(mixed)))
    return np.rint(mixed * scale).astype("<i2")


def check_frames(pcm, **settings):
    data = np.asarray(pcm, dtype="<i2").tobytes()
    frames = (data[pos:pos + FRAME_BYTES] for pos in range(0, len(data), FRAME_BYTES))
    return detect_utterance(frames, **settings)


def score(recognizer, path, case, reference):
    event = recognizer.recognize_wav(path, case)
    if event["status"] == "error":
        raise RuntimeError(event["error"])
    distance = edits(reference, event["text"])
    return {"case": case, "status": event["status"], "reason": event.get("reason"), "text": event["text"],
            "char_errors": distance, "cer": round(distance / len(reference), 4),
            "asr_ms": event["asr_ms"]}


def run():
    torch.set_num_threads(2)
    with REFERENCE.open(encoding="utf-8") as f:
        reference = next(line.split(maxsplit=1)[1].strip() for line in f if line.startswith(UTT + " "))
    pcm = read_pcm(WAV)
    start = time.perf_counter()
    recognizer = WenetRecognizer()
    load_ms = round((time.perf_counter() - start) * 1000, 2)
    results = [score(recognizer, WAV, "original", reference)]
    noise = np.random.default_rng(SEED).standard_normal(len(pcm))
    silence = np.zeros(SAMPLE_RATE, dtype="<i2")
    with tempfile.TemporaryDirectory(prefix="mingtu-asr-") as work:
        path = Path(work) / "input.wav"
        for snr_db in (20, 10, 0):
            write_pcm(path, with_noise(pcm.astype(np.float64), noise, snr_db))
            results.append(score(recognizer, path, f"white_noise_{snr_db}dB", reference))

        padded = np.concatenate((silence, pcm, silence))
        seg = check_frames(padded)
        if (seg.status, seg.reason) != ("ok", "trailing_silence"):
            raise AssertionError((seg.status, seg.reason))
        cropped = np.frombuffer(seg.pcm, dtype="<i2")
        if not np.array_equal(cropped, padded[seg.start_sample:seg.start_sample + len(cropped)]):
            raise AssertionError("endpoint changed the captured PCM")
        write_pcm(path, cropped)
        after_endpoint = score(recognizer, path, "segment_after_endpoint", reference)
        endpoint = {"input": "original with 1 s of digital silence added at each end",
                    "status": seg.status, "reason": seg.reason,
                    "segment_start_s": seg.start_sample / SAMPLE_RATE,
                    "segment_end_s": (seg.start_sample + len(cropped)) / SAMPLE_RATE,
                    "raw_pcm_preserved": True, "recognition": after_endpoint}

        checks = {}
        for label, samples, rate, expected in (
            ("empty_wav", [], SAMPLE_RATE, "empty"),
            ("digital_silence", silence, SAMPLE_RATE, "no_speech"),
            ("too_short", [500] * 800, SAMPLE_RATE, "no_speech"),
            ("wrong_rate", silence, 8000, "error"),
        ):
            write_pcm(path, samples, rate)
            event = recognizer.recognize_wav(path, label)
            if event["status"] != expected or event["text"]:
                raise AssertionError((label, event))
            checks[label] = {"status": event["status"], "reason": event.get("reason", event.get("error"))}
        for label, segment, expected in (
            ("endpoint_wait", check_frames(silence, wait_ms=400), ("timeout", "waiting_for_speech")),
            ("endpoint_max", check_frames(np.full(16000, 4000), max_speech_ms=300), ("timeout", "speech_too_long")),
        ):
            if (segment.status, segment.reason) != expected or segment.pcm:
                raise AssertionError((label, segment.status, segment.reason))
            checks[label] = list(expected)

    weights = DEFAULT_S1 / "pkd" / "avg_20.pt"
    return {"device": "CPU", "os": platform.system(), "arch": platform.machine(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "torchaudio": torchaudio.__version__, "threads": torch.get_num_threads(),
            "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "audio": WAV.relative_to(REPO).as_posix(),
            "audio_sha256": hashlib.sha256(WAV.read_bytes()).hexdigest(),
            "audio_seconds": len(pcm) / SAMPLE_RATE, "utterance_id": UTT,
            "reference_file": REFERENCE.relative_to(REPO).as_posix(),
            "reference": reference, "reference_characters": len(reference),
            "seed": SEED, "model_load_ms": load_ms, "results": results,
            "endpoint": endpoint, "status_checks": checks}


if __name__ == "__main__":
    sys.stdout.buffer.write((json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
