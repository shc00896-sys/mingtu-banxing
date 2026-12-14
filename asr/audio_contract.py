"""WAV input and wake-text matching shared by both CPU backends."""

import unicodedata
import wave

import numpy as np

SAMPLE_RATE = 16_000
MIN_SAMPLES = 400 + 6 * 160


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (
            wav.getnchannels(),
            wav.getsampwidth(),
            wav.getframerate(),
            wav.getcomptype(),
        ) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("需要 16 kHz、单声道、16 位 PCM WAV")
        frames = wav.getnframes()
        data = wav.readframes(frames)
    if len(data) != frames * 2:
        raise ValueError("WAV 数据不完整")
    return np.frombuffer(data, dtype="<i2")


def normalize_spoken(text):
    return "".join(
        c
        for c in text.casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def matches_wake(event, phrase):
    """The fallback expects the whole endpointed utterance to be the configured phrase."""
    expected = normalize_spoken(phrase)
    if not expected:
        raise ValueError("唤醒短语不能为空")
    return event["status"] == "ok" and normalize_spoken(event["text"]) == expected
