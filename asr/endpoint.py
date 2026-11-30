"""Energy-based endpoint detection for one turn of 16 kHz mono PCM16 audio."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


FRAME_SAMPLES = 320  # 20 ms at 16 kHz
FRAME_BYTES = 2 * FRAME_SAMPLES
START_SAMPLES = 3 * FRAME_SAMPLES       # 60 ms above threshold
END_SAMPLES = 25 * FRAME_SAMPLES        # 500 ms below threshold
PRE_ROLL_FRAMES = 10                    # 200 ms before the trigger window


@dataclass(frozen=True)
class Segment:
    status: str
    reason: str
    pcm: bytes = b""
    start_sample: int = 0


def detect_utterance(frames, *, threshold_dbfs=-40.0, wait_ms=4000, max_speech_ms=10000):
    """Consume 20 ms PCM16-LE frames for one turn. A final frame may be shorter.

    Limits measure received audio time. The audio device owner handles I/O stalls.
    A timeout never yields a partial command for the dialogue module.
    """
    if not math.isfinite(threshold_dbfs) or not -96 <= threshold_dbfs <= 0:
        raise ValueError("threshold_dbfs must be between -96 and 0")
    if any(not math.isfinite(ms) or ms < 60 for ms in (wait_ms, max_speech_ms)):
        raise ValueError("time limits must allow the 60 ms trigger window")
    threshold = 32768 * 10 ** (threshold_dbfs / 20)
    history = deque(maxlen=PRE_ROLL_FRAMES + 3)
    received = voiced = quiet = 0
    pcm = None
    start = onset = 0

    for frame in frames:
        if not 0 < len(frame) <= FRAME_BYTES or len(frame) % 2:
            raise ValueError("expected a PCM16 frame of 1 to 320 samples")
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32)
        count = len(samples)
        received += count
        loud = np.sqrt(np.mean(samples * samples)) >= threshold
        if pcm is None:
            history.append(bytes(frame))
            voiced = voiced + count if loud else 0
            if voiced >= START_SAMPLES:
                pcm = bytearray(b"".join(history))
                start = received - len(pcm) // 2
                onset = received - voiced
            elif received >= wait_ms * 16:
                return Segment("timeout", "waiting_for_speech")
        else:
            pcm.extend(frame)
            quiet = 0 if loud else quiet + count
            if quiet >= END_SAMPLES:
                return Segment("ok", "trailing_silence", bytes(pcm), start)
        if pcm is not None and received - onset >= max_speech_ms * 16:
            return Segment("timeout", "speech_too_long")

    if pcm is not None:
        return Segment("ok", "input_ended", bytes(pcm), start)
    return Segment("no_speech", "input_ended") if received else Segment("empty", "input_ended")
