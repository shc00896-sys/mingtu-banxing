"""Energy-based endpoint detection for one turn of 16 kHz mono PCM16 audio."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


FRAME_SAMPLES = 320  # 20 ms at 16 kHz
FRAME_BYTES = 2 * FRAME_SAMPLES
DEFAULT_TRIGGER_MS = 60
DEFAULT_END_SILENCE_MS = 500
DEFAULT_PRE_ROLL_MS = 200


@dataclass(frozen=True)
class Segment:
    status: str
    reason: str
    pcm: bytes = b""
    start_sample: int = 0


def detect_utterance(frames, *, threshold_dbfs=-40.0, wait_ms=4000, max_speech_ms=10000,
                     trigger_ms=DEFAULT_TRIGGER_MS, pre_roll_ms=DEFAULT_PRE_ROLL_MS,
                     end_silence_ms=DEFAULT_END_SILENCE_MS):
    """Consume 20 ms PCM16-LE frames for one turn. A final frame may be shorter.

    Limits measure received audio time. The audio device owner handles I/O stalls.
    A timeout never yields a partial command for the dialogue module.
    """
    if not math.isfinite(threshold_dbfs) or not -96 <= threshold_dbfs <= 0:
        raise ValueError("threshold_dbfs must be between -96 and 0")
    if not math.isfinite(trigger_ms) or trigger_ms <= 0:
        raise ValueError("trigger_ms must be positive and finite")
    if not math.isfinite(end_silence_ms) or end_silence_ms <= 0:
        raise ValueError("end_silence_ms must be positive and finite")
    if not math.isfinite(pre_roll_ms) or pre_roll_ms < 0:
        raise ValueError("pre_roll_ms must be nonnegative and finite")
    if any(not math.isfinite(ms) or ms < trigger_ms for ms in (wait_ms, max_speech_ms)):
        raise ValueError("time limits must allow the configured trigger window")
    threshold = 32768 * 10 ** (threshold_dbfs / 20)
    start_samples = math.ceil(trigger_ms * 16)
    end_samples = math.ceil(end_silence_ms * 16)
    pre_roll_samples = math.ceil(pre_roll_ms * 16)
    history = deque()
    history_samples = 0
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
            history_samples += count
            voiced = voiced + count if loud else 0
            # Retain the candidate onset plus its pre-roll, including a partial first frame.
            keep = pre_roll_samples + voiced
            while history and history_samples - len(history[0]) // 2 >= keep:
                history_samples -= len(history.popleft()) // 2
            if voiced >= start_samples:
                pcm = bytearray(b"".join(history))
                if history_samples > keep:
                    del pcm[:2 * (history_samples - keep)]
                history.clear()
                start = received - len(pcm) // 2
                onset = received - voiced
            elif received >= wait_ms * 16:
                return Segment("timeout", "waiting_for_speech")
        else:
            pcm.extend(frame)
            quiet = 0 if loud else quiet + count
            if quiet >= end_samples:
                return Segment("ok", "trailing_silence", bytes(pcm), start)
        if pcm is not None and received - onset >= max_speech_ms * 16:
            return Segment("timeout", "speech_too_long")

    if pcm is not None:
        return Segment("ok", "input_ended", bytes(pcm), start)
    return Segment("no_speech", "input_ended") if received else Segment("empty", "input_ended")
