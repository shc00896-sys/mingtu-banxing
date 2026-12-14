"""Synthesize PCM WAV files for A to play; retain transparent preparation data."""
import array
import hashlib
import math
import os
import subprocess
import tempfile
import time
import uuid
import wave
from pathlib import Path

from .backends import EspeakBackend, SapiBackend
from .text import prepare


def inspect_wav(path: Path) -> dict:
    with wave.open(str(path), "rb") as file:
        channels, width, rate, count = file.getnchannels(), file.getsampwidth(), file.getframerate(), file.getnframes()
        if channels != 1 or width != 2 or rate <= 0 or count <= 0 or file.getcomptype() != "NONE":
            raise ValueError("backend must produce nonempty mono PCM16 WAV")
        pcm = file.readframes(count)
    if len(pcm) != count * 2:
        raise ValueError("WAV is truncated")
    values = array.array("h", pcm)
    if os.sys.byteorder != "little":
        values.byteswap()
    peak = max(abs(x) for x in values)
    if peak == 0:
        raise ValueError("backend produced silent audio")
    return {"sample_rate": rate, "channels": channels, "sample_width": width,
            "frames": count, "duration_s": round(count / rate, 4),
            "peak": peak, "rms": round(math.sqrt(sum(x * x for x in values) / count), 3)}


def apply_pcm_gain(path: Path, gain: float) -> None:
    """Scale PCM16 samples without resampling, normalization or noise filtering."""
    if gain == 1:
        return
    with wave.open(str(path), "rb") as audio:
        parameters = audio.getparams()
        samples = array.array("h", audio.readframes(audio.getnframes()))
    if os.sys.byteorder != "little":
        samples.byteswap()
    scaled = array.array("h", (round(x * gain) for x in samples))
    if os.sys.byteorder != "little":
        scaled.byteswap()
    with wave.open(str(path), "wb") as audio:
        audio.setparams(parameters)
        audio.writeframes(scaled.tobytes())


class SpeechSynthesizer:
    """Reuse one instance per serial worker. No playback, network, or implicit fallback."""

    def __init__(self, output_dir: str | Path = "output/tts", *, backend="auto", pcm_gain: float = 1.0,
                 cache_size: int = 0,
                 **backend_options):
        if isinstance(pcm_gain, bool) or not isinstance(pcm_gain, (int, float)) or not 0 < pcm_gain <= 1:
            raise ValueError("pcm_gain must be a finite number greater than 0 and at most 1")
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or not 0 <= cache_size <= 128:
            raise ValueError("cache_size must be an integer between 0 and 128")
        self.output_dir = Path(output_dir).resolve()
        self.pcm_gain = float(pcm_gain)
        self.cache_size = cache_size
        self.backend = backend
        self.backend_options = backend_options
        self._task_renderer = None

    def _get_backend(self):
        from .cache import SegmentCache
        backend = self._initialize_backend()
        if self.cache_size and not isinstance(backend, SegmentCache):
            self.backend = SegmentCache(backend, self.cache_size)
        return self.backend

    def _initialize_backend(self):
        if not isinstance(self.backend, str):
            return self.backend
        name = self.backend
        if name == "auto":
            name = "sapi" if os.name == "nt" else "espeak-ng"
        if name == "sapi":
            self.backend = SapiBackend(**self.backend_options)
        elif name == "espeak-ng":
            self.backend = EspeakBackend(**self.backend_options)
        elif name == "tacotron2":
            from .tacotron import TacotronBackend
            self.backend = TacotronBackend(**self.backend_options)
        elif name == "piper":
            if not self.backend_options.get("model_path"):
                raise ValueError("piper backend requires an explicit local model_path")
            from .piper_backend import PiperBackend
            self.backend = PiperBackend(**self.backend_options)
        elif name == "piper-cli":
            if not self.backend_options.get("model_path") or not self.backend_options.get("executable"):
                raise ValueError("piper-cli requires explicit local model_path and executable")
            from .piper_cli import PiperCliBackend
            self.backend = PiperCliBackend(**self.backend_options)
        else:
            raise ValueError(f"unknown backend: {name}")
        return self.backend

    def synthesize(self, text: str, speech_rate: str = "normal", *, turn_id: str | None = None,
                   optimized: bool = True) -> dict:
        if not isinstance(speech_rate, str) or speech_rate not in {"normal", "slow"}:
            raise ValueError("speech_rate must be normal or slow")
        if turn_id is not None and (not isinstance(turn_id, str) or not turn_id.strip()):
            raise ValueError("turn_id must be a non-empty string")
        if not isinstance(optimized, bool):
            raise ValueError("optimized must be a bool")
        segments = prepare(text, optimized=optimized)
        if len(segments) > 128:
            raise ValueError("request has too many speech segments")
        started = time.perf_counter()
        result = {"turn_id": turn_id, "text": text, "speech_rate": speech_rate,
                  "optimized": optimized, "segments": segments, "audio": None, "pcm_gain": self.pcm_gain}
        try:
            backend = self._get_backend()
            result["backend"] = backend.name
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".tts-", dir=self.output_dir) as folder:
                folder = Path(folder)
                joined = folder / "joined.wav"
                batch = getattr(backend, "synthesize_batch", None)
                batch_details = batch(segments, folder, speech_rate) if callable(batch) else None
                sample_rate = None
                total_frames = 0
                with wave.open(str(joined), "wb") as output:
                    output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    for index, segment in enumerate(segments):
                        path = folder / f"part-{index}.wav"
                        segment_started = time.perf_counter()
                        details = batch_details[index] if batch_details is not None else backend.synthesize(segment["text"], path, speech_rate)
                        info = inspect_wav(path)
                        if sample_rate is None:
                            sample_rate = info["sample_rate"]
                            output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                        if info["sample_rate"] != sample_rate:
                            raise ValueError("backend sample rate changed between segments")
                        with wave.open(str(path), "rb") as source:
                            output.writeframes(source.readframes(source.getnframes()))
                        silence_frames = round(sample_rate * segment["pause_ms"] / 1000)
                        output.writeframes(b"\x00\x00" * silence_frames)
                        total_frames += info["frames"] + silence_frames
                        if total_frames > sample_rate * 600:
                            raise ValueError("synthesized audio exceeds ten minutes")
                        segment.update({"synthesis_ms": round((time.perf_counter() - segment_started) * 1000, 3),
                                        "audio_duration_s": info["duration_s"], **(details or {})})
                apply_pcm_gain(joined, self.pcm_gain)
                info = inspect_wav(joined)
                destination = self.output_dir / (uuid.uuid4().hex + ".wav")
                joined.replace(destination)
            result.update({"status": "ok", "audio": str(destination), **info,
                           "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
            if self.cache_size:
                result.update({"cache_capacity": self.cache_size,
                               "cache_hits": sum(bool(x.get("cache_hit")) for x in segments),
                               "cache_misses": sum(not x.get("cache_hit", False) for x in segments),
                               "cache_storage_bytes": backend.bytes_used})
        except (RuntimeError, ValueError, OSError, ImportError, wave.Error, TimeoutError, subprocess.TimeoutExpired) as error:
            result.update({"status": "error", "error": str(error)})
        result["tts_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result

    def _get_task_renderer(self):
        from .cache import SegmentCache
        from .task_render import TaskRenderer
        if self._task_renderer is None:
            backend = self._initialize_backend()
            if isinstance(backend, SegmentCache):
                backend = backend.backend
            self._task_renderer = TaskRenderer(self.output_dir, backend, gain=self.pcm_gain, cache_size=self.cache_size)
        return self._task_renderer

    def synthesize_task(self, text, *, task_type=None, units=None, policy="budget", budget_s=None,
                        speech_rate="normal", turn_id=None, session_id=None, duration_model=None):
        from .duration import DurationPredictor
        from .task_plan import make_plan
        started = time.perf_counter()
        predictor = DurationPredictor(duration_model) if duration_model is not None else DurationPredictor()
        plan = make_plan(text, task_type=task_type, units=units, policy=policy, budget_s=budget_s,
                         predictor=predictor, base_rate=speech_rate)
        planning_ms = round((time.perf_counter() - started) * 1000, 3)
        result = self._get_task_renderer().render(plan, turn_id=turn_id, session_id=session_id)
        result.update(planning_ms=planning_ms, total_task_ms=round((time.perf_counter()-started)*1000, 3))
        return result

    def repeat_units(self, *, session_id, source_turn_id, unit_ids, turn_id, speech_rate=None, duration_model=None):
        from .duration import DurationPredictor
        started = time.perf_counter()
        predictor = DurationPredictor(duration_model) if duration_model is not None else DurationPredictor()
        renderer = self._get_task_renderer()
        plan = renderer.replay_plan(session_id, source_turn_id, unit_ids, predictor, requested_rate=speech_rate)
        result = renderer.render(plan, turn_id=turn_id, session_id=session_id)
        result.update(total_task_ms=round((time.perf_counter()-started)*1000, 3),
                      replay_source_turn_id=source_turn_id, replay_unit_ids=unit_ids)
        return result

    def handle_dialogue(self, event: dict) -> dict:
        if not isinstance(event, dict):
            raise ValueError("dialogue event must be an object")
        action = event.get("action")
        rate = event.get("speech_rate", "normal")
        if action is not None and not isinstance(action, str):
            raise ValueError("action must be a string or null")
        if not isinstance(rate, str) or rate not in {"normal", "slow"}:
            raise ValueError("speech_rate must be normal or slow")
        if action in {"stop", "set_rate"}:
            return {"status": "control", "action": action, "audio": None,
                    "speech_rate": rate, "turn_id": event.get("turn_id")}
        if action == "repeat_units":
            return self.repeat_units(session_id=event.get("session_id"), source_turn_id=event.get("source_turn_id"),
                                     unit_ids=event.get("unit_ids"), turn_id=event.get("turn_id"),
                                     speech_rate=event.get("speech_rate"))
        if action not in {None, "repeat"}:
            raise ValueError("unsupported playback action")
        text = event.get("repeat_text") if action == "repeat" else event.get("reply_text")
        if "prosody_policy" in event:
            return self.synthesize_task(text, task_type=event.get("task_type"), units=event.get("units"),
                policy=event["prosody_policy"], budget_s=event.get("budget_s"), speech_rate=rate,
                turn_id=event.get("turn_id"), session_id=event.get("session_id"))
        return self.synthesize(text, rate, turn_id=event.get("turn_id"))
