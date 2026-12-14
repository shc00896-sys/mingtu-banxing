"""Public file-replay subset of the R2 resident command recognizer (P0 and P3 only)."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import wave

from asr.audio_contract import MIN_SAMPLES, read_pcm
from asr.pi.onnx_backend import OnnxRecognizer
from asr.wake_stream import WakeAsrAdapter, load_config

HERE = Path(__file__).resolve().parent
ASR = HERE.parents[1]
VERSIONS = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))


def verified(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(buf)
    if digest.hexdigest() != expected:
        raise ValueError(f"R2 asset mismatch: {path.name}")
    return path


class SenseWorker:
    """One serial child per recognizer. Keep the two native runtimes in separate processes."""

    def __init__(self, config):
        directory = Path(os.path.abspath(config["sense"]))
        model = verified(directory / "model.int8.onnx", VERSIONS["sense_model_sha256"])
        tokens = verified(directory / "tokens.txt", VERSIONS["tokens_sha256"])
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        self.native = bool(config.get("native_worker"))
        if self.native != bool(config.get("native_lib")):
            raise ValueError("native_worker and native_lib must be supplied together")
        if self.native:
            binary = Path(config["native_worker"]).absolute()
            libraries = Path(config["native_lib"]).absolute()
            verified(binary, VERSIONS["service_build"]["sha256"])
            for name, digest in VERSIONS["native_libraries"].items():
                verified(libraries / name, digest)
            env["LD_LIBRARY_PATH"] = str(libraries)
            command = [str(binary), str(model), str(tokens)]
        else:
            if config.get("sense_lib"):
                env["PYTHONPATH"] = os.path.abspath(config["sense_lib"])
            command = [sys.executable, "-B", "-u", "-m", "asr.pi.p3.desktop", str(directory)]
        self.proc = subprocess.Popen(
            command, cwd=ASR.parent, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, encoding="utf-8", errors="strict",
        )
        try:
            if not self.reply().get("ready"):
                raise RuntimeError("SenseVoice not ready")
        except BaseException:
            self.close()
            raise

    def reply(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("SenseVoice worker exited")
        result = json.loads(line)
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError("SenseVoice command failed")
        return result

    def recognize(self, path):
        path = os.path.abspath(path)
        if self.native and any(mark in path for mark in ("\r", "\n")):
            raise ValueError("unexpected line break in audio path")
        self.proc.stdin.write((path if self.native else json.dumps(path)) + "\n")
        self.proc.stdin.flush()
        text = self.reply().get("text")
        if not isinstance(text, str):
            raise RuntimeError("No text in SenseVoice response")
        return text

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


class Candidate:
    """Expose the same event boundary as R2. The caller owns the input frames."""

    def __init__(self, config, route):
        if route not in ("P0", "P3"):
            raise ValueError("choose P0 or P3 explicitly")
        self.route = route
        self.config = load_config(ASR / "wake_config_trained.json")
        self.wenet = OnnxRecognizer(config["model"])
        self.sense = SenseWorker(config) if route == "P3" else None

    def close(self):
        if self.sense is not None:
            self.sense.close()
            self.sense = None

    def adapter(self, directory, session):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
            raise ValueError("invalid session ID")
        recognizer = self.wenet if self.route == "P0" else self
        return WakeAsrAdapter(self.config, directory, session, recognizer, wake_head=self.wenet)

    def recognize_wav(self, audio, turn_id, *, decoder="attention"):
        if self.route == "P0" or decoder == "ctc_greedy":
            return self.wenet.recognize_wav(audio, turn_id, decoder=decoder)
        start = time.perf_counter()
        result = dict(audio=str(audio), turn_id=turn_id, decoder="sensevoice_int8",
                      status="ok", text="")
        try:
            pcm = read_pcm(audio)
            result["audio_seconds"] = len(pcm) / 16000
            if not len(pcm):
                result.update(status="empty", reason="no_samples")
            elif len(pcm) < MIN_SAMPLES or not pcm.any():
                result.update(status="no_speech",
                              reason="too_short" if len(pcm) < MIN_SAMPLES else "digital_silence")
            elif decoder != "attention" or self.sense is None:
                raise ValueError("invalid decoder or closed recognizer")
            else:
                text = self.sense.recognize(audio)
                if text.strip():
                    result["text"] = text
                else:
                    result.update(status="no_speech", reason="decoder_empty")
        except (OSError, EOFError, ValueError, RuntimeError, wave.Error) as exc:
            result.update(status="error", text="", error=type(exc).__name__)
        result["asr_ms"] = round((time.perf_counter() - start) * 1000, 3)
        return result
