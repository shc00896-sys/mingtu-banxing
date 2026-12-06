"""Optional local native Piper CLI; compatible with the legacy ARMv7 release."""
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path


class PiperCliBackend:
    name = "piper-native-cli"

    def __init__(self, *, executable: str | Path, model_path: str | Path,
                 config_path: str | Path | None = None, data_path: str | Path | None = None,
                 slow_scale: float = 2.0, timeout: float = 120):
        if isinstance(slow_scale, bool) or not isinstance(slow_scale, (int, float)) or not 1 < slow_scale <= 2:
            raise ValueError("slow_scale must be greater than 1 and at most 2")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0 < timeout <= 300:
            raise ValueError("timeout must be greater than 0 and at most 300 seconds")
        self.executable = Path(shutil.which(str(executable)) or executable).resolve()
        self.model = Path(model_path).resolve()
        self.config_file = Path(config_path).resolve() if config_path else Path(str(self.model) + ".json")
        if not self.executable.is_file() or not self.model.is_file() or not self.config_file.is_file():
            raise ValueError("piper-cli requires an existing local executable, ONNX model and config")
        config = json.loads(self.config_file.read_text(encoding="utf-8"))
        if config.get("phoneme_type", "espeak") != "espeak":
            raise ValueError("piper-cli adapter requires a local espeak-phoneme model")
        self.data_path = Path(data_path).resolve() if data_path else self.executable.parent / "espeak-ng-data"
        if not self.data_path.is_dir():
            raise ValueError("piper-cli espeak-ng-data directory is missing")
        self.length_scale = float(config.get("inference", {}).get("length_scale", 1.0))
        if not math.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("invalid model length_scale")
        self.slow_scale, self.timeout = slow_scale, timeout
        self.model_sha256 = hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.config_sha256 = hashlib.sha256(self.config_file.read_bytes()).hexdigest()
        self.executable_sha256 = hashlib.sha256(self.executable.read_bytes()).hexdigest()

    def synthesize_batch(self, segments: list[dict], folder: Path, rate: str) -> list[dict]:
        return self._render([(item["text"], folder / f"part-{index}.wav")
                             for index, item in enumerate(segments)], rate)

    def synthesize(self, text: str, path: Path, rate: str) -> dict:
        return self._render([(text, path)], rate)[0]

    def synthesize_scaled_batch(self, segments: list[dict], folder: Path, scale: float) -> list[dict]:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 1 <= scale <= 2:
            raise ValueError("task scale must be finite and in [1,2]")
        return self._render([(item["text"], folder / f"part-{index}.wav")
                             for index, item in enumerate(segments)], "normal", scale_factor=scale)

    def _render(self, items: list[tuple[str, Path]], rate: str, *, scale_factor=None) -> list[dict]:
        scale = self.length_scale * (scale_factor if scale_factor is not None else self.slow_scale if rate == "slow" else 1)
        payload = "".join(json.dumps({"text": text, "output_file": str(path.resolve())},
                                     ensure_ascii=False) + "\n" for text, path in items)
        started = time.perf_counter()
        process = subprocess.run(
            [str(self.executable), "--model", str(self.model), "--config", str(self.config_file),
             "--espeak_data", str(self.data_path), "--length_scale", str(scale),
             "--sentence_silence", "0", "--json-input"],
            input=payload.encode("utf-8"), capture_output=True, timeout=self.timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        if process.returncode:
            raise RuntimeError("Piper native CLI failed: " + process.stderr.decode("utf-8", errors="replace")[-1600:])
        if any(not path.is_file() for _, path in items):
            raise RuntimeError("Piper native CLI did not produce every requested segment")
        return [{"voice": "local-piper-model", "length_scale": scale,
                 "model_sha256": self.model_sha256, "config_sha256": self.config_sha256,
                 "executable_sha256": self.executable_sha256,
                 "batch_subprocess_ms": elapsed if index == 0 else 0,
                 "cpu_model_reused_within_request": index > 0,
                 "resident_across_requests": False}
                for index in range(len(items))]
