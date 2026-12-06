"""Optional resident CPU neural synthesis; model/config must already be local."""
import hashlib
import json
import time
import wave
from pathlib import Path


class PiperBackend:
    name = "piper-onnx-cpu"

    def __init__(self, *, model_path: str | Path, config_path: str | Path | None = None,
                 threads: int = 2, volume: float = 0.8, slow_scale: float = 2.0):
        if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= 16:
            raise ValueError("threads must be an integer between 1 and 16")
        if isinstance(volume, bool) or not isinstance(volume, (int, float)) or not 0 < volume <= 1:
            raise ValueError("volume must be between 0 and 1")
        if isinstance(slow_scale, bool) or not isinstance(slow_scale, (int, float)) or not 1 < slow_scale <= 2:
            raise ValueError("slow_scale must be between 1 and 2")
        started = time.perf_counter()
        model = Path(model_path).resolve()
        config_file = Path(config_path).resolve() if config_path else Path(str(model) + ".json")
        if not model.is_file() or not config_file.is_file():
            raise ValueError("Piper requires existing local model.onnx and model.onnx.json files")
        config_data = json.loads(config_file.read_text(encoding="utf-8"))
        if config_data.get("phoneme_type", "espeak") != "espeak":
            raise ValueError("this offline adapter only accepts local espeak-phoneme models")
        import onnxruntime as ort
        from piper import PiperVoice
        from piper.config import PiperConfig, SynthesisConfig
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
            self.voice = PiperVoice(config=PiperConfig.from_dict(config_data), session=session,
                                    download_dir=model.parent)
        except Exception as error:
            raise RuntimeError("Piper initialization failed: " + str(error)) from error
        self.SynthesisConfig = SynthesisConfig
        self.volume, self.slow_scale, self.threads = volume, slow_scale, threads
        self.model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
        self.config_sha256 = hashlib.sha256(config_file.read_bytes()).hexdigest()
        self.model_load_ms = round((time.perf_counter() - started) * 1000, 3)
        self.first = True

    def synthesize(self, text: str, path: Path, rate: str) -> dict:
        scale = self.voice.config.length_scale * (self.slow_scale if rate == "slow" else 1.0)
        config = self.SynthesisConfig(length_scale=scale, volume=self.volume, normalize_audio=True)
        try:
            with wave.open(str(path), "wb") as output:
                self.voice.synthesize_wav(text, output, syn_config=config)
        except Exception as error:
            raise RuntimeError("Piper synthesis failed: " + str(error)) from error
        details = {"voice": "local-piper-model", "length_scale": scale,
                   "volume": self.volume, "threads": self.threads,
                   "model_sha256": self.model_sha256, "config_sha256": self.config_sha256,
                   "model_load_ms": self.model_load_ms if self.first else 0,
                   "cpu_model_reused": not self.first}
        self.first = False
        return details
