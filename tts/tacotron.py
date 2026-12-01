"""Course Tacotron 2 CPU adapter with modern librosa waveform reconstruction.

Uses the original model and checkpoint, without editing course source files.
Run this backend in its own worker process to isolate legacy top-level imports.
"""
import argparse
import contextlib
import importlib
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

COURSE_ROOT = Path(__file__).resolve().parents[1] / "speech" / "语音合成" / "tacotron2"


class _TacotronCPU:
    name = "course-tacotron2-cpu"

    def __init__(self, *, checkpoint: str | Path | None = None, threads: int = 2,
                 seed: int = 20261201, griffin_lim_iterations: int = 50,
                 max_decoder_steps: int = 300):
        started = time.perf_counter()
        import numpy as np
        import torch
        import librosa
        from pypinyin import lazy_pinyin, Style
        self.np, self.torch, self.librosa = np, torch, librosa
        self.lazy_pinyin, self.Style = lazy_pinyin, Style
        self.seed = seed
        self.griffin_lim_iterations = griffin_lim_iterations
        torch.set_num_threads(threads)
        # Isolate this backend from ASR by running the JSONL entrypoint separately.
        existing = sys.modules.get("common")
        if existing and getattr(existing, "__file__", None) and not str(existing.__file__).startswith(str(COURSE_ROOT)):
            raise RuntimeError("course common module conflicts with another package; use a separate TTS worker")
        sys.path.insert(0, str(COURSE_ROOT))
        with contextlib.redirect_stdout(sys.stderr):
            loader = importlib.import_module("tacotron2.loader")
            text_module = importlib.import_module("tacotron2.text")
            symbols = loader.symbols
            try:
                parser = loader.parse_tacotron2_args(argparse.ArgumentParser(), add_help=False)
            finally:
                loader.symbols = symbols
            args = parser.parse_args([])
            args.max_decoder_steps = max_decoder_steps
            self.model = loader.get_tacotron2_model(args, 1, is_training=False)
            self.checkpoint = Path(checkpoint) if checkpoint else COURSE_ROOT / "logs" / "checkpoint_latest.pt"
            if not self.checkpoint.is_file() or self.checkpoint.stat().st_size < 1000:
                raise RuntimeError("course checkpoint is missing or still a Git LFS pointer")
            state = torch.load(str(self.checkpoint), map_location="cpu", weights_only=True)
            self.model.load_state_dict({k.removeprefix("module."): v for k, v in state["model"].items()})
            self.model.eval()
        self.epoch = state.get("epoch")
        self.text_to_sequence = text_module.text_to_sequence
        # Same 80-bin Slaney mel basis and pseudoinverse as the course adapter.
        basis = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=50, fmax=7600)
        self.inverse_mel = np.linalg.pinv(basis)
        self.model_load_ms = round((time.perf_counter() - started) * 1000, 3)
        self._first = True

    def synthesize(self, text: str, path: Path, rate: str) -> dict:
        np, torch, librosa = self.np, self.torch, self.librosa
        torch.manual_seed(self.seed)
        # Training metadata uses ASCII punctuation and explicit neutral-tone 5.
        phonetic_text = text.translate(str.maketrans({"。": ".", "，": ",", "！": "!",
                                                      "？": "?", "；": ";", "：": ":", "、": ","}))
        pinyin = " ".join(self.lazy_pinyin(phonetic_text, style=self.Style.TONE3,
                                          neutral_tone_with_five=True))
        sequence = self.text_to_sequence(pinyin, 0, ["basic_cleaners"])
        if len(sequence) < 2:
            raise ValueError("Tacotron input contains no supported symbols")
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            inputs = torch.tensor([sequence], dtype=torch.long)
            lengths = torch.tensor([len(sequence)], dtype=torch.int32)
            encoded = self.model.encoder(self.model.embedding(inputs).transpose(1, 2), lengths)
            before, _, _, mel_lengths = self.model.decoder.infer(encoded, lengths)
            length = int(mel_lengths[0])
            if length <= 0 or before.shape[2] >= self.model.decoder.max_decoder_steps * self.model.decoder.n_frames_per_step:
                raise RuntimeError("Tacotron failed to finish before the decoder limit")
            mel = (before + self.model.postnet(before))[0].cpu().numpy()
        mel = mel[:, :length]
        if not np.isfinite(mel).all():
            raise RuntimeError("Tacotron produced nonfinite mel values")
        magnitude = np.maximum(self.inverse_mel @ np.exp(mel), 1e-10) ** 1.5
        samples = librosa.griffinlim(magnitude, n_iter=self.griffin_lim_iterations,
                                    hop_length=256, win_length=1024, n_fft=1024,
                                    momentum=0.0, random_state=self.seed)
        from scipy.signal import lfilter
        samples = lfilter([1], [1, -0.97], samples)
        if rate == "slow":
            samples = librosa.effects.time_stretch(samples, rate=0.8)
        peak = float(np.max(np.abs(samples)))
        if not np.isfinite(peak) or peak == 0:
            raise RuntimeError("Tacotron produced invalid waveform")
        pcm = (np.clip(samples / peak, -1, 1) * 26214).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
            output.writeframes(pcm.tobytes())
        details = {"pinyin": pinyin, "mel_frames": length, "checkpoint_epoch": self.epoch,
                   "model_load_ms": self.model_load_ms if self._first else 0,
                   "slow_method": "librosa time_stretch rate=0.8" if rate == "slow" else None}
        self._first = False
        return details


class TacotronBackend:
    """A bounded subprocess contains legacy imports, CPU stalls and model failures."""
    name = "course-tacotron2-cpu"

    def __init__(self, *, python: str | None = None, checkpoint: str | Path | None = None,
                 timeout: float = 45, threads: int = 2, max_decoder_steps: int = 300):
        self.python = python or sys.executable
        self.timeout = timeout
        self.options = {"checkpoint": str(checkpoint) if checkpoint else None,
                        "threads": threads, "max_decoder_steps": max_decoder_steps}

    def synthesize(self, text: str, path: Path, rate: str) -> dict:
        request = {"text": text, "path": str(path), "rate": rate, "options": self.options}
        process = subprocess.run(
            [self.python, "-B", "-m", "tts.tacotron_worker"],
            input=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            capture_output=True, timeout=self.timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if process.returncode:
            raise RuntimeError("Tacotron worker failed: " + process.stderr.decode("utf-8", errors="replace")[-2000:])
        details = json.loads(process.stdout.decode("utf-8"))
        return {**details, "process_mode": "fresh worker per segment", "timeout_s": self.timeout}
