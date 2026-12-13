"""Offline speaker enrollment and verification using local voiceprint templates."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np

from paralinguistics.frontend import kaldi_log_fbank, subtract_mean


SAMPLE_RATE = 16000
MIN_SAMPLES = SAMPLE_RATE // 5


# WeSpeaker 官方 infer_onnx.py:compute_fbank 的参数（Hamming、Nyquist、snip_edges）
FBANK_PARAMS = {
    "num_bins": 80,
    "frame_length_ms": 25.0,
    "frame_shift_ms": 10.0,
    "low_freq": 20.0,
    "high_freq": None,
    "window": "hamming",
    "preemph": 0.97,
    "remove_dc_offset": True,
    "snip_edges": True,
    "int16_scale": True,
}
# 指纹由参数派生：改任一参数（窗型、采样率、边沿处理…）都会让旧模板明确失效
_FRONTEND_HASH = hashlib.sha1(
    json.dumps(FBANK_PARAMS, sort_keys=True).encode("utf-8")
).hexdigest()[:8]
FRONTEND_NAME = f"kaldi-fbank80-hamming-{_FRONTEND_HASH}"
MFCC_BACKEND_NAME = "mfcc-40d"


def read_pcm16_float(wav):
    """Read a local path or complete 16 kHz mono 16-bit PCM WAV as float32 in [-1, 1]."""
    if isinstance(wav, np.ndarray):
        return wav.astype(np.float32, copy=False)
    from io import BytesIO

    source = BytesIO(wav) if isinstance(wav, bytes) else str(wav)
    with wave.open(source, "rb") as stream:
        wav_format = (
            stream.getframerate(),
            stream.getnchannels(),
            stream.getsampwidth(),
            stream.getcomptype(),
        )
        if wav_format != (SAMPLE_RATE, 1, 2, "NONE"):
            raise ValueError("Expected 16 kHz, mono, 16-bit PCM WAV")
        frames = stream.getnframes()
        pcm = stream.readframes(frames)
    if len(pcm) != 2 * frames:
        raise ValueError("WAV data is truncated")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def _mel_filterbank(sample_rate, n_fft, n_mels=26, f_min=80.0, f_max=7600.0):
    def hz_to_mel(hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def _dct_matrix(n_mels, n_mfcc):
    n = np.arange(n_mels, dtype=np.float32)
    k = np.arange(1, n_mfcc + 1, dtype=np.float32)[:, None]  # skip C0 (energy)
    return np.cos(math.pi * k * (n + 0.5) / n_mels) * math.sqrt(2.0 / n_mels)


_FBANK = _mel_filterbank(SAMPLE_RATE, 512, n_mels=26)
_DCT = _dct_matrix(26, 20)
_HAMMING = np.hamming(400).astype(np.float32)


def extract_fbank80(waveform):
    """Extract utterance-CMVN 80-dim log-mel Fbank features for WeSpeaker ONNX.

    Matches WeSpeaker's own ONNX inference code (``bin/infer_onnx.py:
    compute_fbank``): 16-bit amplitude scale, ``kaldi.fbank`` with the Hamming
    window and torchaudio/Kaldi defaults (20 Hz–Nyquist, snip_edges=true,
    DC offset removal, FLT_EPSILON log floor), then per-dimension CMN.
    The previous hand-rolled version used an HTK Mel scale and a 1e-6 floor,
    which raised impostor scores on clean speech (0.27 vs 0.11); see
    README「声纹前端对齐」 for the measured comparison.
    """
    if waveform.size < MIN_SAMPLES or np.ptp(waveform) == 0:
        return None
    features = kaldi_log_fbank(waveform, sample_rate=SAMPLE_RATE, **FBANK_PARAMS)
    if features.shape[0] == 0:
        return None
    return subtract_mean(features)


class OnnxSpeakerEmbedder:
    """Extract L2-normalized speaker embeddings using a WeSpeaker ONNX model."""

    def __init__(self, model_path, num_threads=1):
        import onnxruntime as ort

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing speaker ONNX model: {model_path}")
        if num_threads < 1:
            raise ValueError("Expected at least one inference thread")
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        ort.disable_telemetry_events()
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def extract(self, waveform):
        fbank = extract_fbank80(waveform)
        if fbank is None:
            return None
        emb = self.session.run([self.output_name], {self.input_name: fbank[None, :, :]})[0].reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm <= 0.0 or not np.isfinite(norm):
            return None
        return (emb / norm).astype(np.float32)


def extract_speaker_embedding(waveform):
    """Extract an L2-normalized 40-D MFCC mean+std speaker embedding."""
    if waveform.size < MIN_SAMPLES or np.ptp(waveform) == 0:
        return None

    # Pre-emphasis
    emphasized = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])
    frame_len = 400
    hop_len = 160
    if emphasized.size < frame_len:
        return None

    num_frames = 1 + (emphasized.size - frame_len) // hop_len
    indices = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * hop_len
    frames = emphasized[indices] * _HAMMING[None, :]

    # Keep active speech frames (>= 1% of peak frame energy)
    energies = np.mean(frames * frames, axis=1)
    peak_energy = float(energies.max())
    if peak_energy <= 0.0:
        return None
    active = frames[energies >= 0.01 * peak_energy]
    if active.shape[0] < 5:
        active = frames

    spectrum = np.fft.rfft(active, n=512, axis=1)
    power = (np.abs(spectrum) ** 2) / 512.0
    mel_energies = np.maximum(power @ _FBANK.T, 1e-10)
    log_mel = np.log(mel_energies)
    mfcc = log_mel @ _DCT.T  # shape: (T, 20)

    mean = mfcc.mean(axis=0)
    std = mfcc.std(axis=0)
    emb = np.concatenate([mean, std]).astype(np.float32)
    norm = float(np.linalg.norm(emb))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return emb / norm


class SpeakerRegistry:
    """Manage local enrolled speaker centroids and verify utterances."""

    def __init__(self, registry_path=None, model_path=None, num_threads=1):
        self.registry_path = Path(registry_path) if registry_path else None
        self.embedder = OnnxSpeakerEmbedder(model_path, num_threads=num_threads) if model_path else None
        self.backend = "onnx" if self.embedder is not None else "mfcc"
        self.frontend = FRONTEND_NAME if self.embedder is not None else MFCC_BACKEND_NAME
        self.speakers = {}
        if self.registry_path and self.registry_path.is_file():
            self.load(self.registry_path)

    def _extract(self, waveform):
        if self.embedder is not None:
            return self.embedder.extract(waveform)
        return extract_speaker_embedding(waveform)

    def load(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        saved_backend = data.get("backend", "mfcc")
        if saved_backend != self.backend:
            raise ValueError(
                f"Registry backend mismatch: file uses '{saved_backend}', current configuration uses '{self.backend}'"
            )
        saved_frontend = data.get("frontend")
        if saved_frontend != self.frontend:
            raise ValueError(
                "Registry feature frontend mismatch: "
                f"file uses {saved_frontend!r}, current build uses {self.frontend!r}. "
                "Templates computed with the old spk frontend are not comparable; "
                "re-enroll with the current version (see README「声纹前端对齐」)."
            )
        self.speakers = {}
        for speaker_id, info in data.get("speakers", {}).items():
            vec = np.asarray(info["centroid"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                self.speakers[speaker_id] = vec / norm

    def save(self, path=None):
        target = Path(path) if path else self.registry_path
        if target is None:
            raise ValueError("No registry path specified")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": self.backend,
            "frontend": self.frontend,
            "speakers": {
                speaker_id: {"centroid": vec.tolist()}
                for speaker_id, vec in sorted(self.speakers.items())
            },
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def enroll(self, speaker_id, wavs):
        if not speaker_id or speaker_id == "unknown":
            raise ValueError("Speaker ID must be non-empty and not 'unknown'")
        embeddings = []
        for wav in wavs:
            waveform = read_pcm16_float(wav)
            emb = self._extract(waveform)
            if emb is None:
                raise ValueError(f"Audio too short or silent for enrollment: {wav}")
            embeddings.append(emb)
        if not embeddings:
            raise ValueError("At least one WAV is required for enrollment")
        centroid = np.mean(np.stack(embeddings, axis=0), axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 0.0:
            raise ValueError("Failed to compute non-zero speaker centroid")
        self.speakers[speaker_id] = (centroid / norm).astype(np.float32)
        if self.registry_path is not None:
            self.save()
        return self.speakers[speaker_id]

    def identify(self, wav_or_waveform, threshold=0.85):
        if not self.speakers:
            return "unknown", None
        waveform = read_pcm16_float(wav_or_waveform)
        emb = self._extract(waveform)
        if emb is None:
            return "unknown", None

        best_speaker = "unknown"
        best_score = -1.0
        for speaker_id, centroid in self.speakers.items():
            score = float(np.dot(emb, centroid))
            if score > best_score:
                best_score = score
                best_speaker = speaker_id

        clamped = max(0.0, min(1.0, best_score))
        if clamped < threshold:
            return "unknown", round(clamped, 4)
        return best_speaker, round(clamped, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll_p = subparsers.add_parser("enroll", help="Enroll a speaker from one or more WAVs")
    enroll_p.add_argument("--registry", required=True, type=Path)
    enroll_p.add_argument("--speaker", required=True)
    enroll_p.add_argument("--speaker-model", default=None, type=Path)
    enroll_p.add_argument("--threads", default=1, type=int)
    enroll_p.add_argument("wav", nargs="+", type=Path)

    ident_p = subparsers.add_parser("identify", help="Identify speaker for WAV files")
    ident_p.add_argument("--registry", required=True, type=Path)
    ident_p.add_argument("--speaker-model", default=None, type=Path)
    ident_p.add_argument("--threads", default=1, type=int)
    ident_p.add_argument("--threshold", default=0.85, type=float)
    ident_p.add_argument("wav", nargs="+", type=Path)

    list_p = subparsers.add_parser("list", help="List enrolled speakers")
    list_p.add_argument("--registry", required=True, type=Path)
    list_p.add_argument("--speaker-model", default=None, type=Path)

    args = parser.parse_args()
    registry = SpeakerRegistry(
        args.registry,
        model_path=getattr(args, "speaker_model", None),
        num_threads=getattr(args, "threads", 1),
    )

    if args.command == "enroll":
        registry.enroll(args.speaker, args.wav)
        print(json.dumps({"enrolled": args.speaker, "total_speakers": len(registry.speakers)}))
    elif args.command == "identify":
        for wav in args.wav:
            speaker, conf = registry.identify(wav, threshold=args.threshold)
            print(json.dumps({"wav": str(wav), "speaker": speaker, "speaker_confidence": conf}))
    elif args.command == "list":
        print(json.dumps({"speakers": sorted(registry.speakers.keys())}))


if __name__ == "__main__":
    main()
