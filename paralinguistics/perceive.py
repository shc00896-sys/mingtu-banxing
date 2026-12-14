"""Run the offline C-role emotion baseline on a shared WAV."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
import wave

import numpy as np
import onnxruntime as ort

from paralinguistics.speaker import SpeakerRegistry


SAMPLE_RATE = 16000
MIN_SAMPLES = SAMPLE_RATE // 5


def read_waveform(wav):
    """Read a local path or an entire 16 kHz mono PCM16 WAV."""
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


class Emotion2VecPerception:
    """Load once, then return a perception dictionary for each utterance."""

    def __init__(
        self,
        model_dir,
        emotion_threshold=0.75,
        num_threads=1,
        speaker_registry=None,
        speaker_model=None,
        speaker_threshold=0.85,
        emotion_enabled=True,
    ):
        """``emotion_enabled=False`` skips the 355 MB emotion model entirely.

        On a Raspberry Pi the emotion transformer is by far the most expensive
        part (see docs/pi-deploy.md); running speaker-only keeps the turn
        responsive and returns ``emotion="unknown"``, which D renders with its
        neutral wording.
        """
        if not 0.0 <= emotion_threshold <= 1.0:
            raise ValueError("Emotion threshold must be between 0 and 1")
        if not 0.0 <= speaker_threshold <= 1.0:
            raise ValueError("Speaker threshold must be between 0 and 1")
        if num_threads < 1:
            raise ValueError("Expected at least one inference thread")
        if not emotion_enabled:
            if speaker_registry is None:
                raise ValueError("emotion_enabled=False needs a speaker registry, otherwise nothing is produced")
            self.labels = []
            self.session = None
            self.input_name = None
            self.output_name = None
            self.emotion_enabled = False
            self.emotion_threshold = emotion_threshold
            self.speaker_threshold = speaker_threshold
            self.speaker_registry = (
                speaker_registry
                if isinstance(speaker_registry, SpeakerRegistry)
                else SpeakerRegistry(speaker_registry, model_path=speaker_model,
                                     num_threads=num_threads)
            )
            return
        self.emotion_enabled = True
        model_dir = Path(model_dir)
        labels = (model_dir / "labels.txt").read_text(encoding="utf-8").split()
        self.labels = [label.rsplit("/", 1)[-1] for label in labels]
        model = model_dir / "emotion2vec_plus_base.onnx"
        if not model.is_file():
            raise FileNotFoundError(f"Missing emotion2vec ONNX model: {model}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        ort.disable_telemetry_events()
        self.session = ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.emotion_threshold = emotion_threshold
        self.speaker_threshold = speaker_threshold
        if speaker_registry is None or isinstance(speaker_registry, SpeakerRegistry):
            self.speaker_registry = speaker_registry
        else:
            self.speaker_registry = SpeakerRegistry(
                speaker_registry, model_path=speaker_model, num_threads=num_threads
            )

    def predict(self, wav):
        started = perf_counter()
        waveform = read_waveform(wav)
        emotion = "unknown"
        model_emotion = None
        score = None
        speaker = "unknown"
        speaker_confidence = None
        if (getattr(self, "emotion_enabled", True) and waveform.size >= MIN_SAMPLES
                and np.ptp(waveform) > 0):
            scores = self.session.run(
                [self.output_name], {self.input_name: waveform[None, :]}
            )[0].reshape(-1)
            if scores.size != len(self.labels) or not np.isfinite(scores).all():
                raise ValueError("Invalid model scores or incompatible label file")
            index = int(scores.argmax())
            model_emotion = self.labels[index]
            score = float(scores[index])
            if score >= self.emotion_threshold and model_emotion not in {"other", "<unk>"}:
                emotion = model_emotion
        if (self.speaker_registry is not None and waveform.size >= MIN_SAMPLES
                and np.ptp(waveform) > 0):
            speaker, speaker_confidence = self.speaker_registry.identify(
                waveform, threshold=self.speaker_threshold
            )
        return {
            "emotion": emotion,
            "emotion_confidence": score,
            "speaker": speaker,
            "speaker_confidence": speaker_confidence,
            "model_emotion": model_emotion,
            "latency_ms": round((perf_counter() - started) * 1000, 2),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--emotion-threshold", default=0.75, type=float)
    parser.add_argument("--speaker-registry", default=None, type=Path)
    parser.add_argument("--speaker-model", default=None, type=Path)
    parser.add_argument("--speaker-threshold", default=0.85, type=float)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--no-emotion", action="store_true",
                        help="只做声纹，不加载情绪模型（板端省 ~355 MB 与每轮数秒）")
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        detector = Emotion2VecPerception(
            args.model_dir,
            emotion_threshold=args.emotion_threshold,
            num_threads=args.threads,
            speaker_registry=args.speaker_registry,
            speaker_model=args.speaker_model,
            speaker_threshold=args.speaker_threshold,
            emotion_enabled=not args.no_emotion,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    for wav in args.wav:
        try:
            result = detector.predict(wav)
        except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
            parser.exit(1, f"{wav}: {exc or 'invalid or truncated WAV'}\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
