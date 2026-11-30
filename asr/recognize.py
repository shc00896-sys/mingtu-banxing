"""Decode a saved PCM WAV with the course WeNet attention baseline."""

import argparse
import json
import pickle
import sys
import time
import unicodedata
import uuid
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi
import yaml


REPO = Path(__file__).resolve().parents[1]
DEFAULT_S1 = REPO / "speech" / "语音识别" / "wenet_expri" / "examples" / "s1"
SAMPLE_RATE = 16_000
DECODERS = ("attention", "ctc_greedy")
# Seven 25 ms frames with 10 ms shifts are needed by the two subsampling layers.
MIN_SAMPLES = 400 + 6 * 160


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("需要 16 kHz、单声道、16 位 PCM WAV")
        frames = wav.getnframes()
        data = wav.readframes(frames)
    if len(data) != frames * 2:
        raise ValueError("WAV 数据不完整")
    return np.frombuffer(data, dtype="<i2")


def normalize_spoken(text):
    return "".join(c for c in text.casefold() if not c.isspace() and not unicodedata.category(c).startswith("P"))


def matches_wake(event, phrase):
    """The fallback expects the whole endpointed utterance to be the configured phrase."""
    expected = normalize_spoken(phrase)
    if not expected:
        raise ValueError("唤醒短语不能为空")
    return event["status"] == "ok" and normalize_spoken(event["text"]) == expected


class WenetRecognizer:
    """Load the fixed course model once and reuse it for multiple turns."""

    def __init__(self, s1=DEFAULT_S1):
        s1 = Path(s1).resolve()
        model_dir = s1 / "pkd"
        weights = model_dir / "avg_20.pt"
        with weights.open("rb") as f:
            if f.read(45).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("avg_20.pt 仍是 Git LFS 指针，请先获取权重")

        # Use the WeNet sources at the same revision as the supplied weights.
        sys.path.insert(0, str(s1))
        try:
            from wenet.transformer.asr_model import init_asr_model
        finally:
            sys.path.remove(str(s1))

        config = yaml.safe_load((model_dir / "train.yaml").read_text(encoding="utf-8"))
        config["cmvn_file"] = str(s1 / config["cmvn_file"])
        self.model = init_asr_model(config)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval()
        vocab = (s1 / "data" / "lang_char.txt").read_text(encoding="utf-8").splitlines()
        self.tokens = {int(index): token for token, index in (line.split() for line in vocab)}

    @torch.inference_mode()
    def _transcribe(self, pcm, decoder):
        # Kaldi fbank in the supplied decoder consumes the signed-16-bit amplitude scale.
        wave_tensor = torch.from_numpy(pcm.astype(np.float32)).unsqueeze(0)
        features = kaldi.fbank(wave_tensor, num_mel_bins=80, dither=0.0,
                               energy_floor=0.0, sample_frequency=SAMPLE_RATE)
        lengths = torch.tensor([features.size(0)], dtype=torch.long)
        batch = features.unsqueeze(0)
        if decoder == "ctc_greedy":
            ids = self.model.ctc_greedy_search(batch, lengths, decoding_chunk_size=-1)[0]
        else:
            ids = self.model.recognize(batch, lengths, beam_size=10, decoding_chunk_size=-1)[0].tolist()
        chars = []
        for token_id in ids:
            if token_id == self.model.eos:
                break
            chars.append(self.tokens[token_id])
        return "".join(chars)

    def recognize_wav(self, audio, turn_id, *, decoder="attention"):
        """Return the B → A/C/D event. asr_ms starts before reading the WAV."""
        start = time.perf_counter()
        result = {"turn_id": turn_id, "audio": Path(audio).as_posix(), "decoder": decoder, "text": ""}
        try:
            if decoder not in DECODERS:
                raise ValueError(f"未知解码方式 {decoder}")
            pcm = read_pcm(audio)
            result["audio_seconds"] = round(len(pcm) / SAMPLE_RATE, 6)
            if not len(pcm):
                result.update(status="empty", reason="no_samples")
            elif len(pcm) < MIN_SAMPLES:
                result.update(status="no_speech", reason="too_short")
            elif not pcm.any():
                result.update(status="no_speech", reason="digital_silence")
            else:
                result["text"] = self._transcribe(pcm, decoder)
                if result["text"]:
                    result["status"] = "ok"
                else:
                    result.update(status="no_speech", reason="decoder_empty")
        except (OSError, EOFError, wave.Error, ValueError, RuntimeError) as exc:
            result.update(status="error", error=str(exc) or type(exc).__name__)
        result["asr_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return result


def main():
    parser = argparse.ArgumentParser(description="用课程 WeNet 在 CPU 上识别一段 WAV")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--turn-id", default=None)
    parser.add_argument("--s1", type=Path, default=DEFAULT_S1, help="课程 wenet_expri/examples/s1 目录")
    parser.add_argument("--threads", type=int, default=2, help="CPU 推理线程数")
    parser.add_argument("--decoder", choices=DECODERS, default="attention")
    parser.add_argument("--wake-phrase", help="将该段 WAV 作为独立短口令检测，输出 wake_detected")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads 必须大于零")
    if args.turn_id is not None and not args.turn_id.strip():
        parser.error("--turn-id 不能为空")
    if args.wake_phrase is not None and not normalize_spoken(args.wake_phrase):
        parser.error("--wake-phrase 不能为空")
    turn_id = args.turn_id or uuid.uuid4().hex
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    try:
        recognizer = WenetRecognizer(args.s1)
    except (ImportError, OSError, EOFError, KeyError, RuntimeError, ValueError, yaml.YAMLError, pickle.UnpicklingError) as exc:
        event = {"turn_id": turn_id, "audio": args.wav.as_posix(), "text": "",
                 "status": "error", "error": str(exc) or type(exc).__name__}
    else:
        load_ms = round((time.perf_counter() - start) * 1000, 2)
        event = recognizer.recognize_wav(args.wav, turn_id, decoder=args.decoder)
        event["model_load_ms"] = load_ms
    if args.wake_phrase is not None:
        event["wake_detected"] = matches_wake(event, args.wake_phrase)
    sys.stdout.buffer.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
    return 2 if event["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
