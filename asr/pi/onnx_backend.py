"""32-bit CPU backend for the frozen wake configurations and default attention beam decoder."""

import itertools
import json
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

from asr.audio_contract import MIN_SAMPLES, SAMPLE_RATE, read_pcm
from asr.pi.deploy import HEAD_SHA, MODEL_SHA, verified_files


def log_ctc(probs, labels):
    if not labels:
        return float(probs[:, 0].sum())
    columns = np.zeros(2 * len(labels) + 1, dtype=np.intp)
    columns[1::2] = labels
    values = np.full(len(columns), -np.inf)
    values[0] = 0
    can_skip = (columns[2:] != 0) & (columns[2:] != columns[:-2])
    for frame in probs:
        nxt = values.copy()
        nxt[1:] = np.logaddexp(nxt[1:], values[:-1])
        nxt[2:] = np.logaddexp(nxt[2:], np.where(can_skip, values[:-2], -np.inf))
        values = nxt + frame[columns]
    return max(-160.0, float(np.logaddexp(values[-2], values[-1])))


def top_k(values, k):
    subset = np.argpartition(-values, k - 1, axis=-1)[..., :k]
    chosen = np.take_along_axis(values, subset, axis=-1)
    order = np.argsort(-chosen, axis=-1, kind="stable")
    return np.take_along_axis(subset, order, axis=-1)


class OnnxRecognizer:
    def __init__(self, directory):
        directory = Path(directory)
        spec = json.loads((directory / "model.json").read_text("utf8"))
        if (
            spec["schema"],
            spec["source_wenet"],
            spec["source_wake"],
            spec["beam"],
        ) != (1, MODEL_SHA, HEAD_SHA, 10):
            raise ValueError("导出清单与冻结基线不符")
        files = spec["files"]
        if (
            set(files)
            != {
                "encoder.onnx",
                "decoder.onnx",
                "frontend.npz",
                "tokens.json",
                "wake.json",
            }
            or files["wake.json"] != HEAD_SHA
        ):
            raise ValueError("导出清单缺项或唤醒参数有变动")
        verified_files(directory, files)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        # Disable thread spinning on a shared Pi.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.encoder = ort.InferenceSession(
            str(directory / "encoder.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.decoder = ort.InferenceSession(
            str(directory / "decoder.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        with np.load(directory / "frontend.npz", allow_pickle=False) as f:
            self.window = f["window"]
            self.mel = f["mel"]
        self.tokens = {
            int(k): v
            for k, v in json.loads(
                (directory / "tokens.json").read_text("utf8")
            ).items()
        }
        self.sos, self.eos = spec["sos"], spec["eos"]
        self.weights = json.loads((directory / "wake.json").read_text("utf8"))
        self.threshold = self.weights["threshold"]
        ids = {v: k for k, v in self.tokens.items()}
        self.targets = [
            [ids[c] for c in s]
            for s in ("小途小途", "小图小图", "小图小途", "小途小图")
        ]
        self.peak_ids = ([ids["小"]], [ids["途"], ids["图"]])

    def features(self, pcm):
        frames = np.lib.stride_tricks.sliding_window_view(pcm.astype(np.float32), 400)[
            ::160
        ].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        previous = np.concatenate((frames[:, :1], frames[:, :-1]), axis=1)
        frames = (frames - np.float32(0.97) * previous) * self.window
        spec = np.fft.rfft(frames, n=512)
        power = np.abs(spec).astype(np.float32) ** 2
        return np.log(np.maximum(power @ self.mel.T, np.finfo(np.float32).eps))

    def encode(self, pcm):
        if len(pcm) < MIN_SAMPLES:
            raise ValueError("音频不足以产生七帧 fbank")
        memory, probs = self.encoder.run(None, {"feat": self.features(pcm)[None]})
        return memory, probs[0]

    def text(self, tokens):
        chars = []
        for index in tokens:
            if index == self.eos:
                break
            chars.append(self.tokens[int(index)])
        return "".join(chars)

    def greedy(self, probs):
        return [
            i for i, _ in itertools.groupby(probs.argmax(axis=1).tolist()) if i != 0
        ]

    def predict(self, pcm):
        _, probs = self.encode(pcm)
        hyp = self.greedy(probs)
        text = self.text(hyp)
        target = max(log_ctc(probs, tokens) for tokens in self.targets)
        half = max(1, len(probs) // 2)
        peaks = []
        for columns in self.peak_ids:
            evidence = np.logaddexp.reduce(probs[:, columns], axis=1)
            peaks.extend([float(evidence[:half].max()), float(evidence[half:].max())])
        features = np.array(
            [target / 4, (target - log_ctc(probs, hyp)) / 4, *peaks, abs(len(text) - 4)]
        )
        w = self.weights
        logit = (
            np.dot((features - np.array(w["mean"])) / w["scale"], w["coef"])
            + w["intercept"]
        )
        return text, float(1 / (1 + np.exp(-np.clip(logit, -70, 70))))

    def attention(self, memory):
        beam = 10
        tokens = np.full((beam, 1), self.sos, dtype=np.int64)
        scores = np.full(beam, -np.inf, dtype=np.float32)
        scores[0] = 0
        finished = np.zeros(beam, dtype=bool)
        cache0 = cache1 = np.empty((beam, 0, memory.shape[2]), dtype=np.float32)
        for _ in range(memory.shape[1]):
            if finished.all():
                break
            logp, cache0, cache1 = self.decoder.run(
                None, dict(memory=memory, tokens=tokens, cache0=cache0, cache1=cache1)
            )
            ids = top_k(logp, beam)
            values = np.take_along_axis(logp, ids, axis=1)
            values[finished] = -np.inf
            values[finished, 0] = 0
            ids[finished] = self.eos
            combined = (scores[:, None] + values).ravel()
            keep = top_k(combined, beam)
            scores = combined[keep]
            tokens = np.column_stack((tokens[keep // beam], ids.ravel()[keep]))
            # The frozen course recognize() carries layer caches in the returned beam order.
            finished = tokens[:, -1] == self.eos
        return self.text(tokens[scores.argmax(), 1:])

    def recognize_wav(self, audio, turn_id, *, decoder="attention"):
        start = time.perf_counter()
        out = dict(
            audio=str(audio), turn_id=turn_id, decoder=decoder, status="ok", text=""
        )
        try:
            pcm = read_pcm(audio)
            out["audio_seconds"] = round(len(pcm) / SAMPLE_RATE, 6)
            if not len(pcm):
                out.update(status="empty", reason="no_samples")
            elif len(pcm) < MIN_SAMPLES or not pcm.any():
                out.update(
                    status="no_speech",
                    reason="too_short" if len(pcm) < MIN_SAMPLES else "digital_silence",
                )
            elif decoder in ("attention", "ctc_greedy"):
                memory, probs = self.encode(pcm)
                out["text"] = (
                    self.attention(memory)
                    if decoder == "attention"
                    else self.text(self.greedy(probs))
                )
                if not out["text"]:
                    out.update(status="no_speech", reason="decoder_empty")
            else:
                raise ValueError("32 位首测入口支持 attention 和 ctc_greedy")
        except (OSError, EOFError, ValueError, RuntimeError, wave.Error) as exc:
            out.update(status="error", error=str(exc))
        out["asr_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return out
