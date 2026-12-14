"""Small, monotonic duration predictor; targets are WAV seconds, not comprehension."""
import hashlib
import json
import math
import re
from pathlib import Path

DEFAULT_MODEL = Path(__file__).with_name("data") / "duration_model.json"
DIGITS = "零一二三四五六七八九十百千幺〇0123456789"
FEATURE_VERSION = "text-duration-v1"


def features(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("duration text must be nonempty")
    chinese = [c for c in text if "\u3400" <= c <= "\u9fff"]
    letters = re.findall(r"[A-Za-z]+", text)
    digit_chars = sum(c in DIGITS for c in text)
    digit_runs = re.findall("[" + DIGITS + "]+", text)
    n = max(1, len(chinese) + sum(len(w) for w in letters) + sum(c.isdigit() for c in text))
    values = [math.log1p(n), math.log1p(len(chinese)), math.log1p(sum(len(w) for w in letters)),
              digit_chars / n, math.log1p(max(map(len, digit_runs), default=0)),
              text.count("、") / n, (text.count("，") + text.count(",")) / n,
              sum(text.count(c) for c in "。！？!?") / n,
              sum(text.count(c) for c in ";；:") / n,
              text.count(" ") / n]
    buckets = [0] * 16
    for c in chinese:
        buckets[ord(c) % len(buckets)] += 1
    values.extend(value / n for value in buckets)
    return values


def _dot(matrix, vector, bias):
    return [sum(w * x for w, x in zip(row, vector)) + b for row, b in zip(matrix, bias)]


class DurationPredictor:
    def __init__(self, model_path=DEFAULT_MODEL):
        self.path = Path(model_path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.model = json.loads(raw.decode("utf-8"))
        m = self.model
        if m.get("feature_version") != FEATURE_VERSION or m.get("architecture") not in {"monotonic-duration-mlp-v1", "monotonic-residual-duration-v2"}:
            raise ValueError("unsupported duration model")
        if m.get("target") != "native_wav_duration_seconds":
            raise ValueError("duration model must predict audio duration only")
        n = len(features("测试"))
        if len(m["feature_mean"]) != n or len(m["feature_std"]) != n:
            raise ValueError("duration feature dimensions mismatch")
        expected = n
        for layer in m["layers"]:
            if not layer["weight"] or len(layer["weight"]) != len(layer["bias"]) or any(len(row) != expected for row in layer["weight"]):
                raise ValueError("invalid duration model layer")
            expected = len(layer["bias"])
            for value in [*layer["bias"], *(w for row in layer["weight"] for w in row)]:
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("non-finite duration weight")
        if expected != 2 or any(not math.isfinite(x) or x <= 0 for x in m["feature_std"]) or any(not math.isfinite(x) for x in m["feature_mean"]):
            raise ValueError("invalid duration model output or normalization")
        if m["architecture"] == "monotonic-residual-duration-v2":
            if len(m.get("character_baseline_coefficients", [])) != 2 or not 0 <= m.get("residual_blend", -1) <= 1:
                raise ValueError("invalid residual duration baseline")

    def predict(self, text, scale=1.0):
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 1 <= scale <= 2:
            raise ValueError("duration scale must be in [1,2]")
        x = [(v - mu) / sd for v, mu, sd in zip(features(text), self.model["feature_mean"], self.model["feature_std"])]
        if self.model["architecture"] == "monotonic-residual-duration-v2":
            x = [max(-3, min(3, v)) for v in x]
        for index, layer in enumerate(self.model["layers"]):
            x = _dot(layer["weight"], x, layer["bias"])
            if index + 1 < len(self.model["layers"]):
                x = [math.tanh(v) for v in x]
        if self.model["architecture"] == "monotonic-residual-duration-v2":
            b, a = self.model["character_baseline_coefficients"]
            base = max(0.04, b + a * sum(c.isalnum() for c in text))
            blend = self.model["residual_blend"]
            log_seconds = math.log(base) + math.log(scale) + blend * (0.4 * math.tanh(x[0]) + 0.25 * math.tanh(x[1]) * math.log(scale))
        else:
            sensitivity = 0.25 + 1.5 / (1 + math.exp(-max(-50, min(50, x[1]))))
            log_seconds = x[0] + sensitivity * math.log(scale)
        return math.exp(max(math.log(0.04), min(math.log(600), log_seconds)))

    def upper(self, text, scale=1.0):
        return self.predict(text, scale) * (1 + self.model["validation_relative_margin"])

    def identity(self):
        return {"duration_model_sha256": self.sha256, "duration_model_architecture": self.model["architecture"],
                "target": self.model["target"], "voice_model_sha256": self.model["voice_model_sha256"],
                "voice_config_sha256": self.model["voice_config_sha256"],
                "human_comprehension_model": False}
