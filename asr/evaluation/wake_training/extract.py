"""Replay the repository's adaptive endpoint and extract frozen WeNet CTC evidence."""

import argparse
import hashlib
import json
import asr
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = Path(asr.__file__).resolve().parents[1]
from asr.recognize import WenetRecognizer, read_pcm, normalize_spoken
from asr.wake_stream import WakeAsrAdapter

CFG = json.loads((REPO / "asr/wake_config_adaptive.json").read_text("utf8"))
ALIASES = set(CFG["wake_aliases"] + CFG["wake_phrases"])
FEATURES = [
    "best_target_per_char",
    "target_minus_greedy_per_char",
    "first_xiao_peak",
    "second_xiao_peak",
    "first_tu_peak",
    "second_tu_peak",
    "length_discrepancy",
]


def mix(r):
    rng = np.random.default_rng(r["seed"])
    src = (
        read_pcm(ROOT / "clips" / (r["clip"] + ".wav")).astype(float)
        if r["clip"]
        else np.array([])
    )
    if len(src):
        active = np.flatnonzero(abs(src) > 64)
        assert len(active)
        src = src[max(0, active[0] - 320) : min(len(src), active[-1] + 321)]
        src *= (
            32768
            * 10 ** (rng.uniform(-27, -19) / 20)
            / max(1, np.sqrt(np.mean(src**2)))
        )
    start = int(rng.uniform(0.55, 0.95) * 16000)
    clean = np.zeros(start + len(src) + 22000)
    clean[start : start + len(src)] = src
    mode = r["noise"]
    n = len(clean)
    if mode in ("clean", "silence"):
        return np.rint(clean).clip(-32768, 32767).astype("<i2")
    if "hum" in mode:
        t = np.arange(n) / 16000
        noise = (
            np.sin(2 * np.pi * 100 * t + rng.uniform(0, 6))
            + 0.3 * np.sin(2 * np.pi * 200 * t)
            + 0.2 * rng.normal(size=n)
        )
    elif "pink" in mode:
        spec = np.fft.rfft(rng.normal(size=n))
        spec /= np.sqrt(np.maximum(np.fft.rfftfreq(n) * n, 1))
        noise = np.fft.irfft(spec, n=n)
    else:
        noise = rng.normal(size=n)
    level = (
        32768 * 10 ** (-33 / 20)
        if not len(src)
        else np.sqrt(np.mean(src**2))
        * 10 ** (-int("".join(c for c in mode if c.isdigit())) / 20)
    )
    return (
        np.rint(clean + level * noise / np.sqrt(np.mean(noise**2)))
        .clip(-32768, 32767)
        .astype("<i2")
    )


class Probe:
    def __init__(self):
        from asr.wake_head import WakeFeatures

        self.head = WakeFeatures(WenetRecognizer())
        self.rows = []

    def features(self, pcm):
        return self.head.features(pcm)

    def recognize_wav(self, path, turn_id, *, decoder):
        pcm = read_pcm(path)
        text, feat = self.features(pcm)
        self.rows.append(
            dict(text=text, feat=feat, baseline=normalize_spoken(text) in ALIASES)
        )
        # Continue scanning to collect every eligible candidate. At stream level
        # any acceptance is equivalent to observing the first wake transition.
        return {"text": "", "status": "ok"}


def collect(probe, pcm, r):
    probe.rows = []
    adapter = WakeAsrAdapter(
        CFG, ROOT / "candidates", session=r["id"], recognizer=probe
    )
    frames = (pcm[i : i + 320].tobytes() for i in range(0, len(pcm), 320))
    events = list(adapter.run(frames))
    assert not any(e["event"] == "wake" for e in events)
    return dict(
        **r,
        stream_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
        candidates=probe.rows,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "validation", "test"])
    arg = ap.parse_args()
    torch.set_num_threads(2)
    p = Probe()
    items = json.loads((ROOT / "manifest.json").read_text("utf8"))
    with (ROOT / (arg.split + "_features.jsonl")).open("w", encoding="utf8") as f:
        for r in items:
            if r["split"] != arg.split:
                continue
            pcm = mix(r)
            f.write(json.dumps(collect(p, pcm, r), ensure_ascii=False) + "\n")
    print(arg.split, "complete", flush=True)


if __name__ == "__main__":
    main()
