"""Frozen seven-feature wake classifier for 小途小途; shares the command recognizer's encoder."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import ctc_loss
from torchaudio.compliance.kaldi import fbank

WEIGHTS = Path(__file__).parent / "models" / "xiaotu_wake.json"
SHA256 = "15da64962ba4cf46cd494f43a0ac09e9d20a69fa548d71c91373234bf77db978"


class WakeFeatures:
    def __init__(self, recognizer):
        self.recognizer = recognizer
        ids = {token: index for index, token in recognizer.tokens.items()}
        self.targets = [
            [ids[c] for c in s]
            for s in ("小途小途", "小图小图", "小图小途", "小途小图")
        ]
        self.peak_ids = ([ids["小"]], [ids["途"], ids["图"]])

    @torch.inference_mode()
    def features(self, pcm):
        audio = torch.from_numpy(pcm.astype(np.float32)).unsqueeze(0)
        frames = fbank(
            audio, num_mel_bins=80, dither=0, energy_floor=0, sample_frequency=16000
        )
        model = self.recognizer.model
        encoded, _ = model._forward_encoder(
            frames[None], torch.tensor([len(frames)]), -1, -1, False
        )
        probs = model.ctc.log_softmax(encoded)[0]
        steps = len(probs)
        greedy = [
            key for key, _ in itertools.groupby(probs.argmax(1).tolist()) if key != 0
        ]
        text = self.recognizer._ids_to_text(greedy)

        def score(tokens):
            if not tokens:
                return float(probs[:, 0].sum())
            loss = ctc_loss(
                probs[:, None, :],
                torch.tensor(tokens),
                torch.tensor([steps]),
                torch.tensor([len(tokens)]),
                blank=0,
                reduction="sum",
            )
            return max(-160.0, -float(loss))

        target = max(score(seq) for seq in self.targets)
        peaks = []
        for ids in self.peak_ids:
            evidence = probs[:, ids].logsumexp(1)
            for half in (evidence[: max(1, steps // 2)], evidence[steps // 2 :]):
                peaks.append(float(half.max()))
        return text, [
            target / 4,
            (target - score(greedy)) / 4,
            *peaks,
            abs(len(text) - 4),
        ]


class WakeHead(WakeFeatures):
    def __init__(self, recognizer):
        super().__init__(recognizer)
        raw = WEIGHTS.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("wake classifier checksum mismatch")
        weights = json.loads(raw)
        self.mean = np.array(weights["mean"])
        self.scale = np.array(weights["scale"])
        self.coef = np.array(weights["coef"])
        self.intercept = weights["intercept"]
        self.threshold = weights["threshold"]

    def predict(self, pcm):
        text, features = self.features(pcm)
        standardized = (np.asarray(features) - self.mean) / self.scale
        logit = np.dot(standardized, self.coef) + self.intercept
        return text, float(1 / (1 + np.exp(-np.clip(logit, -70, 70))))
