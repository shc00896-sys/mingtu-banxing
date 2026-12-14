"""Export the frozen course encoder/CTC and attention decoder step for private CPU deployment."""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torchaudio.compliance.kaldi import get_mel_banks

from asr.pi.deploy import BASE, HEAD_SHA, MODEL, MODEL_SHA, digest
from asr.recognize import WenetRecognizer


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, feat):
        lengths = torch._shape_as_tensor(feat)[1:2]
        encoded, _ = self.model._forward_encoder(feat, lengths, -1, -1, False)
        return encoded, self.model.ctc.log_softmax(encoded)


def dynamic_padding(lengths):
    # Equivalent to the course pad mask. Its original .item() would fix the example duration in ONNX.
    return (
        torch.arange(lengths.max(), device=lengths.device)[None, :] >= lengths[:, None]
    )


class DecoderStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder

    def forward(self, memory, tokens, cache0, cache1):
        memory = memory.expand(10, -1, -1)
        mask = torch.ones_like(memory[:, None, :, 0], dtype=torch.bool)
        time = torch.arange(tokens.shape[1], device=tokens.device)
        causal = (time[:, None] >= time[None, :])[None].expand(10, -1, -1)
        logp, caches = self.decoder.forward_one_step(
            memory, mask, tokens, causal, [cache0, cache1]
        )
        return logp, caches[0], caches[1]


def dynamic_chunks(size, chunk_size, num_left_chunks=-1, device=torch.device("cpu")):
    # The source loop writes one row per example timestep; vectorisation retains variable lengths.
    blocks = torch.arange(size, device=device) // chunk_size
    allowed = blocks[None, :] <= blocks[:, None]
    if num_left_chunks >= 0:
        allowed = allowed & (blocks[None, :] >= blocks[:, None] - num_left_chunks)
    return allowed


def export(out):
    if out.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("模型产物请保存在公开仓库之外")
    if (
        digest(BASE / MODEL) != MODEL_SHA
        or digest(BASE / "asr/models/xiaotu_wake.json") != HEAD_SHA
    ):
        raise ValueError("冻结权重不匹配")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rec = WenetRecognizer()
    model = rec.model.eval()
    if len(model.decoder.decoders) != 2:
        raise ValueError("本导出器对应课程冻结模型的两层 decoder")
    opts = dict(
        dynamo=False, opset_version=17, external_data=False, do_constant_folding=True
    )
    with (
        torch.inference_mode(),
        patch("wenet.transformer.encoder.make_pad_mask", dynamic_padding),
        patch("wenet.utils.mask.subsequent_chunk_mask", dynamic_chunks),
    ):
        torch.onnx.export(
            Encoder(model).eval(),
            (torch.randn(1, 97, 80),),
            str(out / "encoder.onnx"),
            input_names=["feat"],
            output_names=["memory", "ctc"],
            dynamic_axes={
                "feat": {1: "frames"},
                "memory": {1: "steps"},
                "ctc": {1: "steps"},
            },
            **opts,
        )
        torch.onnx.export(
            DecoderStep(model).eval(),
            (
                torch.randn(1, 23, 256),
                torch.full((10, 3), model.sos, dtype=torch.long),
                torch.randn(10, 2, 256),
                torch.randn(10, 2, 256),
            ),
            str(out / "decoder.onnx"),
            input_names=["memory", "tokens", "cache0", "cache1"],
            output_names=["logp", "next0", "next1"],
            dynamic_axes={
                "memory": {1: "steps"},
                "tokens": {1: "length"},
                "cache0": {1: "previous"},
                "cache1": {1: "previous"},
                "next0": {1: "length"},
                "next1": {1: "length"},
            },
            **opts,
        )
    mel, _ = get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
    np.savez(
        out / "frontend.npz",
        window=torch.hann_window(400, periodic=False).pow(0.85).numpy(),
        mel=np.pad(mel.numpy(), ((0, 0), (0, 1))),
    )
    (out / "tokens.json").write_text(json.dumps(rec.tokens, ensure_ascii=False), "utf8")
    shutil.copyfile(BASE / "asr/models/xiaotu_wake.json", out / "wake.json")
    files = {p.name: digest(p) for p in sorted(out.iterdir())}
    (out / "model.json").write_text(
        json.dumps(
            dict(
                schema=1,
                source_wenet=MODEL_SHA,
                source_wake=HEAD_SHA,
                opset=17,
                sos=model.sos,
                eos=model.eos,
                beam=10,
                files=files,
            ),
            indent=2,
        ),
        "utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    export(p.parse_args().out)
