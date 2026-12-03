"""Reject fixed-duration ONNX traces and decoder cache regressions using deterministic synthetic tensors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from asr.pi.export_armhf import DecoderStep
from asr.pi.onnx_backend import OnnxRecognizer
from asr.recognize import WenetRecognizer


def check(directory):
    torch.set_num_threads(2)
    random = torch.Generator().manual_seed(29)
    model = WenetRecognizer().model.eval()
    portable = OnnxRecognizer(directory)
    step = DecoderStep(model).eval()
    errors = []
    with torch.inference_mode():
        for frames in (33, 97, 227):
            feat = torch.randn(1, frames, 80, generator=random)
            encoded, _ = model._forward_encoder(
                feat, torch.tensor([frames]), -1, -1, False
            )
            ctc = model.ctc.log_softmax(encoded).numpy()
            mem, output = portable.encoder.run(None, {"feat": feat.numpy()})
            np.testing.assert_allclose(mem, encoded.numpy(), atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(output, ctc, atol=2e-4, rtol=2e-4)
            errors.append(
                dict(
                    frames=frames,
                    max_encoder_abs=float(np.max(abs(mem - encoded.numpy()))),
                )
            )
        for length in (1, 5):
            memory = torch.randn(1, 17, 256, generator=random)
            tokens = torch.randint(0, model.eos, (10, length), generator=random)
            c0 = torch.randn(10, length - 1, 256, generator=random)
            c1 = torch.randn(10, length - 1, 256, generator=random)
            expected = step(memory, tokens, c0, c1)
            actual = portable.decoder.run(
                None,
                dict(
                    memory=memory.numpy(),
                    tokens=tokens.numpy(),
                    cache0=c0.numpy(),
                    cache1=c1.numpy(),
                ),
            )
            for ref, obs in zip(expected, actual):
                np.testing.assert_allclose(obs, ref.numpy(), atol=2e-4, rtol=2e-4)
            errors.append(
                dict(
                    prefix=length,
                    max_logp_abs=float(np.max(abs(actual[0] - expected[0].numpy()))),
                )
            )
    return errors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    print(json.dumps(check(p.parse_args().model), indent=2))
