"""Second duration experiment: character prior plus bounded learned residuals."""
import argparse
import copy
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tts.duration import DurationPredictor, FEATURE_VERSION, features


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 2))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, scale, baseline):
        out = self.layers(x).tanh()
        delta = .4 * out[:, 0] + .25 * out[:, 1] * scale.log()
        return baseline.log() + delta, out


def metrics(y, p):
    return {"count": len(y), "mae_s": float(abs(y-p).mean()), "mape": float((abs(y-p)/y).mean()),
            "rmse_s": float(np.sqrt(((y-p)**2).mean()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in args.measurements.read_text(encoding="utf-8").splitlines() if x]
    metadata = json.loads(args.collection.read_text(encoding="utf-8"))
    # The old test is deliberately omitted from fitting AND this selection/report.
    # Its first experiment has already been inspected; a fresh evaluation is required.
    rows = [r for r in rows if r["split"] in {"train", "validation"}]
    assert len(rows) == 420
    masks = {s: np.asarray([r["split"] == s for r in rows]) for s in ["train", "validation"]}
    tr, va = masks["train"], masks["validation"]
    x = np.asarray([features(r["text"]) for r in rows])
    y, scales = np.asarray([r["duration_s"] for r in rows]), np.asarray([r["scale"] for r in rows])
    char = np.asarray([sum(c.isalnum() for c in r["text"]) for r in rows])
    design = np.column_stack([np.ones(len(rows)), char])
    coeff = np.linalg.lstsq(design[tr]*scales[tr,None], y[tr], rcond=None)[0]
    baseline = np.maximum(.04, design@coeff)*scales
    mu, sd = x[tr].mean(0), x[tr].std(0)
    sd[sd < 1e-6] = 1
    norm = np.clip((x-mu)/sd, -3, 3)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tx, ts, tb, ty = (torch.tensor(a, dtype=torch.float32) for a in [norm, scales, baseline, np.log(y)])
    candidates, summaries = [], []
    for seed in [20261216, 20261217, 20261218]:
        torch.manual_seed(seed)
        model = Residual(x.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.03)
        best, state, stale, best_epoch = float("inf"), None, 0, None
        for epoch in range(1100):
            model.train()
            optimizer.zero_grad()
            prediction, correction = model(tx[tr], ts[tr], tb[tr])
            loss = nn.functional.mse_loss(prediction, ty[tr]) + .015*correction.square().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.eval()
                guess, _ = model(tx[va], ts[va], tb[va])
                value = float((guess.exp()-ty[va].exp()).abs().mean())
            if value < best - 1e-6:
                best, state, stale, best_epoch = value, copy.deepcopy(model.state_dict()), 0, epoch
            else:
                stale += 1
            if stale >= 150 and epoch >= 200:
                break
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            neural_log = model(tx, ts, tb)[0].numpy().astype(float)
        for blend in [0.0, .25, .5, .75, 1.0]:
            pred = np.exp(np.log(baseline)*(1-blend)+neural_log*blend)
            value = metrics(y[va], pred[va])["mae_s"]
            candidates.append((value, blend, seed, best_epoch, model, pred))
        summaries.append({"seed": seed, "epoch": best_epoch, "full_neural_validation_mae_s": best})
        print(json.dumps(summaries[-1]), flush=True)
    val, blend, seed, epoch, model, pred = min(candidates, key=lambda x: (x[0], x[1]))
    layers = [{"weight": l.weight.detach().numpy().tolist(), "bias": l.bias.detach().numpy().tolist()}
              for l in model.layers if isinstance(l, nn.Linear)]
    export = {"architecture": "monotonic-residual-duration-v2", "feature_version": FEATURE_VERSION,
              "target": "native_wav_duration_seconds", "human_training_labels": False,
              "voice_model_sha256": metadata["voice_model_sha256"], "voice_config_sha256": metadata["voice_config_sha256"],
              "trained_scales": metadata["scales"], "feature_mean": mu.tolist(), "feature_std": sd.tolist(), "layers": layers,
              "character_baseline_coefficients": coeff.tolist(), "residual_blend": blend,
              "validation_relative_margin": float(np.quantile(np.maximum(y[va]/pred[va]-1, 0), .9)),
              "normalization_fit_on": "train_only", "seed_selected_on": "validation_mae",
              "measurements_sha256": hashlib.sha256(args.measurements.read_bytes()).hexdigest()}
    p = args.output/"duration_model.json"
    p.write_text(json.dumps(export, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    pure = DurationPredictor(p)
    actual = np.asarray([pure.predict(r["text"],r["scale"]) for r in rows])
    assert max(abs(actual-pred)) < .0002
    report = {"scope": "self-trained bounded residual model; first test already inspected, fresh frozen-model holdout required",
              "rationale": "absolute tanh duration regressor did not generalize; retain linear extrapolation and bound corrections",
              "selected_seed": seed, "selected_epoch": epoch, "selected_residual_blend": blend,
              "selection_data": "validation only; old test excluded", "parameter_count": sum(p.numel() for p in model.parameters()),
              "character_coefficients": coeff.tolist(), "candidates": summaries,
              "metrics": {name:{s:metrics(y[m],prediction[m]) for s,m in masks.items()}
                          for name,prediction in [("character_linear",baseline),("residual_mlp",actual)]},
              "model_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
              "training_measurements_sha256": export["measurements_sha256"], "python":platform.python_version(),"torch":torch.__version__,
              "human_participants":0,"human_clarity_scores":None}
    (args.output/"training-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"export":str(p),"parameters":report["parameter_count"],"blend":blend,"metrics":report["metrics"]}),flush=True)


if __name__ == "__main__":
    main()
