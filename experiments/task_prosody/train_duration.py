"""Train a small duration model from measured synthetic WAVs, not listener ratings."""
import argparse
import copy
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tts.duration import DurationPredictor, FEATURE_VERSION, features


class MonotonicDuration(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, x, scales):
        values = self.layers(x)
        exponent = 0.25 + 1.5 * torch.sigmoid(values[:, 1])
        return values[:, 0] + exponent * scales.log()


def metrics(y, p):
    return {"count": len(y), "mae_s": float(np.mean(abs(y - p))),
            "rmse_s": float(np.sqrt(np.mean((y - p) ** 2))),
            "mape": float(np.mean(abs(y - p) / y))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [json.loads(x) for x in args.measurements.read_text(encoding="utf-8").splitlines() if x]
    collection = json.loads(args.collection.read_text(encoding="utf-8"))
    assert len(rows) == 540 and all(r["label_source"] == "measured_wav_frames_divided_by_sample_rate" for r in rows)
    assert all(r["human_clarity"] is None and r["duration_s"] > 0 for r in rows)
    groups = {s: {r["family"] for r in rows if r["split"] == s} for s in ["train", "validation", "test"]}
    texts = {s: {r["text"] for r in rows if r["split"] == s} for s in groups}
    for a in groups:
        for b in groups:
            if a != b:
                assert not groups[a] & groups[b] and not texts[a] & texts[b]
    assert all(count == 3 for count in Counter(r["id"] for r in rows).values())
    x = np.asarray([features(r["text"]) for r in rows], dtype=np.float64)
    y = np.asarray([r["duration_s"] for r in rows], dtype=np.float64)
    scale = np.asarray([r["scale"] for r in rows], dtype=np.float64)
    masks = {s: np.asarray([r["split"] == s for r in rows]) for s in groups}
    train, val, test = (masks[s] for s in ["train", "validation", "test"])
    mu, sd = x[train].mean(0), x[train].std(0)
    sd[sd < 1e-6] = 1.0
    xz = (x - mu) / sd
    tx = torch.tensor(xz, dtype=torch.float32)
    ts = torch.tensor(scale, dtype=torch.float32)
    ty = torch.tensor(np.log(y), dtype=torch.float32)

    # Baseline 1: fit seconds from character count, and scale it uniformly.
    char = np.asarray([sum(c.isalnum() for c in r["text"]) for r in rows])
    char_design = np.column_stack([np.ones(len(rows)), char])
    char_coef = np.linalg.lstsq(char_design[train] * scale[train, None], y[train], rcond=None)[0]
    char_pred = np.maximum(0.04, (char_design @ char_coef) * scale)

    # Baseline 2: richer log-linear model. Hyperparameters are selected only on validation.
    design = np.column_stack([np.ones(len(rows)), xz, np.log(scale)])
    ridge_runs = []
    for alpha in [0.01, 0.1, 1.0, 10.0]:
        penalty = np.eye(design.shape[1]) * alpha
        penalty[0, 0] = 0
        coef = np.linalg.solve(design[train].T @ design[train] + penalty, design[train].T @ np.log(y[train]))
        prediction = np.exp(np.clip(design @ coef, math.log(0.04), math.log(600)))
        ridge_runs.append((metrics(y[val], prediction[val])["mae_s"], alpha, coef, prediction))
    _, ridge_alpha, ridge_coef, ridge_pred = min(ridge_runs, key=lambda r: r[0])

    candidates = []
    for seed in [20261206, 20261207, 20261208]:
        torch.manual_seed(seed)
        model = MonotonicDuration(x.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.02)
        best, state, best_epoch, stale = float("inf"), None, None, 0
        for epoch in range(1400):
            model.train()
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(tx[train], ts[train]), ty[train])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            with torch.no_grad():
                model.eval()
                score = float((model(tx[val], ts[val]).exp() - ty[val].exp()).abs().mean())
            if score < best - 1e-6:
                best, state, best_epoch, stale = score, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                stale += 1
            if stale >= 150 and epoch >= 200:
                break
        model.load_state_dict(state)
        model.eval()
        candidates.append((best, seed, best_epoch, model))
        print(json.dumps({"seed": seed, "best_epoch": best_epoch, "validation_mae_s": best}), flush=True)
    _, seed, epoch, chosen = min(candidates, key=lambda r: r[0])
    with torch.no_grad():
        mlp_pred = chosen(tx, ts).exp().numpy().astype(np.float64)
    margin = float(np.quantile(np.maximum(y[val] / mlp_pred[val] - 1, 0), 0.9))
    layers = [{"weight": layer.weight.detach().numpy().tolist(), "bias": layer.bias.detach().numpy().tolist()}
              for layer in chosen.layers if isinstance(layer, nn.Linear)]
    export = {"architecture": "monotonic-duration-mlp-v1", "feature_version": FEATURE_VERSION,
              "target": "native_wav_duration_seconds", "human_training_labels": False,
              "voice_model_sha256": collection["voice_model_sha256"], "voice_config_sha256": collection["voice_config_sha256"],
              "trained_scales": collection["scales"], "feature_mean": mu.tolist(), "feature_std": sd.tolist(), "layers": layers,
              "validation_relative_margin": margin,
              "normalization_fit_on": "train_only", "seed_selected_on": "validation_mae",
              "measurements_sha256": hashlib.sha256(args.measurements.read_bytes()).hexdigest()}
    target = args.output / "duration_model.json"
    target.write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pure = DurationPredictor(target)
    pure_pred = np.asarray([pure.predict(r["text"], r["scale"]) for r in rows])
    assert np.max(abs(pure_pred - mlp_pred)) < 0.0002
    assert all(pure.predict(r["text"], 1) <= pure.predict(r["text"], 1.35) <= pure.predict(r["text"], 2) for r in rows[::3])
    report = {"scope": "actual self-trained neural duration predictor on measured desktop synthetic WAVs; no human comprehension results",
              "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
              "architecture": "26-32-16-2 tanh MLP, log-duration base plus positive rate exponent",
              "parameter_count": sum(p.numel() for p in chosen.parameters()), "selected_seed": seed, "selected_epoch": epoch,
              "model_selection": "validation only, three fixed random seeds; test read only for final reporting",
              "row_counts": {s: int(m.sum()) for s, m in masks.items()}, "text_counts": {s: len(texts[s]) for s in texts},
              "split_by": "authored template family and text, all rate variants stay together",
              "human_participants": 0, "listener_scores_predicted": False,
              "baselines": {name: {s: metrics(y[m], pred[m]) for s, m in masks.items()}
                            for name, pred in [("character_linear", char_pred), ("feature_ridge", ridge_pred), ("monotonic_mlp", pure_pred)]},
              "ridge_selected_alpha": ridge_alpha, "validation_relative_margin_q90": margin,
              "test_upper_bound_coverage": float(np.mean(y[test] <= pure_pred[test] * (1 + margin))),
              "export_max_absolute_difference_s": float(np.max(abs(pure_pred - mlp_pred))),
              "sources": {"measurements_sha256": export["measurements_sha256"], "collection": collection},
              "export_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    (args.output / "training-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "split": r["split"], "family": r["family"], "scale": r["scale"],
                                "measured_duration_s": r["duration_s"], "audio_sha256": r["sha256"],
                                "character_prediction_s": float(char_pred[i]), "ridge_prediction_s": float(ridge_pred[i]),
                                "mlp_prediction_s": float(pure_pred[i])}, ensure_ascii=False) + "\n")
    print(json.dumps({"export": str(target), "test_results": {k: v["test"] for k, v in report["baselines"].items()},
                      "parameter_count": report["parameter_count"]}), flush=True)


if __name__ == "__main__":
    main()
