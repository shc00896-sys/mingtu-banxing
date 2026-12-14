"""Replay historical inputs with the installed stream controller. Raw recordings stay local."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from asr.recognize import WenetRecognizer, read_pcm
from asr.wake_stream import WakeAsrAdapter
from asr.evaluation.wake_training import extract

ASR = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("human", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    extract.ROOT = args.experiment
    recognizer = WenetRecognizer()
    pairs = {
        r["id"]: r
        for r in csv.DictReader(
            (args.experiment / "paired.csv").open(encoding="utf-8-sig")
        )
    }
    records = []

    def inputs():
        for row in json.loads((args.experiment / "manifest.json").read_text("utf8")):
            if row["split"] == "test":
                yield (
                    row["split"],
                    row["id"],
                    row["label"],
                    extract.mix(row),
                    pairs[row["id"]],
                )
        for key, row in pairs.items():
            if row["split"] == "regression":
                wav = args.experiment.parent / "复验流" / (key + ".wav")
                yield "regression", key, int(row["label"]), read_pcm(wav), row
        path = args.human / "逐句对照.csv"
        for row in csv.DictReader(path.open(encoding="utf-8-sig")):
            wav = args.human / (row["id"] + ".wav")
            assert hashlib.sha256(wav.read_bytes()).hexdigest() == row["sha256"]
            scores = [
                e["head_probability"]
                for e in json.loads(row["训练方案明细"])
                if "head_probability" in e
            ]
            yield (
                "human",
                row["id"],
                int(row["kind"] == "直接"),
                read_pcm(wav),
                dict(
                    baseline=row["原方案"],
                    trained=row["训练方案"],
                    probability=max(scores, default=None),
                ),
            )

    with tempfile.TemporaryDirectory() as tmp:
        adapters = {}
        for name, cfg in (("baseline", "adaptive"), ("trained", "trained")):
            config = json.loads((ASR / f"wake_config_{cfg}.json").read_text("utf8"))
            adapters[name] = WakeAsrAdapter(
                config, Path(tmp) / name, recognizer=recognizer
            )
        for split, key, label, pcm, expected in inputs():
            row = dict(split=split, id=key, label=label)
            for mode, adapter in adapters.items():
                frames = (pcm[i : i + 320].tobytes() for i in range(0, len(pcm), 320))
                matched = False
                scores = []
                for event in adapter.run(frames):
                    if "head_probability" in event:
                        scores.append(event["head_probability"])
                    if event["event"] == "wake":
                        matched = True
                        break
                row[mode] = matched
                row[mode + "_matches"] = matched == (expected[mode] == "True")
                if mode == "trained":
                    row["peak_until_first_wake"] = max(scores, default=None)
                    if split == "human" and scores:
                        row["score_delta"] = abs(max(scores) - expected["probability"])
            records.append(row)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=1), "utf8")
    assert all(r["baseline_matches"] and r["trained_matches"] for r in records)
    assert all(r.get("score_delta", 0) < 1e-5 for r in records)


if __name__ == "__main__":
    main()
