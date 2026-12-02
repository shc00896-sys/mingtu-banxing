"""Render comparison WAVs and create an unfilled listening-test packet."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

from .engine import SpeechSynthesizer


def evaluate(output_dir: Path, *, backend="auto", cases_path: Path | None = None, backend_options: dict | None = None) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("evaluation output must be a new or empty directory; existing audio and listening responses are preserved")
    output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = cases_path or Path(__file__).with_name("data") / "evaluation.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    engine = SpeechSynthesizer(output_dir / "audio", backend=backend, **(backend_options or {}))
    report = {"measured_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.platform(),
              "scope": "file synthesis; no microphone, speaker playback or scored human listening",
              "machine": platform.machine(), "python_pointer_bits": struct.calcsize("P") * 8,
              "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
              "runs": []}
    packages = {}
    for name in ("torch", "numpy", "scipy", "librosa", "pypinyin", "piper-tts", "onnxruntime"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    report["packages"] = packages
    for case in cases:
        for condition, optimized, rate in (("raw-normal", False, "normal"),
                                            ("optimized-normal", True, "normal"),
                                            ("optimized-slow", True, "slow")):
            result = engine.synthesize(case["text"], rate, turn_id=case["id"], optimized=optimized)
            filename = f"{case['id']}-{condition}.wav"
            if result["audio"]:
                destination = output_dir / "audio" / filename
                Path(result["audio"]).replace(destination)
                result["audio"] = "audio/" + filename
                result["rtf_including_request_setup"] = round(result["tts_ms"] / (result["duration_s"] * 1000), 4)
            report["runs"].append({"case_id": case["id"], "condition": condition, **result})
            print(case["id"], condition, result["status"], result.get("tts_ms"), flush=True)
            (output_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "listening_responses.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["participant_id", "case_id", "condition", "heard_items", "clarity_1_to_5", "notes"])
    with (output_dir / "answer_key.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", "targets"])
        writer.writerows((case["id"], "|".join(case["targets"])) for case in cases)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "sapi", "espeak-ng", "tacotron2", "piper"], default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--piper-model", type=Path)
    args = parser.parse_args()
    if args.backend == "piper" and not args.piper_model:
        parser.error("--piper-model is required for the piper backend")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        report = evaluate(args.output, backend=args.backend, cases_path=args.cases,
                          backend_options={"model_path": args.piper_model} if args.backend == "piper" else None)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0 if all(x["status"] == "ok" for x in report["runs"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
