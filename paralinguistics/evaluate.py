"""Batch evaluation script for emotion recognition and speaker verification."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from paralinguistics.perceive import Emotion2VecPerception
from paralinguistics.speaker import SpeakerRegistry


def load_manifest(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_rows(rows, detector=None, speaker_registry=None, speaker_threshold=0.85, base_dir=Path(".")):
    results = []
    emotion_total = 0
    emotion_correct = 0
    enrolled_total = 0
    enrolled_correct = 0
    guest_total = 0
    guest_false_accept = 0
    latencies = []

    for row in rows:
        wav_path = Path(row["wav"])
        if not wav_path.is_absolute():
            wav_path = base_dir / wav_path

        if detector is not None:
            pred = detector.predict(wav_path)
        else:
            speaker, spk_conf = speaker_registry.identify(wav_path, threshold=speaker_threshold)
            pred = {
                "emotion": "unknown",
                "emotion_confidence": None,
                "speaker": speaker,
                "speaker_confidence": spk_conf,
                "model_emotion": None,
                "latency_ms": 0.0,
            }

        expected_emotion = (row.get("expected_emotion") or "").strip()
        expected_speaker = (row.get("expected_speaker") or "").strip()

        if expected_emotion:
            emotion_total += 1
            if pred["emotion"] == expected_emotion:
                emotion_correct += 1

        if expected_speaker:
            if expected_speaker == "unknown":
                guest_total += 1
                if pred["speaker"] != "unknown":
                    guest_false_accept += 1
            else:
                enrolled_total += 1
                if pred["speaker"] == expected_speaker:
                    enrolled_correct += 1

        latencies.append(pred["latency_ms"])
        results.append({"wav": str(wav_path), "expected_emotion": expected_emotion, "expected_speaker": expected_speaker, **pred})

    summary = {
        "samples": len(rows),
        "emotion_accuracy": round(emotion_correct / emotion_total, 4) if emotion_total else None,
        "emotion_correct": emotion_correct,
        "emotion_total": emotion_total,
        "enrolled_accuracy": round(enrolled_correct / enrolled_total, 4) if enrolled_total else None,
        "enrolled_correct": enrolled_correct,
        "enrolled_total": enrolled_total,
        "guest_false_accept_rate": round(guest_false_accept / guest_total, 4) if guest_total else None,
        "guest_false_accept": guest_false_accept,
        "guest_total": guest_total,
        "median_latency_ms": round(median(latencies), 2) if latencies else None,
    }
    return results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="CSV or JSONL with wav, expected_emotion, expected_speaker")
    parser.add_argument("--model-dir", default=None, type=Path)
    parser.add_argument("--emotion-threshold", default=0.75, type=float)
    parser.add_argument("--speaker-registry", default=None, type=Path)
    parser.add_argument("--speaker-model", default=None, type=Path)
    parser.add_argument("--speaker-threshold", default=0.85, type=float)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--output", default=None, type=Path)
    args = parser.parse_args()

    if args.model_dir is None and args.speaker_registry is None:
        parser.exit(1, "Provide --model-dir and/or --speaker-registry\n")

    detector = None
    registry = None
    if args.model_dir is not None:
        detector = Emotion2VecPerception(
            args.model_dir,
            emotion_threshold=args.emotion_threshold,
            num_threads=args.threads,
            speaker_registry=args.speaker_registry,
            speaker_model=args.speaker_model,
            speaker_threshold=args.speaker_threshold,
        )
    else:
        registry = SpeakerRegistry(
            args.speaker_registry, model_path=args.speaker_model, num_threads=args.threads
        )

    rows = load_manifest(args.manifest)
    results, summary = evaluate_rows(
        rows,
        detector=detector,
        speaker_registry=registry,
        speaker_threshold=args.speaker_threshold,
        base_dir=args.manifest.parent,
    )

    payload = {"summary": summary, "results": results}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
