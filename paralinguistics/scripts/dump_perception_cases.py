"""Dump real C-role results into a JSONL fixture for D and A.

A needs a fixed set of module return values to wire the demo page before the
models run on the Pi ("用固定模块返回值串通录音、等待提示、回复播放"), and D
wants real perception values next to its text demo.  This script runs the
models once on the group recordings and writes::

    {"wav": "s01_test.wav", "perception": {...}, "source": "real-recording"}

Usage::

    python -B -m paralinguistics.scripts.dump_perception_cases \\
        --recordings ../mingtu-c-model/录音 \\
        --model-dir ../mingtu-c-model \\
        --speaker-registry ../mingtu-c-model/speakers.json \\
        --speaker-model ../mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \\
        --extra ../mingtu-c-model/demo/zh_neutral.wav ... \\
        --out data/paralinguistics/perception_cases.jsonl

The ``latency_ms`` field is machine specific: it records what the laptop did,
not what the Pi will do.  ``speaker`` is the pseudonymous ID from enrollment.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from paralinguistics.perceive import Emotion2VecPerception  # noqa: E402
    from paralinguistics.speaker import SpeakerRegistry  # noqa: E402
except ModuleNotFoundError as exc:
    sys.stderr.write(
        f"缺少运行依赖 {exc.name}。用装好依赖的解释器运行，例如：\n"
        "  ./.venv/bin/python -B -m paralinguistics.scripts.dump_perception_cases ...\n"
    )
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", default=None, type=Path,
                        help="含 s01_*/s02_*/guest_*/calm/anxious 的目录")
    parser.add_argument("--extra", nargs="*", default=[], type=Path,
                        help="额外的 WAV（例如公开样音），只取情绪字段")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--speaker-registry", default=None, type=Path)
    parser.add_argument("--speaker-model", default=None, type=Path)
    parser.add_argument("--speaker-threshold", default=0.85, type=float)
    parser.add_argument("--emotion-threshold", default=0.75, type=float)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    registry = None
    if args.speaker_registry is not None:
        registry = SpeakerRegistry(args.speaker_registry, model_path=args.speaker_model,
                                   num_threads=args.threads)
    detector = Emotion2VecPerception(
        args.model_dir,
        emotion_threshold=args.emotion_threshold,
        num_threads=args.threads,
        speaker_registry=registry,
        speaker_threshold=args.speaker_threshold,
    )

    wavs = []
    if args.recordings is not None:
        wavs += sorted(args.recordings.glob("*.wav"))
    wavs += list(args.extra)
    if not wavs:
        parser.exit(1, "没有输入 WAV：给 --recordings 或 --extra\n")

    rows = []
    for wav in wavs:
        prediction = detector.predict(wav)
        rows.append({
            "wav": wav.name,
            "source": "real-recording" if args.recordings and wav.parent == args.recordings else "public-demo",
            "perception": {
                "emotion": prediction["emotion"],
                "emotion_confidence": _round(prediction["emotion_confidence"]),
                "speaker": prediction["speaker"],
                "speaker_confidence": _round(prediction["speaker_confidence"]),
                "model_emotion": prediction["model_emotion"],
                "latency_ms": prediction["latency_ms"],
            },
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "_comment": "C 岗真实推理结果，供 A 联调与 D 离线测试；latency_ms 为本机值",
        "_generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "_models": {"emotion": "emotion2vec_plus_base.onnx (FP32)",
                    "speaker": "wespeaker_zh_cnceleb_resnet34.onnx"},
        "_thresholds": {"emotion": args.emotion_threshold, "speaker": args.speaker_threshold},
    }
    with args.out.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"写入 {args.out}（{len(rows)} 条）")
    for row in rows:
        print(f"  {row['wav']:20s} emotion={row['perception']['emotion']:8s}"
              f" speaker={row['perception']['speaker']:8s}"
              f" lat={row['perception']['latency_ms']}ms")


def _round(value):
    return None if value is None else round(float(value), 4)


if __name__ == "__main__":
    main()
