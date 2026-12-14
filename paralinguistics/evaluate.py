"""Batch evaluation script for emotion recognition and speaker verification."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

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


def sweep_thresholds(results, speaker_threshold=0.85):
    """Threshold sweep for the speaker score and for the emotion confidence.

    Returns ``None`` when a class is missing (sweeping needs both enrolled and
    guest rows for the speaker curve, and every row needs a confidence for the
    emotion curve).
    """
    speaker = _sweep_speaker(results, speaker_threshold=speaker_threshold)
    emotion = _sweep_emotion(results)
    if speaker is None and emotion is None:
        return None
    return {"speaker": speaker, "emotion": emotion}


def _sweep_speaker(results, speaker_threshold=0.85):
    positives = [
        r["speaker_confidence"]
        for r in results
        if r.get("expected_speaker")
        and r["expected_speaker"] != "unknown"
        and r.get("speaker_confidence") is not None
    ]
    negatives = [
        r["speaker_confidence"]
        for r in results
        if r.get("expected_speaker") == "unknown" and r.get("speaker_confidence") is not None
    ]
    if not positives or not negatives:
        return None

    positives = np.asarray(positives, dtype=np.float64)
    negatives = np.asarray(negatives, dtype=np.float64)
    low = float(min(positives.min(), negatives.min()))
    high = float(max(positives.max(), negatives.max()))
    if high <= low:
        return None

    curve = []
    best = None
    for threshold in np.linspace(low, high, 401):
        frr = float(np.mean(positives < threshold))
        far = float(np.mean(negatives >= threshold))
        curve.append({"threshold": round(float(threshold), 4),
                      "miss_rate": round(frr, 4), "false_accept_rate": round(far, 4)})
        gap = abs(frr - far)
        if best is None or gap < best[0]:
            best = (gap, (frr + far) / 2.0, float(threshold))

    recommended = {}
    for target_far in (0.0, 0.01, 0.05):
        feasible = [row for row in curve if row["false_accept_rate"] <= target_far]
        if feasible:
            # 越低的阈值漏识越少；在满足目标误认率的前提下取最低的那个
            chosen = min(feasible, key=lambda row: row["threshold"])
            recommended[f"far<={target_far:g}"] = {
                "threshold": chosen["threshold"],
                "miss_rate": chosen["miss_rate"],
                "false_accept_rate": chosen["false_accept_rate"],
            }

    def _operating_point(threshold):
        return {
            "threshold": round(float(threshold), 4),
            "miss_rate": round(float(np.mean(positives < threshold)), 4),
            "false_accept_rate": round(float(np.mean(negatives >= threshold)), 4),
        }

    # 样本很少时扫曲线的建议阈值会退化成“最低可行值”，改用分数间隔中点：
    # 取访客最高分与登记最低分的中点，对两边都留余量，且偏保守（更愿意判 unknown）
    gap_midpoint = round((float(negatives.max()) + float(positives.min())) / 2.0, 4)
    gap = round(float(positives.min()) - float(negatives.max()), 4)

    return {
        "enrolled_samples": int(positives.size),
        "guest_samples": int(negatives.size),
        "eer": round(best[1], 4),
        "eer_threshold": round(best[2], 4),
        "gap": gap,
        "gap_midpoint": gap_midpoint,
        "at_current_threshold": _operating_point(speaker_threshold),
        "recommended": recommended,
        "score_stats": {
            "enrolled_mean": round(float(positives.mean()), 4),
            "enrolled_min": round(float(positives.min()), 4),
            "guest_mean": round(float(negatives.mean()), 4),
            "guest_max": round(float(negatives.max()), 4),
        },
        "curve": curve[:: max(1, len(curve) // 40)],
    }


def _sweep_emotion(results):
    confidence = [r["emotion_confidence"] for r in results if r.get("emotion_confidence") is not None]
    if not confidence:
        return None
    rows = [r for r in results if r.get("expected_emotion") and r.get("model_emotion")]
    if len(rows) < 2:
        return None

    curve = []
    for threshold in np.linspace(0.3, 0.999, 71):
        covered = [r for r in rows if (r["emotion_confidence"] or 0.0) >= threshold]
        correct = sum(1 for r in covered if r["model_emotion"] == r["expected_emotion"])
        curve.append({
            "threshold": round(float(threshold), 3),
            "coverage": round(len(covered) / len(rows), 4),
            "accuracy": round(correct / len(covered), 4) if covered else None,
        })
    current = 0.75
    nearest = min(curve, key=lambda row: abs(row["threshold"] - current))
    return {
        "labelled_samples": len(rows),
        "samples_with_scores": len(confidence),
        "at_0_75": nearest,
        "curve": curve,
    }


def render_report_md(summary, results, sweep=None, details=False):
    """Markdown block that can be pasted into the group report."""
    lines = ["### C 岗感知模块评估", ""]
    if summary.get("emotion_total"):
        lines.append(
            f"- 情绪：{summary['emotion_correct']}/{summary['emotion_total']} 正确"
            f"（准确率 {summary['emotion_accuracy'] * 100:.1f}%）"
        )
    if summary.get("enrolled_total"):
        lines.append(
            f"- 登记用户：{summary['enrolled_correct']}/{summary['enrolled_total']} 命中"
            f"（{summary['enrolled_accuracy'] * 100:.1f}%）"
        )
    if summary.get("guest_total"):
        lines.append(
            f"- 访客误认：{summary['guest_false_accept']}/{summary['guest_total']}"
            f"（{summary['guest_false_accept_rate'] * 100:.1f}%）"
        )
    if summary.get("median_latency_ms") is not None:
        lines.append(f"- 单条中位耗时：{summary['median_latency_ms']} ms")
    lines.append(f"- 样本数：{summary['samples']}")

    speaker_sweep = (sweep or {}).get("speaker")
    if speaker_sweep:
        current = speaker_sweep.get("at_current_threshold") or {}
        lines.extend([
            "",
            "#### 声纹阈值扫描",
            "",
            f"- 登记用户测试 {speaker_sweep['enrolled_samples']} 条、访客测试 {speaker_sweep['guest_samples']} 条",
            f"- EER：{speaker_sweep['eer'] * 100:.1f}%（对应阈值 {speaker_sweep['eer_threshold']}）",
            f"- 当前阈值 {current.get('threshold')}：漏识 {current.get('miss_rate', 0) * 100:.1f}%，"
            f"访客误认 {current.get('false_accept_rate', 0) * 100:.1f}%",
            f"- 分数：登记均值 {speaker_sweep['score_stats']['enrolled_mean']}"
            f"（最低 {speaker_sweep['score_stats']['enrolled_min']}），"
            f"访客均值 {speaker_sweep['score_stats']['guest_mean']}"
            f"（最高 {speaker_sweep['score_stats']['guest_max']}）",
        ])
        if speaker_sweep["guest_samples"] < 5 or speaker_sweep["enrolled_samples"] < 5:
            lines.append(
                "- ⚠ 登记用户或访客的测试样本少于 5 条，EER 与建议阈值只能作参考，定值前请补齐录音"
            )
        if speaker_sweep.get("gap_midpoint") is not None:
            lines.append(
                f"- 分数间隔 {speaker_sweep['gap']}，间隔中点 {speaker_sweep['gap_midpoint']}"
                "（样本不足时建议用它作阈值）"
            )
        if speaker_sweep["recommended"]:
            lines.append("")
            lines.append("| 目标 | 阈值 | 漏识率 | 误认率 |")
            lines.append("|---|---|---|---|")
            for target, row in speaker_sweep["recommended"].items():
                lines.append(
                    f"| {target} | {row['threshold']} | {row['miss_rate'] * 100:.1f}% |"
                    f" {row['false_accept_rate'] * 100:.1f}% |"
                )

    emotion_sweep = (sweep or {}).get("emotion")
    if emotion_sweep:
        row = emotion_sweep["at_0_75"]
        lines.extend([
            "",
            "#### 情绪阈值（当前 0.75）",
            "",
            f"- 覆盖 {row['coverage'] * 100:.1f}%，覆盖部分准确率"
            f" {(row['accuracy'] or 0) * 100:.1f}%（{emotion_sweep['labelled_samples']} 条带标签样本）",
        ])

    if details:
        lines.extend(["", "#### 逐条结果", "", "| 文件 | 期望情绪 | 判定情绪 | 期望说话人 | 判定说话人 | 分数 | 耗时(ms) |",
                      "|---|---|---|---|---|---|---|"])
        for row in results:
            lines.append(
                f"| {Path(row['wav']).name} | {row.get('expected_emotion') or '—'} |"
                f" {row.get('emotion') or '—'} | {row.get('expected_speaker') or '—'} |"
                f" {row.get('speaker') or '—'} | {row.get('speaker_confidence')} |"
                f" {row.get('latency_ms')} |"
            )
    return "\n".join(lines) + "\n"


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
    parser.add_argument("--sweep", action="store_true",
                        help="Scan speaker/emotion thresholds and report EER")
    parser.add_argument("--report-md", default=None, type=Path,
                        help="Write a markdown report for the group report")
    parser.add_argument("--details", action="store_true",
                        help="Include per-file rows in the markdown report")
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

    sweep = sweep_thresholds(results, speaker_threshold=args.speaker_threshold) if args.sweep else None
    payload = {"summary": summary, "results": results}
    if sweep is not None:
        payload["sweep"] = sweep
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(
            render_report_md(summary, results, sweep, details=args.details), encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if sweep is not None and sweep.get("speaker"):
        print(json.dumps({"sweep": {"speaker": {k: v for k, v in sweep["speaker"].items() if k != "curve"}}},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
