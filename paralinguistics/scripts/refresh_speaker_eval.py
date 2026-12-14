"""Re-enroll speakers, re-run the evaluation and pick a threshold in one go.

This is the one command to run after recording the group samples (or after the
speaker frontend / model changes, since templates are not comparable across
frontends).

Expected file names inside ``--recordings``::

    <speaker>_enroll_1.wav ...   enrollment clips (3 per speaker is stable)
    <speaker>_test_1.wav ...     test clips, expected speaker = <speaker>
    guest_test_1.wav ...         unregistered visitor (any name containing "guest")

Examples::

    python -B -m paralinguistics.scripts.refresh_speaker_eval \
        --recordings 录音 --speaker-model ../mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
        --registry ../mingtu-c-model/speakers.json \
        --model-dir ../mingtu-c-model \
        --out-dir ../mingtu-c-model/eval

It prints the summary, the threshold sweep and a markdown block that can be
pasted into ``paralinguistics/README.md``.  ``--dry-run`` skips enrollment and
only scores the existing registry.
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_INSTALL_HINT = (
    "缺少运行依赖 {name}。请在仓库根目录用装好依赖的 Python 运行：\n"
    "  python3 -m venv .venv && . .venv/bin/activate && pip install -r paralinguistics/requirements.txt\n"
    "或者直接用仓库里已有的解释器：\n"
    "  ./.venv/bin/python -B -m paralinguistics.scripts.refresh_speaker_eval --help"
)

try:
    from paralinguistics.evaluate import evaluate_rows, render_report_md, sweep_thresholds  # noqa: E402
    from paralinguistics.perceive import Emotion2VecPerception  # noqa: E402
    from paralinguistics.speaker import SpeakerRegistry  # noqa: E402
except ModuleNotFoundError as exc:
    sys.stderr.write(_INSTALL_HINT.format(name=exc.name) + "\n")
    sys.exit(1)

# 兼容 s01_enroll1.wav / s01_enroll_1.wav / s01_test.wav 三种写法
CLIP_PATTERN = re.compile(
    r"^(?P<speaker>[A-Za-z0-9]+)[_-](?P<kind>enroll|test)(?:[_-]?(?P<index>\d+))?$"
)
def _is_guest(stem):
    """guest_test_1 / guest_1 / S03_guest_2 all mean "unregistered visitor"."""
    stem = stem.lower()
    return stem.startswith("guest") or "_guest" in stem or "-guest" in stem


def scan_recordings(folder):
    """Group the WAV files into enrollment / test / guest buckets by file name."""
    enroll = {}
    tests = []
    guests = []
    for path in sorted(Path(folder).glob("*.wav")):
        stem = path.stem
        if _is_guest(stem):
            guests.append(path)
            continue
        match = CLIP_PATTERN.match(stem)
        if match:
            if match.group("kind") == "enroll":
                enroll.setdefault(match.group("speaker"), []).append(path)
            else:
                tests.append((path, match.group("speaker")))
            continue
        print(f"跳过（文件名不符合约定）: {path.name}", file=sys.stderr)
    return enroll, tests, guests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--speaker-model", default=None, type=Path)
    parser.add_argument("--model-dir", default=None, type=Path,
                        help="emotion2vec 目录；不给则只评估声纹")
    parser.add_argument("--speaker-threshold", default=0.85, type=float)
    parser.add_argument("--emotion-threshold", default=0.75, type=float)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--out-dir", default=None, type=Path,
                        help="把 manifest.csv 与 report.md 写到这里")
    parser.add_argument("--dry-run", action="store_true", help="不重新登记，直接评估现有注册表")
    args = parser.parse_args()

    if not args.recordings.is_dir():
        parser.exit(1, f"录音目录不存在: {args.recordings}\n")
    enroll, tests, guests = scan_recordings(args.recordings)
    if not tests and not guests:
        parser.exit(1, f"{args.recordings} 里没有 *_test_*.wav 或 guest_*.wav\n")

    def load_registry():
        return SpeakerRegistry(args.registry, model_path=args.speaker_model,
                               num_threads=args.threads)

    try:
        registry = load_registry()
    except ValueError as exc:
        # 旧后端或旧声纹前端建的注册表：模板不可比，备份后重建
        if args.dry_run:
            parser.exit(1, f"注册表与当前配置不兼容，且不能用 --dry-run：{exc}\n")
        backup = args.registry.with_suffix(args.registry.suffix + ".bak")
        args.registry.replace(backup)
        print(f"注册表与当前前端不兼容，已备份到 {backup}\n  ({exc})", file=sys.stderr)
        registry = load_registry()
    if not args.dry_run:
        if not enroll:
            parser.exit(1, "没有 *_enroll_*.wav，无法重新登记\n")
        for speaker, paths in sorted(enroll.items()):
            registry.enroll(speaker, paths)
            print(f"已登记 {speaker}: {len(paths)} 条", file=sys.stderr)
    elif not registry.speakers:
        parser.exit(1, f"--dry-run 但注册表为空: {args.registry}\n")

    rows = [{"wav": str(path), "expected_emotion": "", "expected_speaker": speaker}
            for path, speaker in tests]
    rows += [{"wav": str(path), "expected_emotion": "", "expected_speaker": "unknown"}
             for path in guests]

    detector = None
    if args.model_dir is not None:
        detector = Emotion2VecPerception(
            args.model_dir,
            emotion_threshold=args.emotion_threshold,
            num_threads=args.threads,
            speaker_registry=registry,
            speaker_threshold=args.speaker_threshold,
        )
    results, summary = evaluate_rows(
        rows,
        detector=detector,
        speaker_registry=None if detector is not None else registry,
        speaker_threshold=args.speaker_threshold,
        base_dir=args.recordings,
    )
    sweep = sweep_thresholds(results, speaker_threshold=args.speaker_threshold)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "manifest.csv").open("w", encoding="utf-8") as fh:
            fh.write("wav,expected_emotion,expected_speaker\n")
            for row in rows:
                fh.write(f"{Path(row['wav']).name},{row['expected_emotion']},{row['expected_speaker']}\n")
        (args.out_dir / "report.md").write_text(
            render_report_md(summary, results, sweep, details=True), encoding="utf-8"
        )
        (args.out_dir / "results.json").write_text(
            json.dumps({"summary": summary, "sweep": sweep, "results": results},
                       ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if sweep and sweep.get("speaker"):
        speaker = {k: v for k, v in sweep["speaker"].items() if k != "curve"}
        print(json.dumps({"speaker_sweep": speaker}, ensure_ascii=False, indent=2))
        enough = speaker["guest_samples"] >= 5 and speaker["enrolled_samples"] >= 5
        if enough and speaker.get("recommended"):
            best = speaker["recommended"].get("far<=0.01") or next(iter(speaker["recommended"].values()))
            print(
                f"\n建议阈值（EER 扫描，目标误认率 ≤1%）：{best['threshold']}"
                f"（漏识 {best['miss_rate'] * 100:.1f}%，误认 {best['false_accept_rate'] * 100:.1f}%）"
            )
        else:
            print(
                f"\n样本不足（登记用户测试 {speaker['enrolled_samples']} 条 / 访客测试 {speaker['guest_samples']} 条），"
                f"EER 阈值不可靠；先用分数间隔中点 {speaker['gap_midpoint']}"
                f"（登记最低 {speaker['score_stats']['enrolled_min']}、"
                f"访客最高 {speaker['score_stats']['guest_max']}）"
            )
        print(f"当前配置阈值：{args.speaker_threshold}；改动后记得同步 D 岗的 speaker_threshold")
    print()
    print(render_report_md(summary, results, sweep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
