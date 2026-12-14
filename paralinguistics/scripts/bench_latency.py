"""Cold/warm latency and peak memory benchmark for the C-role models.

Run it on the laptop first, then on the Raspberry Pi; paste the JSON or the
markdown row into ``paralinguistics/README.md`` / ``docs/pi-deploy.md``.

    python -B -m paralinguistics.scripts.bench_latency \
        --model-dir ../mingtu-c-model \
        --speaker-registry ../mingtu-c-model/speakers.json \
        --speaker-model ../mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
        --repeat 5 test1.wav test2.wav

Reported numbers:

* ``load_ms``      - one-off model construction (session creation + file read)
* ``cold_ms``      - first prediction per file (includes ONNX warm-up)
* ``warm_median``  - median of ``--repeat`` predictions after a warm-up call
* ``peak_rss_mb``  - process peak RSS while the benchmark ran (model resident)

On macOS ``ru_maxrss`` is bytes, on Linux it is KiB; both are normalised here.
"""

import argparse
import json
import platform
import resource
import statistics
import sys
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from paralinguistics.perceive import Emotion2VecPerception  # noqa: E402
except ModuleNotFoundError as exc:
    sys.stderr.write(
        f"缺少运行依赖 {exc.name}。请在装好依赖的 Python 下运行：\n"
        "  ./.venv/bin/python -B -m paralinguistics.scripts.bench_latency ...\n"
        "（或 python3 -m venv .venv && . .venv/bin/activate && "
        "pip install -r paralinguistics/requirements.txt）\n"
    )
    sys.exit(1)


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 1)
    return round(rss / 1024, 1)


def bench(args):
    started = perf_counter()
    detector = Emotion2VecPerception(
        args.model_dir,
        emotion_threshold=args.emotion_threshold,
        num_threads=args.threads,
        speaker_registry=args.speaker_registry,
        speaker_model=args.speaker_model,
        speaker_threshold=args.speaker_threshold,
    )
    load_ms = (perf_counter() - started) * 1000.0

    per_file = []
    for wav in args.wav:
        cold_start = perf_counter()
        result = detector.predict(wav)
        cold_ms = (perf_counter() - cold_start) * 1000.0

        warm = []
        for _ in range(args.repeat):
            tick = perf_counter()
            detector.predict(wav)
            warm.append((perf_counter() - tick) * 1000.0)

        per_file.append({
            "wav": str(wav),
            "duration_s": _duration_s(wav),
            "cold_ms": round(cold_ms, 2),
            "warm_median_ms": round(statistics.median(warm), 2),
            "warm_min_ms": round(min(warm), 2),
            "warm_max_ms": round(max(warm), 2),
            "emotion": result["emotion"],
            "speaker": result["speaker"],
        })

    return {
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "settings": {
            "threads": args.threads,
            "emotion_threshold": args.emotion_threshold,
            "speaker_threshold": args.speaker_threshold,
            "repeat": args.repeat,
            "speaker_enabled": args.speaker_registry is not None,
        },
        "load_ms": round(load_ms, 2),
        "peak_rss_mb": peak_rss_mb(),
        "files": per_file,
    }


def _duration_s(path):
    import wave

    try:
        with wave.open(str(path), "rb") as stream:
            return round(stream.getnframes() / stream.getframerate(), 3)
    except Exception:  # noqa: BLE001 - 时长只是附注，读不出来不影响基准
        return None


def markdown_row(payload):
    files = payload["files"]
    if not files:
        return ""
    median = statistics.median(f["warm_median_ms"] for f in files)
    durations = [f["duration_s"] for f in files if f["duration_s"]]
    span = f"{min(durations):.1f}–{max(durations):.1f} s" if durations else "—"
    platform_text = f"{payload['platform']['system']} {payload['platform']['machine']}, Python {payload['platform']['python']}"
    return (
        f"| {platform_text} | {span} | {payload['load_ms']:.0f} | "
        f"{median:.0f} | {payload['peak_rss_mb']:.0f} MB |"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--speaker-registry", default=None, type=Path)
    parser.add_argument("--speaker-model", default=None, type=Path)
    parser.add_argument("--speaker-threshold", default=0.85, type=float)
    parser.add_argument("--emotion-threshold", default=0.75, type=float)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--repeat", default=5, type=int)
    parser.add_argument("--out", default=None, type=Path)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()

    payload = bench(args)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    print()
    print("| 设备 | 语音时长 | 加载 (ms) | 预热后中位 (ms) | 峰值内存 |")
    print("|---|---|---|---|---|")
    print(markdown_row(payload))


if __name__ == "__main__":
    main()
