"""One-shot board-side report for the group leader (A).

A runs this **on the Raspberry Pi** once, then sends back the generated JSON.
It collects the environment, verifies the model files, checks the speaker
registry, measures cold/warm latency and peak memory with 1 and 4 threads, and
runs one end-to-end ``perceive`` call.

    python -B -m paralinguistics.scripts.pi_report \
        --model-dir ~/mingtu-c-model \
        --recordings ~/mingtu-c-model/录音 \
        --speaker-registry ~/mingtu-c-model/speakers.json \
        --speaker-model ~/mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
        --out ~/mingtu-c-model/pi-report.json

Nothing personal is uploaded: the JSON only contains machine specs, timings,
model hashes, and the pseudonymous speaker IDs found in the registry.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_SHA256 = {
    "emotion2vec_plus_base.onnx":
        "218bb55eae31380df218724a27d78c94f8a91bc2bce0d530d3a6afc173f1f9ee",
    "wespeaker_zh_cnceleb_resnet34.onnx":
        "e7584940aeac8d5512d875e58ce6c09ba4ddad65d8128e1dac0d93aadd087ebb",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment() -> dict:
    env = {
        "uname_m": platform.machine(),
        "system": platform.system(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    board = Path("/proc/device-tree/model")
    if board.is_file():
        env["board"] = board.read_text(errors="ignore").strip("\x00\n ")
    else:
        env["board"] = platform.node()
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        total_kb = next((int(line.split()[1]) for line in meminfo.read_text().splitlines()
                         if line.startswith("MemTotal")), None)
        if total_kb:
            env["mem_total_mb"] = round(total_kb / 1024)
    try:
        import onnxruntime
        env["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        env["onnxruntime"] = None
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except ImportError:
        env["numpy"] = None
    try:
        import yaml  # noqa: F401
        env["pyyaml"] = "ok"
    except ImportError:
        env["pyyaml"] = "missing"
    return env


def check_models(model_dir: Path) -> list:
    results = []
    for name, expected in EXPECTED_SHA256.items():
        path = model_dir / name
        if not path.is_file():
            results.append({"model": name, "present": False})
            continue
        actual = sha256(path)
        results.append({
            "model": name,
            "present": True,
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "sha256": actual,
            "sha256_matches": actual == expected,
        })
    labels = model_dir / "labels.txt"
    results.append({"model": "labels.txt", "present": labels.is_file()})
    return results


def check_registry(path: Path) -> dict:
    if path is None or not path.is_file():
        return {"present": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "present": True,
        "backend": data.get("backend"),
        "frontend": data.get("frontend"),
        "speakers": sorted(data.get("speakers", {})),
    }


def run_bench(args, threads: int, wavs: list) -> dict:
    from paralinguistics.scripts.bench_latency import bench, markdown_row

    started = time.perf_counter()
    payload = bench(SimpleNamespace(
        model_dir=args.model_dir,
        emotion_threshold=0.75,
        threads=threads,
        speaker_registry=args.speaker_registry,
        speaker_model=args.speaker_model,
        speaker_threshold=0.85,
        repeat=args.repeat,
        wav=wavs,
    ))
    payload["wall_s"] = round(time.perf_counter() - started, 1)
    payload["markdown_row"] = markdown_row(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--recordings", default=None, type=Path,
                        help="组内录音目录；不给就用 --wav")
    parser.add_argument("--wav", nargs="*", default=[], type=Path)
    parser.add_argument("--speaker-registry", default=None, type=Path)
    parser.add_argument("--speaker-model", default=None, type=Path)
    parser.add_argument("--repeat", default=5, type=int)
    parser.add_argument("--max-files", default=3, type=int)
    parser.add_argument("--threads", default="1,4", help="要对比的线程数，逗号分隔")
    parser.add_argument("--skip-bench", action="store_true", help="只收集环境与模型信息")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    wavs = list(args.wav)
    if args.recordings is not None:
        wavs += sorted(args.recordings.glob("*.wav"))[: args.max_files]
    elif not wavs:
        parser.exit(1, "需要 --recordings 或 --wav\n")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": collect_environment(),
        "models": check_models(args.model_dir),
        "registry": check_registry(args.speaker_registry),
        "inputs": [w.name for w in wavs],
        "bench": {},
        "end_to_end": None,
    }

    if not args.skip_bench:
        for threads in [int(t) for t in str(args.threads).split(",") if t.strip()]:
            print(f"线程 {threads}：开始测量 ...", file=sys.stderr)
            report["bench"][f"threads_{threads}"] = run_bench(args, threads, wavs)

        from paralinguistics.perceive import Emotion2VecPerception

        detector = Emotion2VecPerception(
            args.model_dir,
            num_threads=int(str(args.threads).split(",")[0]),
            speaker_registry=args.speaker_registry,
            speaker_model=args.speaker_model,
        )
        result = detector.predict(wavs[0])
        report["end_to_end"] = {"wav": wavs[0].name, **result}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    env = report["environment"]
    print(f"板子：{env.get('board')} / {env['uname_m']} / {env['system']} {env['kernel']}")
    print(f"Python {env['python']}，onnxruntime {env.get('onnxruntime')}，numpy {env.get('numpy')}")
    for item in report["models"]:
        if item.get("present"):
            flag = "OK" if item.get("sha256_matches", True) else "校验值不一致！"
            print(f"  模型 {item['model']:38s} {flag}")
        else:
            print(f"  模型 {item['model']:38s} 缺失")
    if report["registry"].get("present"):
        print(f"  注册表：{report['registry']['speakers']}（{report['registry']['backend']} / "
              f"{report['registry']['frontend']}）")
    for key, payload in report["bench"].items():
        print(f"\n{key}:")
        print("| 设备 | 语音时长 | 加载 (ms) | 预热后中位 (ms) | 峰值内存 |")
        print("|---|---|---|---|---|")
        print(payload["markdown_row"])
    print(f"\n已写入 {args.out}，把这个文件发回即可。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
