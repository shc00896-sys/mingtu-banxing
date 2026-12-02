"""Standalone B microphone or WAV entry point. Emits flushed JSON and keeps the source of each result."""

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from asr.pi.deploy import BASE, digest, target_info
from asr.pi.microphone import backend_name, capture, list_devices
from asr.wake_stream import WakeAsrAdapter, load_config, wav_frames

CONFIG = BASE / "asr/wake_config_trained.json"


def new_run(root, label):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"{label}-{stamp}-{uuid4().hex[:8]}"
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    return path


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def live(args):
    from asr.evaluation.check_runtime import peak_mib

    folder = new_run(args.out, "live")
    report = dict(
        source="file-replay" if args.wav else "microphone",
        host=target_info(),
        input=str(args.wav.resolve())
        if args.wav
        else {"backend": backend_name(args.backend), "device": args.device},
        bundle_manifest_sha256=digest(BASE / "bundle.json")
        if (BASE / "bundle.json").is_file()
        else None,
        status="starting",
        turns=0,
        wakes=0,
    )
    save_json(folder / "run.json", report)
    print(f"证据目录 {folder.resolve()}", flush=True)
    started = time.perf_counter()
    try:
        adapter = WakeAsrAdapter(
            load_config(CONFIG), folder / "audio", session=folder.name
        )
        report.update(
            model_load_ms=round(1000 * (time.perf_counter() - started), 2),
            threshold=adapter.wake_head.threshold,
            decoder=adapter.cfg["command_decoder"],
        )
        source = (
            nullcontext(wav_frames(args.wav))
            if args.wav
            else capture(args.backend, args.device, args.seconds)
        )
        with (
            (folder / "events.jsonl").open("x", encoding="utf8") as f,
            source as frames,
        ):
            origin = time.perf_counter()
            print("READY · 等待唤醒；麦克风开头请留 0.4 秒环境声。", flush=True)
            for event in adapter.run(frames):
                elapsed = round(1000 * (time.perf_counter() - origin), 2)
                record = dict(event, elapsed_ms=elapsed)
                if not args.wav and event.get("end_ms") is not None:
                    record["elapsed_minus_segment_end_ms"] = round(
                        elapsed - event["end_ms"], 2
                    )
                report["turns"] += event["event"] == "turn"
                report["wakes"] += event["event"] == "wake"
                line = json.dumps(record, ensure_ascii=False)
                print(line, flush=True)
                f.write(line + "\n")
                f.flush()
        report["status"] = "complete"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report.update(
            process_peak_mib=peak_mib(),
            wall_ms=round(1000 * (time.perf_counter() - started), 2),
        )
        save_json(folder / "run.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--mic", action="store_true", help="仅在 A 释放麦克风后使用")
    group.add_argument("--wav", type=Path, help="不占麦克风的固定流回放")
    group.add_argument("--devices", action="store_true")
    p.add_argument("--backend", choices=("auto", "alsa", "portaudio"), default="auto")
    p.add_argument("--device")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--out", type=Path, default=Path.home() / "mingtu-b-results")
    args = p.parse_args()
    if args.devices:
        list_devices(args.backend)
    else:
        live(args)


if __name__ == "__main__":
    if os.name == "posix":
        os.umask(0o077)
    try:
        main()
    except KeyboardInterrupt:
        print("测试已中断，麦克风已释放", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"B 测试失败: {exc}", file=sys.stderr)
        raise SystemExit(1)
