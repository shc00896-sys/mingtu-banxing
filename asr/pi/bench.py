"""Run the packaged synthetic controls without opening an audio device."""

import argparse
import os
import time
from pathlib import Path

from asr.evaluation import check_runtime, compare_commands, run_wake_replay
from asr.evaluation.compare_commands import jsonl
from asr.pi.deploy import BASE, digest, inspect_release, target_info
from asr.pi.live import CONFIG, new_run, save_json
from asr.pi.metrics import command_results, full_streams, timing


def bench(root, phase):
    spec = inspect_release()
    run = new_run(root, "bench")
    fixtures = BASE / "fixtures"
    dialogue = BASE / "formal-d"
    clock = time.perf_counter()
    report = dict(
        status="running",
        host=target_info(),
        source="synthetic-file-replay",
        bundle_manifest_sha256=digest(BASE / "bundle.json"),
        b_baseline=spec["b_baseline"],
        formal_d=spec["formal_d"],
        phase=phase,
    )
    print(f"证据目录 {run.resolve()}", flush=True)
    try:
        if phase in ("all", "runtime"):
            report["runtime"] = check_runtime.check(
                fixtures / "wake/streams/n01_wake_faq.wav"
            )
        if phase in ("all", "wake"):
            wake = run_wake_replay.run(
                CONFIG, fixtures / "wake/manifest.json", dialogue, run / "wake"
            )
            cases = jsonl(run / "wake/cases.jsonl")
            wake["stream_compute"] = timing(r["run_ms"] for r in cases)
            wake["wake_compute"] = timing(
                e.get("asr_ms")
                for r in cases
                for e in r["events"]
                if e["event"] in ("wake", "wake_reject")
            )
            wake["command_decode"] = timing(
                e.get("asr_ms")
                for r in cases
                for e in r["events"]
                if e["event"] == "turn"
            )
            wake["guard_cases"] = {
                r["case_id"]: r["turn_status"]
                for r in cases
                if r["case_id"].startswith(("e0", "t01"))
            }
            report["wake"] = wake
        if phase in ("all", "commands"):
            report["commands"] = {}
            for scene in ("quiet", "noise"):
                src = fixtures / "commands" / scene
                out = run / "commands" / scene
                suite = compare_commands.run(
                    src / "manifest.jsonl", src / "labels.jsonl", dialogue, out
                )
                report["commands"][scene] = dict(
                    command_results(out), model_load_ms=suite["model_load_ms"]
                )
        if phase in ("all", "demo"):
            src = fixtures / "demo"
            report["demo"] = full_streams(
                jsonl(src / "trials.jsonl"),
                src,
                dialogue,
                run / "demo",
                "synthetic-file-replay",
            )
        # Recognition/task scores are experimental outcomes, not an installation gate.
        bad = report.get("wake", {}).get("failed_cases", [])
        report["status"] = "control_mismatch" if bad else "complete"
    except BaseException as exc:
        report.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=str(exc),
        )
        raise
    finally:
        report.update(
            process_peak_mib=check_runtime.peak_mib(),
            wall_seconds=round(time.perf_counter() - clock, 3),
        )
        save_json(run / "report.json", report)
        print(run / "report.json", flush=True)
    return int(bool(bad))


if __name__ == "__main__":
    if os.name == "posix":
        os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--phase", choices=("all", "runtime", "wake", "commands", "demo"), default="all"
    )
    p.add_argument("--out", type=Path, default=Path.home() / "mingtu-b-results")
    args = p.parse_args()
    raise SystemExit(bench(args.out, args.phase))
