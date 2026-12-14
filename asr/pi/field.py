"""Four short field trials, then optional command collections. Reuses the frozen B adapter."""

import argparse
import json
import os
import re
import subprocess
import time
import wave
from contextlib import nullcontext
from pathlib import Path

if __package__:
    from . import microphone
    from .deploy import digest
else:  # Also shipped beside the board-local launcher, outside the immutable model release.
    import microphone
    from deploy import digest

TRIALS = (
    ("call-silence", "小途小途", "只说一次，然后保持安静直到录音结束", 11),
    ("mention-say", "请说小途小途", "连贯说完整句，然后安静", 6),
    ("mention-no", "不用小途小途", "连贯说完整句，然后安静", 6),
    ("create", "创建出门清单", "先说“小途小途”，停约 1.5 秒，再说“创建出门清单”", 11),
)


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    os.replace(tmp, path)


def capture_device(requested):
    listing = subprocess.run(
        ["arecord", "-l"],
        capture_output=True,
        text=True,
        errors="replace",
        env=dict(os.environ, LC_ALL="C"),
        check=False,
    )
    if (
        listing.returncode
        and "no soundcards found" not in (listing.stderr or "").lower()
    ):
        raise RuntimeError(f"ALSA 枚举失败，请检查设备权限：{listing.stderr.strip()}")
    pairs = re.findall(r"^card (\d+):.*?device (\d+):", listing.stdout, re.M)
    devices = {f"plughw:{card},{dev}" for card, dev in pairs}
    if not devices:
        raise RuntimeError(
            "ALSA 未列出录音输入。请接入有采集通道的 USB 设备或核对已有阵列，再运行 --devices"
        )
    if len(devices) > 1 and not requested:
        print(listing.stdout, flush=True)
        requested = input(
            f"按实际麦克风从 {sorted(devices)} 选一个，输入完整设备名 > "
        ).strip()
    if requested:
        if requested not in devices:
            raise ValueError(
                f"请使用枚举到的直连输入 {sorted(devices)}，通过 --device 指定"
            )
        device = requested
    elif len(devices) == 1:
        device = devices.pop()
    else:
        raise RuntimeError(
            f"找到 {len(devices)} 个直连输入。请核对设备或用 --device 指定 {sorted(devices)}"
        )
    card, dev = device.split(":")[1].split(",")
    status = list(Path(f"/proc/asound/card{card}/pcm{dev}c").glob("sub*/status"))
    if not status or any(file.read_text().strip() != "closed" for file in status):
        raise RuntimeError(
            f"{device} 正在使用或占用状态不可读。留存报告，待主控正常释放后再运行"
        )
    return device


def open_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (
            1,
            2,
            16000,
            "NONE",
        ):
            raise ValueError(f"WAV 格式有误 {path}")
        while data := f.readframes(320):
            yield data


def tee_wav(frames, path, counts):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        for frame in frames:
            out.writeframesraw(frame)
            counts[0] += len(frame) // 2
            counts[1] += bool(any(frame))
            yield frame


def normalized(text):
    return re.sub(r"[\W_]+", "", text)


def verdict(key, events, expected):
    wakes = [e for e in events if e["event"] == "wake"]
    turns = [e for e in events if e["event"] == "turn"]
    rejected = any(
        e.get("event") == "wake_reject" and e.get("reason") != "wake_inference_error"
        for e in events
    )
    if any(
        e.get("reason") == "wake_inference_error" or e.get("status") == "error"
        for e in events
    ):
        return "inference_error"
    if key.startswith("mention"):
        if wakes or turns:
            return "false_wake"
        return "pass" if rejected else "no_candidate_review_audio"
    if len(wakes) != 1:
        return "missed_wake" if not wakes else "extra_wake"
    if len(turns) != 1:
        return "wrong_turn_count"
    turn = turns[0]
    if key == "call-silence":
        ok = (
            turn["status"] == "empty"
            and turn["reason"] == "no_speech_within_listen_wait"
            and not turn["deliver_to_d"]
        )
        return "pass" if ok else "unexpected_silence_result"
    if turn["status"] != "ok" or not turn["deliver_to_d"]:
        return "command_not_deliverable"
    return (
        "pass"
        if normalized(turn["text"]) == normalized(expected)
        else "transcript_differs"
    )


def first(args, device, *, make_adapter=None, peak_mib=None):
    report = {
        "source": "synthetic-file-replay" if args.fixtures else "physical-microphone",
        "mode": "capture-only" if args.capture_only else "frozen-asr",
        "device": device,
        "sample_rate": 16000,
        "channels": 1,
        "bits": 16,
        "trials": [],
        "model_load_ms": None,
        "process_peak_mib": None,
    }
    adapter = None
    try:
        if not args.capture_only:
            from asr.wake_stream import WakeAsrAdapter, load_config

            if peak_mib is None:
                from asr.evaluation.check_runtime import peak_mib
            if make_adapter is None:
                make_adapter = WakeAsrAdapter

            start = time.perf_counter()
            adapter = make_adapter(
                load_config(args.app / "asr/wake_config_trained.json"),
                args.out / "segments",
                session=args.out.name,
            )
            report.update(
                model_load_ms=round((time.perf_counter() - start) * 1000, 2),
                threshold=adapter.wake_head.threshold,
                decoder=adapter.cfg["command_decoder"],
            )
        for key, reference, prompt, seconds in TRIALS:
            folder = args.out / key
            folder.mkdir()
            row = dict(id=key, prompt=prompt, reference=reference, status="starting")
            report["trials"].append(row)
            save(args.out / "first.json", report)
            if args.fixtures:
                source = nullcontext(open_wav(args.fixtures / (key + ".wav")))
            else:
                instruction = (
                    prompt if key == "create" else f"请念“{reference}”。{prompt}"
                )
                print(f"\n{instruction}。本轮 {seconds} 秒。", flush=True)
                if input("回车开始，q 保存退出 > ").strip().lower() == "q":
                    row["status"] = "interrupted"
                    return 2
                device = capture_device(device)  # recheck after the operator's pause
                report["device"] = row["device"] = device
                source = microphone.capture("alsa", device, seconds)
            wav = folder / "input.wav"
            events = []
            counts = [0, 0]
            with (
                source as frames,
                (folder / "events.jsonl").open("x", encoding="utf8") as log,
            ):
                print("开始，先留半秒环境声。", flush=True)
                clock = time.perf_counter()
                stream = tee_wav(frames, wav, counts)
                try:
                    if adapter:
                        for event in adapter.run(stream):
                            item = dict(
                                event,
                                elapsed_ms=round(
                                    (time.perf_counter() - clock) * 1000, 2
                                ),
                            )
                            if item.get("audio"):
                                item["audio"] = (
                                    Path(item["audio"]).relative_to(args.out).as_posix()
                                )
                            print(json.dumps(item, ensure_ascii=False), flush=True)
                            log.write(json.dumps(item, ensure_ascii=False) + "\n")
                            log.flush()
                            events.append(item)
                    for _ in stream:
                        pass
                finally:
                    stream.close()
                    row.update(
                        samples=counts[0],
                        wall_ms=round((time.perf_counter() - clock) * 1000, 2),
                    )
                    if wav.exists():
                        row.update(
                            wav=wav.relative_to(args.out).as_posix(), sha256=digest(wav)
                        )
            if not counts[1]:
                row["status"] = "invalid_silent_input"
            elif not adapter:
                row["status"] = "recorded_without_inference"
            else:
                row["status"] = verdict(key, events, reference)
            row["wake_count"] = (
                sum(e["event"] == "wake" for e in events) if adapter else None
            )
            row["raw_turns"] = [
                dict(
                    turn_id=e["turn_id"],
                    text=e["text"],
                    status=e["status"],
                    reason=e["reason"],
                    asr_ms=e.get("asr_ms"),
                )
                for e in events
                if e["event"] == "turn"
            ]
            print(f"{key}  {row['status']}", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        if report["trials"]:
            report["trials"][-1].update(
                status="error", error=f"{type(exc).__name__}: {exc}"
            )
        raise
    finally:
        if adapter:
            report["process_peak_mib"] = peak_mib()
        report["trial_status"] = {r["id"]: r["status"] for r in report["trials"]}
        save(args.out / "first.json", report)


def commands(args, device):
    # The same capture manifest can be scored after a capture-only run. Reference text stays in labels.
    texts = (
        (
            Path(__file__).with_name("commands.txt")
            if not __package__
            else Path(__file__).parents[1] / "evaluation/commands.txt"
        )
        .read_text("utf-8-sig")
        .splitlines()
    )
    texts = [s.strip() for s in texts if s.strip()]
    if len(texts) != 30:
        raise ValueError("领域指令表应为 30 条")
    folder = args.out / "commands"
    folder.mkdir(exist_ok=True)
    progress = folder / "progress.json"
    seal = folder / "frozen.json"
    if seal.exists():
        for name, expected in json.loads(seal.read_text("utf8"))["files"].items():
            if (
                name not in {"manifest.jsonl", "labels.jsonl", "progress.json"}
                or digest(folder / name) != expected
            ):
                raise ValueError("已封存的逐条记录发生变化，请保留现场")
    identity = dict(
        source="synthetic-file-replay" if args.fixtures else "physical-microphone",
        speaker=args.speaker,
        scene=args.scene,
        split="dev",
        commands=texts,
    )
    if progress.exists():
        state = json.loads(progress.read_text("utf8"))
        if state["protocol"] != identity:
            raise ValueError("续录目录的场景、说话人或指令表不符")
    else:
        state = dict(protocol=identity, rows=[])
        save(progress, state)
    for row in state["rows"]:
        if row.get("wav") and digest(folder / row["wav"]) != row["sha256"]:
            raise ValueError(f"续录文件校验失败 {row['wav']}")
    for i in range(len(state["rows"]), len(texts)):
        key = f"cmd{i + 1:02d}"
        path = folder / (key + ".wav")
        row = dict(turn_id=key, session_id=key, turn_index=1)
        while True:
            if args.fixtures:
                source = nullcontext(open_wav(args.fixtures / (key + ".wav")))
            else:
                choice = (
                    input(f"{i + 1}/30  {texts[i]}  回车开录，s 跳过，q 续录 > ")
                    .strip()
                    .lower()
                )
                if choice == "q":
                    return 2
                if choice == "s":
                    row["status"] = "skip"
                    break
                if choice:
                    continue
                device = capture_device(device)
                source = microphone.capture("alsa", device, 7)
            counts = [0, 0]
            tmp = path.with_suffix(".part")
            with source as frames:
                print("开始，留半秒再念。", flush=True)
                for _ in tee_wav(frames, tmp, counts):
                    pass
            if not counts[1]:
                raise RuntimeError(f"{key} 全零输入，请核对设备再续录")
            if not args.fixtures:
                choice = input("回车保留，r 重录，q 丢弃本条并续录 > ").strip().lower()
                if choice == "q":
                    return 2
                if choice:
                    continue
            os.replace(tmp, path)
            row.update(status="ok", wav=path.name, sha256=digest(path), device=device)
            break
        state["rows"].append(row)
        save(progress, state)
    manifest = folder / "manifest.jsonl"
    labels = folder / "labels.jsonl"

    def lines(path, rows):
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf8"
        )

    lines(
        manifest,
        [
            {k: r[k] for k in ("turn_id", "session_id", "turn_index", "wav", "sha256")}
            for r in state["rows"]
            if r["status"] == "ok"
        ],
    )
    lines(
        labels,
        [
            dict(turn_id=r["turn_id"], session_id=r["session_id"], text=text)
            for r, text in zip(state["rows"], texts)
        ],
    )
    frozen = dict(
        source=identity["source"],
        split="dev",
        scene=args.scene,
        planned=30,
        recorded=sum(r["status"] == "ok" for r in state["rows"]),
        files={p.name: digest(p) for p in (manifest, labels, progress)},
    )
    if seal.exists() and json.loads(seal.read_text("utf8")) != frozen:
        raise ValueError("第二阶段已封存的清单校验失败")
    if not seal.exists():
        save(seal, frozen)
    if not args.capture_only and manifest.stat().st_size:
        from asr.evaluation.compare_commands import run
        from asr.evaluation.check_runtime import peak_mib
        from asr.pi.metrics import command_results

        out = folder / "scores"
        out.mkdir(exist_ok=True)
        suite = run(manifest, labels, args.app / "formal-d", out)
        save(
            out / "board-report.json",
            dict(
                command_results(out),
                model_load_ms=suite["model_load_ms"],
                planned=30,
                recorded=sum(r["status"] == "ok" for r in state["rows"]),
                process_peak_mib=peak_mib(),
                source=identity["source"],
                scene=args.scene,
                split="dev",
            ),
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--scene", choices=("quiet", "noise"))
    parser.add_argument("--speaker", default="lead01")
    args = parser.parse_args()
    # Completed phase-two collections can be rescored with the microphone still owned by A.
    return commands(args, args.device) if args.scene else first(args, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
