"""Board-local entry point. Shipped as start.py in the private offline kit."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

if __package__:
    from . import deploy
    from .field import save
else:
    import deploy
    from field import save

KIT = Path(__file__).resolve().parent


def output(command):
    try:
        p = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=8,
            env=dict(os.environ, LC_ALL="C"),
        )
        return dict(code=p.returncode, text=(p.stdout + p.stderr).strip()[:12000])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(error=str(exc))


def device_info():
    info = deploy.probe()
    info.update(
        multiarch=sysconfig.get_config_var("MULTIARCH"),
        soabi=sysconfig.get_config_var("SOABI"),
        dpkg_architecture=output(["dpkg", "--print-architecture"]),
        user_long_bits=output(["getconf", "LONG_BIT"]),
        kernel=output(["uname", "-srvm"]),
        os_release=Path("/etc/os-release").read_text()
        if Path("/etc/os-release").is_file()
        else None,
        alsa_capture=output(["arecord", "-l"]),
    )
    return info


def install(abi, log):
    if __package__:
        from . import remote_release as rr
    else:
        import remote_release as rr
    meta = deploy.read_json(KIT / "release.json")
    app, wheels = meta["app"], meta["wheelhouse"][abi]
    nonce = uuid4().hex
    args = (nonce, abi, app["sha256"], wheels["sha256"])
    target = (
        rr.ROOT / "releases" / f"{app['sha256'][:16]}-{wheels['sha256'][:16]}-{abi}"
    )
    status = rr.release("status", *args)
    if status == "absent":
        inputs = [
            (KIT / app["name"], "app.tar.gz"),
            (KIT / wheels["name"], "wheels.tar"),
        ]
        for path, _ in inputs:
            if not path.is_file():
                raise FileNotFoundError(
                    f"私包缺少 {path.name}。请补同一 release.json 指定的 {abi} 包再复跑"
                )
        if shutil.disk_usage(Path.home()).free < 2 * 1024**3:
            raise OSError("用户目录可用空间不足 2 GiB，请保留诊断包")
        rr.release("stage", *args)
        try:
            for path, name in inputs:
                dest = rr.ROOT / "incoming" / nonce / name
                try:
                    os.link(path, dest)
                except OSError:
                    shutil.copyfile(path, dest)
            rr.release("publish", *args)
        finally:
            rr.release("discard", *args)
    if status != "ready":
        print(
            "正在校验归档并在 B 私有目录离线安装，详细输出写入 install.log。",
            flush=True,
        )
        with log.open("w", encoding="utf8") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(target / "app/asr/pi/deploy.py"),
                    "install",
                    "--wheelhouse",
                    str(target / "wheels"),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        rr.release("installed", *args)
    return target


def private_zip(folder, destination):
    temp = destination.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(folder.rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and p.resolve().is_relative_to(folder.resolve())
                and p.suffix.lower()
                in {".json", ".jsonl", ".csv", ".wav", ".log", ".txt"}
            ):
                z.write(p, p.relative_to(folder).as_posix())
    temp.replace(destination)


@contextmanager
def batch_owner(folder):
    import fcntl

    with (folder / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("同一批采集已在运行，请继续使用原终端") from exc
        yield


def fixed(target, folder, env):
    # Retain event text and timings from the normal entry point; acceptance is protocol-level.
    app = target / "app"
    py = str(target / "venv/bin/python")
    wav = "fixtures/wake/streams/n01_wake_faq.wav"
    fixed_root = folder / "fixed"
    fixed_root.mkdir(exist_ok=True)
    with (folder / "release-check.json").open("w", encoding="utf8") as out:
        subprocess.run(
            [py, "-B", str(app / "asr/pi/deploy.py"), "check"],
            cwd=app,
            env=env,
            stdout=out,
            check=True,
        )
    subprocess.run(
        [py, "-B", "-m", "asr.pi.live", "--wav", wav, "--out", str(fixed_root)],
        cwd=app,
        env=env,
        check=True,
    )
    result = max(fixed_root.glob("live-*"), key=lambda p: p.stat().st_mtime_ns)
    report = deploy.read_json(result / "run.json")
    events = [
        json.loads(line)
        for line in (result / "events.jsonl").read_text("utf8").splitlines()
    ]
    turns = [e for e in events if e["event"] == "turn"]
    if (
        report["status"] != "complete"
        or report["wakes"] != 1
        or len(turns) != 1
        or turns[0]["status"] != "ok"
        or not turns[0]["text"]
        or not turns[0]["deliver_to_d"]
    ):
        raise ValueError("固定阳性流未得到一条可交付的转写，请查看 fixed/ 下的事件")
    return dict(
        source="synthetic-file-replay",
        model_load_ms=report["model_load_ms"],
        process_peak_mib=report["process_peak_mib"],
        turn_id=turns[0]["turn_id"],
        raw_text=turns[0]["text"],
        asr_ms=turns[0].get("asr_ms"),
    )


def execute(args, folder, report):
    host = device_info()
    save(folder / "device.json", host)
    manifest = deploy.read_json(KIT / "kit-files.json")
    deploy.verified_files(KIT, manifest["controls"])
    report["kit"] = manifest.get("version")
    report["abi"] = host["host"]["abi"]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "PIP_")) and k != "VIRTUAL_ENV"
    }
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
    )
    target = None
    problems = list(host["target_errors"])
    if not problems:
        try:
            target = install(report["abi"], folder / "install.log")
            env["PYTHONPATH"] = str(target / "app")
            report["fixed"] = fixed(target, folder, env)
        except (
            OSError,
            KeyError,
            ValueError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as exc:
            problems.append(f"{type(exc).__name__}: {exc}")
            target = None
    report.update(
        runtime_problems=problems, mode="frozen-asr" if target else "capture-only"
    )
    save(folder / "run.json", report)
    if problems:
        print("板上推理暂不可用。可保留原声和诊断：" + " / ".join(problems), flush=True)
    if args.replay_only:
        report["status"] = "fixed_complete" if target else "runtime_unavailable"
        return 0 if target else 3
    progress = folder / "commands/progress.json"
    collected = bool(
        args.phase2
        and progress.is_file()
        and len(deploy.read_json(progress)["rows"]) == 30
    )
    report["scoring_this_invocation"] = bool(target) if args.phase2 else None
    if not args.fixtures and not collected:
        print("组长请确认 A 已正常释放麦克风，周围人员同意此次组内录音。", flush=True)
        try:
            consent = input("可开始输入 y 并回车；直接回车仅保存目前的结果 > ")
        except EOFError:
            consent = ""
        if consent.strip().lower() != "y":
            report["status"] = "microphone_deferred"
            return 2
    field = [
        str(target / "venv/bin/python") if target else sys.executable,
        "-B",
        str(KIT / "field.py"),
        "--out",
        str(folder),
        "--speaker",
        args.speaker,
    ]
    if target:
        field.extend(["--app", str(target / "app")])
    else:
        field.append("--capture-only")
    if args.fixtures:
        field.extend(["--fixtures", str(args.fixtures.resolve())])
    if args.device:
        field.extend(["--device", args.device])
    if args.phase2:
        field.extend(["--scene", args.phase2])
    with (folder / "field-errors.log").open("a", encoding="utf8") as errors:
        code = subprocess.run(
            field, cwd=target / "app" if target else KIT, env=env, stderr=errors
        ).returncode
    if code:
        print("采集未全部完成，请查看结果包内 field-errors.log。", flush=True)
        errors = (
            (folder / "field-errors.log")
            .read_text("utf8", errors="replace")
            .splitlines()
        )
        if errors and code != 2:
            print(errors[-1], flush=True)
    if code != 0:
        report["status"] = "partial" if code == 2 else "field_error"
        return code
    report["status"] = (
        "collected_and_scored" if target else "collected_without_board_inference"
    )
    return 0 if target else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", choices=("quiet", "noise"))
    parser.add_argument("--speaker", default="lead01", type=str)
    parser.add_argument(
        "--device", help="仅使用 arecord -l 枚举出的直连输入，如 plughw:1,0"
    )
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument(
        "--fixtures", type=Path, help="软件验收专用的合成 WAV 目录，报告自动标记"
    )
    parser.add_argument("--out", type=Path, default=Path.home() / "mingtu-b-return")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.speaker):
        parser.error("使用匿名英文或数字代号")
    if args.phase2 and args.replay_only:
        parser.error("固定回放与第二阶段请分开执行")
    os.umask(0o077)
    stamp = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    )
    source = "synthetic" if args.fixtures else "field"
    name = (
        f"{source}-30-{args.speaker}-{args.phase2}"
        if args.phase2
        else f"{source}-first-{stamp}"
    )
    base = args.out.expanduser().resolve()
    folder = base / name
    folder.mkdir(mode=0o700, parents=True, exist_ok=bool(args.phase2))
    destination = base / f"{name}-PRIVATE.zip"
    report = dict(
        status="starting",
        source=source,
        phase=args.phase2 or "first",
        started_utc=stamp,
    )
    started = time.perf_counter()
    with batch_owner(folder):
        try:
            code = execute(args, folder, report)
        except (Exception, KeyboardInterrupt) as exc:
            code = 130 if isinstance(exc, KeyboardInterrupt) else 1
            report.update(
                status="interrupted" if code == 130 else "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            print(report["error"], file=sys.stderr)
        finally:
            report["wall_seconds"] = round(time.perf_counter() - started, 2)
            save(folder / "run.json", report)
            private_zip(folder, destination)
            print(f"组内回传文件 {destination}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
