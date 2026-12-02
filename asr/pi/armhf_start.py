"""Run the private armhf kit with the system Python. All operating-system and audio settings are read-only."""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import sysconfig
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

KIT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(KIT / "app"))
from asr.pi import microphone
from asr.pi.deploy import digest, verified_files
from asr.pi.field import capture_device, save, tee_wav
from asr.pi.leader import device_info, output, private_zip


def probe():
    host = device_info()
    host.pop("target_errors", None)  # The original wheel checks target ARM64.
    host["required_abi"] = "arm-linux-gnueabihf"
    host["lsusb"] = output(["lsusb"])
    host["alsa_playback"] = output(["aplay", "-l"])
    for k, n in (("alsa_cards", "cards"), ("alsa_pcm", "pcm")):
        path = Path("/proc/asound") / n
        host[k] = path.read_text(errors="replace") if path.is_file() else None
    host["capture_nodes"] = [
        dict(
            name=p.name, readable=os.access(p, os.R_OK), writable=os.access(p, os.W_OK)
        )
        for p in sorted(Path("/dev/snd").glob("pcm*c"))
    ]
    return host


def microphone_test(folder, requested):
    device = capture_device(requested)
    wav = folder / "mic-check.wav"
    counts = [0, 0]
    samples = array("h")
    with microphone.capture("alsa", device, 3) as source:
        print("开始：留半秒，再说“录音测试一二三”。", flush=True)
        for block in tee_wav(source, wav, counts):
            samples.frombytes(block)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(map(abs, samples), default=0)
    rms = math.sqrt(sum(x * x for x in samples) / len(samples)) if samples else 0
    result = dict(
        device=device,
        rate=16000,
        channels=1,
        bits=16,
        frames=len(samples),
        peak=peak,
        rms_dbfs=round(20 * math.log10(rms / 32768), 2) if rms else None,
        full_scale=sum(x in (-32768, 32767) for x in samples),
        sha256=digest(wav),
    )
    save(folder / "mic-check.json", result)
    if len(samples) != 48000 or not peak:
        raise ValueError("录音截断或全零，请核对输入设备")
    return 0


def run_model(args, folder):
    if (
        struct.calcsize("P") != 4
        or sysconfig.get_config_var("MULTIARCH") != "arm-linux-gnueabihf"
        or sys.implementation.cache_tag != "cpython-313"
    ):
        raise ValueError("此包要求板上现有 CPython 3.13、32 位 armhf 用户空间")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "LD_")) and k != "VIRTUAL_ENV"
    }
    env.update(
        PYTHONPATH=os.pathsep.join([str(KIT / "app"), str(KIT / "runtime/py")]),
        LD_LIBRARY_PATH=str(KIT / "runtime/lib"),
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
    )
    cmd = [
        sys.executable,
        "-B",
        "-S",
        "-m",
        "asr.pi.armhf_run",
        "--kit",
        str(KIT),
        "--out",
        str(folder),
    ]
    if args.mic_four:
        cmd.append("--mic")
        if args.device:
            cmd.extend(["--device", args.device])
    with (folder / "runtime-errors.log").open("w", encoding="utf8") as log:
        return subprocess.run(cmd, env=env, stderr=log).returncode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--devices", action="store_true", help="仅列出声卡和输入设备")
    modes.add_argument("--mic-check", action="store_true", help="3 秒采音检查")
    modes.add_argument("--mic-four", action="store_true", help="实体录音端到端四轮")
    p.add_argument("--device", help="如 plughw:1,0，仅选枚举到的实际输入")
    p.add_argument("--out", type=Path, default=Path.home() / "mingtu-b-return32")
    args = p.parse_args()
    os.umask(0o077)
    folder = args.out.resolve() / (
        "b32-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid4().hex[:8]
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    mode = (
        "devices"
        if args.devices
        else "mic-check"
        if args.mic_check
        else "mic-four"
        if args.mic_four
        else "fixed"
    )
    report = dict(
        mode=mode,
        backend="onnxruntime-cpu-armhf",
        source={
            "devices": "device-metadata",
            "mic-check": "physical-microphone",
            "mic-four": "physical-microphone",
            "fixed": "synthetic-file-replay",
        }[mode],
    )
    started = time.perf_counter()
    code = 1
    try:
        host = probe()
        save(folder / "device.json", host)
        print(
            host["alsa_capture"].get("text") or host["alsa_capture"].get("error"),
            flush=True,
        )
        if args.devices:
            code = 0
        else:
            if args.mic_check or args.mic_four:
                if (
                    input("请组长确认 A 已正常释放麦克风且同意组内录音，输入 y 开始 > ")
                    .strip()
                    .lower()
                    != "y"
                ):
                    report["status"] = "microphone_deferred"
                    return 2
            if args.mic_check:
                code = microphone_test(folder, args.device)
            else:
                manifest = json.loads((KIT / "integrity.json").read_text("utf8"))
                verified_files(KIT, manifest)
                code = run_model(args, folder)
                if code:
                    log = (
                        (folder / "runtime-errors.log")
                        .read_text("utf8", errors="replace")
                        .splitlines()
                    )
                    if log:
                        print(log[-1], flush=True)
        report["status"] = (
            "complete" if code == 0 else "field_incomplete" if code == 2 else "failed"
        )
    except (Exception, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    finally:
        report["wall_seconds"] = round(time.perf_counter() - started, 2)
        save(folder / "run.json", report)
        dest = folder.with_name(folder.name + "-PRIVATE.zip")
        private_zip(folder, dest)
        print(f"组内回传文件 {dest}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
