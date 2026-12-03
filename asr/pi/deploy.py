"""Read-only preflight or an explicit, offline installation into this release's B-only venv."""

import argparse
import ctypes.util
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() if __file__ == "<stdin>" else (HERE.parent.parent if HERE.name == "pi" else HERE)
S1 = Path("speech/语音识别/wenet_expri/examples/s1")
MODEL = S1 / "pkd/avg_20.pt"
MODEL_SHA = "27a7a0d997f97884a0eeb50603552907921bb60525a000b2f70eba0274fe3919"
HEAD_SHA = "15da64962ba4cf46cd494f43a0ac09e9d20a69fa548d71c91373234bf77db978"
SUPPORTED = ("cp311", "cp312", "cp313", "cp314")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def device_model():
    for name in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            return Path(name).read_bytes().rstrip(b"\0").decode(errors="replace")
        except OSError:
            pass
    return None


def target_info():
    libc, version = platform.libc_ver()
    try:
        libc, version = os.confstr("CS_GNU_LIBC_VERSION").split()
    except (AttributeError, ValueError, OSError):
        pass
    abi = "cp%d%d" % sys.version_info[:2]
    return dict(
        os=platform.system(),
        machine=platform.machine(),
        bits=struct.calcsize("P") * 8,
        implementation=platform.python_implementation(),
        python=platform.python_version(),
        abi=abi,
        free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        libc=libc,
        libc_version=version,
        board_model=device_model(),
    )


def target_errors(env):
    problems = []
    if (
        env["os"] != "Linux"
        or env["machine"].lower() not in ("aarch64", "arm64")
        or env["bits"] != 64
    ):
        problems.append("需要 Linux ARM64 和 64 位用户空间")
    if (
        env["implementation"] != "CPython"
        or env["free_threaded"]
        or env["abi"] not in SUPPORTED
    ):
        problems.append("离线包支持标准 CPython 3.11–3.14，请提供现有兼容解释器路径")
    ver = env["libc_version"].split(".")
    if (
        env["libc"] != "glibc"
        or len(ver) < 2
        or not all(v.isdigit() for v in ver[:2])
        or tuple(map(int, ver[:2])) < (2, 28)
    ):
        problems.append("CPU wheel 需要 glibc 2.28 或更新版本")
    return problems


def verified_files(folder, expected):
    for name, checksum in expected.items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError(f"缺少清单文件或路径越界: {name}")
        if digest(path) != checksum:
            raise ValueError(f"SHA-256 校验失败: {name}")


def inspect_release():
    manifest = BASE / "bundle.json"
    if not manifest.is_file():
        raise ValueError("请先解开 B 的部署包（缺少 bundle.json）")
    spec = read_json(manifest)
    if spec.get("schema") != 1:
        raise ValueError("未知的部署包格式")
    verified_files(BASE, spec["sha256"])
    for path, expected in (
        (MODEL, MODEL_SHA),
        (Path("asr/models/xiaotu_wake.json"), HEAD_SHA),
    ):
        if spec["sha256"].get(path.as_posix()) != expected:
            raise ValueError(f"冻结权重不符或仅含 LFS 指针: {path}")
    return spec


def probe():
    env = target_info()
    versions = {}
    for name in ("torch", "torchaudio", "numpy", "sounddevice"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                mem[key + "_MiB"] = round(int(value.split()[0]) / 1024, 1)
    except OSError:
        pass
    return dict(
        host=env,
        target_errors=target_errors(env),
        python_exe=sys.executable,
        existing_packages=versions,
        arecord=shutil.which("arecord"),
        libasound=ctypes.util.find_library("asound"),
        libportaudio=ctypes.util.find_library("portaudio"),
        disk_free_MiB=shutil.disk_usage(BASE).free // 2**20,
        memory=mem,
    )


def install(wheelhouse):
    env = target_info()
    if errors := target_errors(env):
        raise ValueError("；".join(errors))
    spec = inspect_release()
    wheels = read_json(wheelhouse / "wheels.json")
    if set(wheels) != {p.name for p in wheelhouse.glob("*.whl")}:
        raise ValueError("离线 wheel 目录与清单不一致")
    verified_files(wheelhouse, wheels)
    for name in ("torch", "torchaudio"):
        if not any(
            f.startswith(f"{name}-2.11.0+cpu-{env['abi']}-{env['abi']}-")
            and f.endswith("_aarch64.whl")
            for f in wheels
        ):
            raise ValueError(f"{name} 的离线 wheel 与板端 ABI 不匹配")
    # Never reuse a shared venv or overwrite somebody else's installation.
    import fcntl
    import venv

    prefix = BASE.parent / "venv"
    owner = prefix / ".mingtu-b-owner"
    identity = (
        digest(BASE / "bundle.json")
        + " "
        + env["abi"]
        + " "
        + digest(wheelhouse / "wheels.json")
    )
    with (BASE.parent / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if prefix.is_symlink() or (
            prefix.exists() and (not owner.is_file() or owner.read_text() != identity)
        ):
            raise ValueError(f"拒绝修改未归属此 B 发布包的环境: {prefix}")
        prefix.mkdir(mode=0o700, exist_ok=True)
        owner.write_text(identity)
        venv.EnvBuilder(with_pip=False, symlinks=True).create(prefix)
        python = prefix / "bin/python"
        bootstrap = BASE / spec["pip_wheel"]
        isolated = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("PYTHON", "PIP_")) and k != "VIRTUAL_ENV"
        }
        isolated["PIP_CONFIG_FILE"] = os.devnull
        launcher = 'import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module("pip",run_name="__main__")'
        subprocess.run(
            [
                str(python),
                "-I",
                "-B",
                "-c",
                launcher,
                str(bootstrap),
                "--isolated",
                "--disable-pip-version-check",
                "--require-virtualenv",
                "install",
                "--no-index",
                "--no-cache-dir",
                "--no-compile",
                "--only-binary=:all:",
                "--find-links",
                str(wheelhouse),
                str(bootstrap),
                "-r",
                str(BASE / "asr/pi/requirements.txt"),
            ],
            env=isolated,
            check=True,
        )
        subprocess.run(
            [str(python), "-I", "-m", "pip", "check"], env=isolated, check=True
        )
        subprocess.run(
            [
                str(python),
                "-I",
                "-B",
                "-c",
                "import torch,torchaudio;from torchaudio.compliance.kaldi import fbank;"
                'assert torch.__version__.split("+")[0]==torchaudio.__version__.split("+")[0]=="2.11.0";'
                'print("torch",torch.__version__,"torchaudio",torchaudio.__version__,'
                '"fbank",list(fbank(torch.zeros(1,16000),num_mel_bins=80).shape))',
            ],
            env=isolated,
            check=True,
        )
    print(f"B venv ready: {python}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "operation",
        choices=("host", "check", "install", "verify"),
        default="check",
        nargs="?",
    )
    p.add_argument("--wheelhouse", type=Path)
    args = p.parse_args()
    if args.operation == "install":
        if not args.wheelhouse:
            p.error("install 需要 --wheelhouse")
        install(args.wheelhouse.resolve())
        return 0
    report = probe()
    if args.operation == "host":
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(bool(report["target_errors"]))
    try:
        spec = inspect_release()
        report.update(
            verified_files=len(spec["sha256"]),
            b_baseline=spec["b_baseline"],
            formal_d=spec["formal_d"],
        )
    except (OSError, ValueError, KeyError) as e:
        report["bundle_error"] = str(e)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(
        bool(
            report.get("bundle_error")
            or (args.operation == "check" and report["target_errors"])
        )
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"部署未完成: {exc}", file=sys.stderr)
        raise SystemExit(1)
