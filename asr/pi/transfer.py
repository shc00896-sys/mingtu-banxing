"""Run one B operation through the existing OpenSSH client. Host keys must already be trusted."""

import argparse
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent


def archive(kit, entry):
    path = kit / entry["name"]
    if not path.is_file() or not path.resolve().is_relative_to(kit.resolve()):
        raise ValueError(f"离线文件缺失: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"本机 SHA-256 不符: {path.name}")
    return path


class Link:
    def __init__(self, target, port, python, config=None):
        if not re.fullmatch(
            r"([A-Za-z0-9_][\w.-]*@)?[A-Za-z0-9_][\w.-]*", target, re.ASCII
        ):
            raise ValueError(
                "使用有效的 SSH 别名、主机名或 user@host；IPv6 或跳板可配入 SSH 别名"
            )
        if (port is not None and not 1 <= port <= 65535) or not re.fullmatch(
            r"(?:/[a-zA-Z0-9_./+-]+/)?python3(?:\.\d+)?", python
        ):
            raise ValueError("SSH 端口或远端 Python 路径无效")
        self.target = target
        self.port = str(port) if port is not None else None
        self.python = python
        self.options = (["-F", str(config.resolve())] if config else []) + [
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
        ]

    def command(self, cmd, tty=False):
        return [
            "ssh",
            "-t" if tty else "-T",
            *(["-p", self.port] if self.port else []),
            *self.options,
            self.target,
            cmd,
        ]

    def ssh(self, cmd, stdin=None, capture=False, tty=False, check=True):
        return subprocess.run(
            self.command(cmd, tty), input=stdin, capture_output=capture, check=check
        )

    def script(self, name, *args, binary=False):
        result = self.ssh(
            shlex.join([self.python, "-B", "-", *args]),
            (HERE / name).read_bytes(),
            capture=True,
            check=False,
        )
        if result.stderr:
            sys.stderr.buffer.write(result.stderr)
            sys.stderr.flush()
        if result.returncode:
            if result.stdout:
                print(
                    result.stdout.decode("utf-8", errors="replace").strip(), flush=True
                )
            raise RuntimeError(f"SSH／远端检查退出 {result.returncode}")
        return result.stdout if binary else result.stdout.decode("utf-8").strip()

    def put(self, file, remote):
        cmd = "umask 077 && set -C && cat > " + shlex.quote(remote)
        with file.open("rb") as stream:
            subprocess.run(self.command(cmd), stdin=stream, check=True)


RUN_PATTERN = r"bench-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}"


def download_report(link, run, out):
    if not run or not re.fullmatch(RUN_PATTERN, run):
        raise ValueError("report --run 需要 bench 打印的完整目录名")
    data = link.script("export_report.py", run, binary=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.testzip() or "report.json" not in archive.namelist():
            raise ValueError("板端报告 ZIP 校验失败")
    checksum = hashlib.sha256(data).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run}-{checksum[:12]}.zip"
    # Only complete archives become visible, including on a repeated download.
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=out) as staging:
            tmp = Path(staging) / "report.zip"
            tmp.write_bytes(data)
            tmp.replace(path)
    elif path.read_bytes() != data:
        raise ValueError(f"本地同名文件校验失败: {path}")
    print(f"{path.resolve()}  SHA-256 {checksum}", flush=True)


def run_bench(link, cmd, phase, out):
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"ssh-{phase}-{uuid4().hex[:8]}.log"
    print(f"本机日志 {log.resolve()}", flush=True)
    run_name = None
    with log.open("xb", buffering=0) as transcript:
        transcript.write(f"{link.target}  bench --phase {phase}\n".encode())
        with subprocess.Popen(
            link.command(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        ) as process:
            try:
                for line in process.stdout:
                    transcript.write(line)
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                    if line.startswith("证据目录 ".encode()):
                        name = line.decode("utf8", "replace").strip().rsplit("/", 1)[-1]
                        if re.fullmatch(RUN_PATTERN, name):
                            run_name = name
            except KeyboardInterrupt:
                process.terminate()
                raise
            status = process.wait()
        transcript.write(f"\nSSH exit {status}\n".encode())
    if status:
        raise RuntimeError(f"固定回放退出 {status}，完整终端输出在 {log.resolve()}")
    if not run_name:
        raise ValueError(f"回放已退出，未取得本轮目录名。请核对 {log.resolve()}")
    download_report(link, run_name, out)


def run(args):
    link = Link(args.target, args.port, args.python, args.ssh_config)
    if args.action == "report":
        download_report(link, args.run, args.out)
        return
    host = json.loads(link.script("deploy.py", "host"))
    if args.action == "check":
        print(json.dumps(host, ensure_ascii=False, indent=2))
        return
    abi = host["host"]["abi"]
    kit = args.kit.resolve()
    index = json.loads((kit / "release.json").read_text("utf-8-sig"))
    app, wheels = index["app"], index["wheelhouse"][abi]
    a, w = app["sha256"], wheels["sha256"]
    nonce = uuid4().hex

    def remote(action):
        return link.script("remote_release.py", action, nonce, abi, a, w)

    location = f".local/share/mingtu-b/releases/{a[:16]}-{w[:16]}-{abi}"
    status = remote("status")
    if args.action == "deploy":
        if status == "absent":
            app_file, wheels_file = archive(kit, app), archive(kit, wheels)
            if remote("stage") == "upload":
                target = ".local/share/mingtu-b/incoming/" + nonce + "/"
                try:
                    link.put(app_file, target + "app.tar.gz")
                    link.put(wheels_file, target + "wheels.tar")
                    remote("publish")
                except BaseException:
                    try:
                        remote("discard")
                    except (RuntimeError, OSError) as exc:
                        print(
                            f"此次 B 临时上传可能留在 {target}；清理连接未完成: {exc}",
                            file=sys.stderr,
                        )
                    raise
        cmd = shlex.join(
            [
                args.python,
                "-B",
                "asr/pi/deploy.py",
                "install",
                "--wheelhouse",
                "../wheels",
            ]
        )
    else:
        if status != "ready":
            raise ValueError("此版本尚未部署，请先执行 deploy")
        base = ["../venv/bin/python", "-B", "-m"]
        mic = ["--backend", args.backend] + (
            ["--device", args.device] if args.device else []
        )
        if args.action == "bench":
            argv = base + ["asr.pi.bench", "--phase", args.phase]
        elif args.action == "devices":
            argv = base + ["asr.pi.live", "--devices", "--backend", args.backend]
        elif args.action == "live":
            argv = base + ["asr.pi.live", "--mic", "--seconds", str(args.seconds), *mic]
        elif args.action == "record":
            if not all((args.part, args.speaker, args.scene, args.split)):
                raise ValueError("record 需要 --part --speaker --scene --split")
            argv = base + [
                "asr.pi.record",
                args.part,
                "--speaker",
                args.speaker,
                "--scene",
                args.scene,
                "--split",
                args.split,
                "--notes",
                args.notes,
                *mic,
            ]
        cmd = shlex.join(argv)
        if args.action in ("live", "record") and args.mic_lock:
            if not args.mic_lock.startswith("/"):
                raise ValueError("--mic-lock 需要 A 与 B 约定的板端绝对路径")
            cmd = "MINGTU_MIC_LOCK=" + shlex.quote(args.mic_lock) + " " + cmd
    cmd = 'cd "$HOME"/' + shlex.quote(location + "/app") + " && " + cmd
    if args.action == "bench":
        run_bench(link, cmd, args.phase, args.out)
    else:
        link.ssh(cmd, tty=args.action == "record")
        if args.action == "deploy":
            remote("installed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target")
    p.add_argument(
        "action",
        choices=("check", "deploy", "bench", "devices", "live", "record", "report"),
    )
    p.add_argument("--run", help="固定回放打印的目录名，用于 report")
    p.add_argument(
        "--out",
        type=Path,
        default=Path.cwd() / "板端回放结果",
        help="bench 和 report 的本机日志与回放 ZIP 目录",
    )
    p.add_argument("--kit", type=Path, default=HERE)
    p.add_argument("--port", type=int)
    p.add_argument("--python", default="python3")
    p.add_argument("--ssh-config", type=Path, help="可选，使用单独的 OpenSSH 配置")
    p.add_argument("--notes", default="")
    p.add_argument(
        "--phase", choices=("all", "runtime", "wake", "commands", "demo"), default="all"
    )
    p.add_argument("--backend", choices=("auto", "alsa", "portaudio"), default="auto")
    p.add_argument("--device")
    p.add_argument("--mic-lock", help="live/record 使用的板端共享麦克风锁绝对路径")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--part", choices=("wake", "demo", "commands"))
    p.add_argument("--speaker")
    p.add_argument("--scene", choices=("quiet", "noise"))
    p.add_argument("--split", choices=("dev", "test"))
    try:
        run(p.parse_args())
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
