"""Build the deployable B release from a local checkout, formal D and verified synthetic fixtures."""

import argparse
import gzip
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import wave
from pathlib import Path

from asr.pi.deploy import BASE, HEAD_SHA, MODEL, MODEL_SHA, S1, digest, read_json

B_BASELINE = "22e4e481e88ab07a2fd4ea25e0ba272309700d3a"
D_SHA = "a650dd30f5447d862228feaa97ad4293b2ac133b"
WAKE_MANIFEST = "e0760bc436acd2cdb6b8dcc9bfe75908d7877e1af75b6390e3c2f03f920dbe9c"


def write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )


def rows(path):
    return [
        json.loads(s) for s in path.read_text("utf-8-sig").splitlines() if s.strip()
    ]


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (
            16000,
            1,
            2,
            "NONE",
        ):
            raise ValueError(f"fixture format: {path}")
        return f.readframes(f.getnframes())


def write_wav(path, data):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(data)


def assemble(app, dialogue, wake, commands, pip_wheel):
    head = subprocess.check_output(
        ["git", "-C", str(dialogue), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != D_SHA:
        raise ValueError("请传入正式 D PR #1 的固定工作树")
    subprocess.run(
        [
            "git",
            "-C",
            str(dialogue),
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "dialogue",
            "data/faq",
        ],
        check=True,
    )
    if (
        digest(BASE / MODEL) != MODEL_SHA
        or digest(BASE / "asr/models/xiaotu_wake.json") != HEAD_SHA
    ):
        raise ValueError("冻结权重缺失或不是完整的 LFS 对象")
    required = [
        "asr/" + n
        for n in (
            "__init__.py",
            "recognize.py",
            "audio_contract.py",
            "endpoint.py",
            "wake_stream.py",
            "wake_head.py",
            "rerank.py",
            "dialogue_bridge.py",
            "wake_config_trained.json",
            "wake_config_adaptive.json",
            "wake_config.json",
            "models/xiaotu_wake.json",
        )
    ]
    required += [
        "asr/evaluation/" + n
        for n in (
            "check_runtime.py",
            "collection.py",
            "compare_commands.py",
            "commands.txt",
            "run_manifest.py",
            "run_wake_replay.py",
        )
    ]
    required += [
        str(S1 / p)
        for p in (
            "pkd/avg_20.pt",
            "pkd/train.yaml",
            "pkd/global_cmvn",
            "data/lang_char.txt",
        )
    ]
    sources = (
        subprocess.check_output(
            ["git", "-C", str(BASE), "ls-files", "-z", "--", (S1 / "wenet").as_posix()]
        )
        .decode()
        .split("\0")
    )
    required += [n for n in sources if n.endswith(".py")]
    required += [
        "asr/pi/" + n
        for n in (
            "deploy.py",
            "live.py",
            "microphone.py",
            "metrics.py",
            "record.py",
            "bench.py",
            "README.md",
            "requirements.txt",
        )
    ]
    for rel in required:
        copy(BASE / rel, app / rel)
    for name in (
        "dialogue/__init__.py",
        "dialogue/engine.py",
        "dialogue/faq.py",
        "dialogue/demo.jsonl",
        "data/faq/QA.csv",
        "data/faq/domain_terms.csv",
    ):
        copy(dialogue / name, app / "formal-d" / name)
    if digest(wake / "manifest.json") != WAKE_MANIFEST:
        raise ValueError("20 流输入清单与正式交付的合成回放不一致")
    spec = read_json(wake / "manifest.json")
    copy(wake / "manifest.json", app / "fixtures/wake/manifest.json")
    for case in spec["cases"]:
        rel = case["stream"]
        if (
            not re.fullmatch(r"streams/[A-Za-z0-9_.-]+\.wav", rel)
            or digest(wake / rel) != case["sha256"]
        ):
            raise ValueError(f"回放输入不符: {rel}")
        copy(wake / rel, app / "fixtures/wake" / rel)
    wake_clip = wake / "clips/wake.wav"
    if digest(wake_clip) != spec["clips_sha256"]["wake"]:
        raise ValueError("唤醒源音频不符")
    # Keep the synthetic conditions separate. A new full-stream demo uses only the clean speech.
    demo_folder = app / "fixtures/demo"
    demo_folder.mkdir()
    demo = []
    trial_specs = rows(dialogue / "dialogue/demo.jsonl")
    for scene in ("quiet", "noise"):
        folder = commands / scene
        seal = read_json(folder / "frozen.json")
        if (
            seal.get("source") != "synthetic-Huihui"
            or seal["condition"] != scene
            or seal["recorded"] != 37
        ):
            raise ValueError("打包入口只接受既有 Huihui 合成验收批")
        for name in ("manifest.jsonl", "labels.jsonl"):
            if digest(folder / name) != seal["files"][name]:
                raise ValueError("合成批清单被修改")
        labels = {r["turn_id"]: r for r in rows(folder / "labels.jsonl")}
        manifest, gold = [], []
        out = app / "fixtures/commands" / scene
        out.mkdir(parents=True)
        for r in rows(folder / "manifest.jsonl"):
            tid = r["turn_id"]
            kind = tid.removeprefix("synthetic-huihui-" + scene + "-")
            if (
                not re.fullmatch(r"(cmd\d\d|demo[1-7])", kind)
                or Path(r["wav"]).name != r["wav"]
            ):
                raise ValueError(f"非指定合成样本: {tid}")
            wav = folder / r["wav"]
            if (
                digest(wav) != seal["files"][r["wav"]]
                or seal["files"][r["wav"]] != r["sha256"]
            ):
                raise ValueError(f"音频不符: {tid}")
            label = labels[tid]
            if kind.startswith("cmd"):
                copy(wav, out / (kind + ".wav"))
                manifest.append(dict(r, wav=kind + ".wav"))
                gold.append(label)
            elif scene == "quiet":
                index = int(kind[4:])
                if label["text"] != trial_specs[index - 1]["text"]:
                    raise ValueError("正式七轮台词不匹配")
                path = demo_folder / (kind + ".wav")
                audio = (
                    bytes(2 * 9600)
                    + pcm(wake_clip)
                    + bytes(2 * 19200)
                    + pcm(wav)
                    + bytes(2 * 17600)
                )
                write_wav(path, audio)
                demo.append(
                    dict(
                        label,
                        turn_index=index,
                        kind="demo",
                        wav=path.name,
                        sha256=digest(path),
                    )
                )
        if len(manifest) != 30:
            raise ValueError("需要三十条独立指令")
        write_rows(out / "manifest.jsonl", manifest)
        write_rows(out / "labels.jsonl", gold)
    if len(demo) != 7:
        raise ValueError("需要七轮正式演示")
    write_rows(
        demo_folder / "trials.jsonl", sorted(demo, key=lambda r: r["turn_index"])
    )
    pip_path = "bootstrap/" + pip_wheel.name
    copy(pip_wheel, app / pip_path)
    hashes = {
        p.relative_to(app).as_posix(): digest(p)
        for p in sorted(app.rglob("*"))
        if p.is_file()
    }
    (app / "bundle.json").write_text(
        json.dumps(
            dict(
                schema=1,
                b_baseline=B_BASELINE,
                formal_d=D_SHA,
                fixture_source="Microsoft Huihui Desktop synthetic only; recorded independently of device",
                pip_wheel=pip_path,
                sha256=hashes,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


def build(dialogue, wake, commands, pip_wheel, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "app"
        assemble(app, dialogue, wake, commands, pip_wheel)
        pending = out.with_suffix(".part")
        with (
            pending.open("wb") as f,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=f, mtime=0, compresslevel=4
            ) as gz,
        ):
            with tarfile.open(fileobj=gz, mode="w|") as archive:
                for path in sorted(p for p in app.rglob("*") if p.is_file()):
                    name = path.relative_to(app).as_posix()
                    info = tarfile.TarInfo(name)
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    with path.open("rb") as data:
                        archive.addfile(info, data)
        pending.replace(out)
    return digest(out)


def host_kit(app, wheelhouse):
    """Place only the files needed by the SSH operator in the release directory."""
    kit = app.resolve().parent

    def entry(file):
        return {
            "name": file.relative_to(kit).as_posix(),
            "bytes": file.stat().st_size,
            "sha256": digest(file),
        }

    index = {"app": entry(app.resolve()), "wheelhouse": {}}
    for abi in ("cp311", "cp312", "cp313", "cp314"):
        src = wheelhouse / f"wheels-{abi}.tar"
        dest = kit / "wheelhouse" / src.name
        if src.resolve() != dest.resolve():
            copy(src, dest)
        index["wheelhouse"][abi] = entry(dest)
    for name in (
        "transfer.py",
        "deploy.py",
        "remote_release.py",
        "export_report.py",
        "README.md",
        "开始上板.txt",
    ):
        copy(Path(__file__).with_name(name), kit / name)
    temp = kit / "release.json.part"
    temp.write_text(json.dumps(index, indent=2) + "\n", encoding="utf8")
    temp.replace(kit / "release.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dialogue", "wake", "commands", "pip-wheel", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--wheelhouse", type=Path, help="同时生成含四种 ABI 的 SSH 操作包")
    a = p.parse_args()
    print(build(a.dialogue, a.wake, a.commands, a.pip_wheel, a.out))
    if a.wheelhouse:
        host_kit(a.out, a.wheelhouse)
