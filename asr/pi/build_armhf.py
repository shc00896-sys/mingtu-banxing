"""Build a team-private tarball from signed Debian armhf packages, frozen graphs and pinned synthetic WAVs."""

import argparse
import io
import json
import os
import re
import subprocess
import tarfile
from pathlib import Path

from asr.pi.deploy import BASE, HEAD_SHA, MODEL_SHA, digest, verified_files

SYNTH = {
    "call-silence.wav": "739268690a5d57368ab71b3f6c891807beb6edba7ff83bf5f02dbb3300b71c61",
    "mention-say.wav": "a5ba003f71176b75dd75cc66a43a0a334380ee5a6e0f2169075f055be38e22ee",
    "mention-no.wav": "05501f111217bb57fff46b526d39cd2cebdf24b26b189e1adcc6d95ab5b4d6fc",
    "create.wav": "ea850c43422f374e07f18c8e44e27f867de4352350295dcb45e2607cadcaf26c",
}
APP = [
    "asr/__init__.py",
    "asr/endpoint.py",
    "asr/audio_contract.py",
    "asr/wake_stream.py",
    "asr/wake_config_trained.json",
    "asr/pi/onnx_backend.py",
    "asr/pi/armhf_run.py",
    "asr/pi/field.py",
    "asr/pi/microphone.py",
    "asr/pi/leader.py",
    "asr/pi/deploy.py",
]
PREFIX = "mingtu-b-armhf/"


def runtime_files(root):
    py = root / "usr/lib/python3/dist-packages"
    lib = root / "usr/lib/arm-linux-gnueabihf"
    native = []
    for path in sorted(py.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc" or not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        yield "runtime/py/" + path.relative_to(py).as_posix(), resolved
        if ".so" in path.name:
            native.append(resolved)
    # Use the system loader and libc ABI. Only the child process uses these private dependencies.
    system = {
        "ld-linux-armhf.so.3",
        "libc.so.6",
        "libm.so.6",
        "libpthread.so.0",
        "librt.so.1",
        "libdl.so.2",
        "libutil.so.1",
        "libresolv.so.2",
        "libanl.so.1",
        "libgcc_s.so.1",
    }
    copied = set()
    inspected = set()
    while native:
        obj = native.pop()
        if obj in inspected:
            continue
        inspected.add(obj)
        dynamic = subprocess.check_output(
            ["readelf", "-d", str(obj)], text=True, env=dict(os.environ, LC_ALL="C")
        )
        for name in re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic):
            if name in system or name in copied:
                continue
            dep = (lib / name).resolve(strict=True)
            if not dep.is_relative_to(root):
                raise ValueError(f"sysroot link escapes: {name}")
            copied.add(name)
            yield "runtime/lib/" + name, dep
            native.append(dep)
    for copyright in sorted((root / "usr/share/doc").glob("*/copyright")):
        if copyright.is_file() and copyright.resolve().is_relative_to(root):
            yield (
                "runtime/licenses/" + copyright.parent.name + "/copyright",
                copyright.resolve(),
            )


def build(root, model, fixtures, out):
    if out.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("私用模型及软件包请保存在 Git 之外")
    verified_files(fixtures, SYNTH)
    meta = json.loads((model / "model.json").read_text("utf8"))
    if (meta["source_wenet"], meta["source_wake"]) != (MODEL_SHA, HEAD_SHA) or set(
        meta["files"]
    ) != {"encoder.onnx", "decoder.onnx", "frontend.npz", "tokens.json", "wake.json"}:
        raise ValueError("导出模型清单不符")
    verified_files(model, meta["files"])
    members = dict(runtime_files(root.resolve()))
    members.update({"app/" + n: BASE / n for n in APP})
    members.update({"synthetic/" + n: fixtures / n for n in SYNTH})
    members.update({"model/" + n: model / n for n in ["model.json", *meta["files"]]})
    members["start.py"] = BASE / "asr/pi/armhf_start.py"
    members["APP.md"] = BASE / "asr/pi/ARMHF.md"
    if "runtime/lib/libblas.so.3" not in members or not any(
        "onnxruntime_pybind" in n for n in members
    ):
        raise ValueError("缺少 armhf 推理运行库")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    hashes = {}
    # Materialize safe links inside the bundle. Duplicate byte streams become internal tar hard links.
    seen = {}
    try:
        with tarfile.open(tmp, "w:gz", compresslevel=3) as archive:
            for name, path in sorted(members.items()):
                checksum = digest(path)
                hashes[name] = checksum
                info = tarfile.TarInfo(PREFIX + name)
                info.mode = 0o755 if os.access(path, os.X_OK) else 0o644
                token = (checksum, info.mode)
                if token in seen:
                    info.type = tarfile.LNKTYPE
                    info.linkname = seen[token]
                    archive.addfile(info)
                else:
                    info.size = path.stat().st_size
                    with path.open("rb") as source:
                        archive.addfile(info, source)
                    seen[token] = info.name
            manifest = json.dumps(hashes, sort_keys=True, indent=1).encode()
            info = tarfile.TarInfo(PREFIX + "integrity.json")
            info.size = len(manifest)
            archive.addfile(info, io.BytesIO(manifest))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{out.name}  {out.stat().st_size} bytes  SHA256 {digest(out)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sysroot", "model", "fixtures", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    build(a.sysroot, a.model, a.fixtures, a.out)
