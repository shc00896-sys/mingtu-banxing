"""Wrap an existing verified private release for a leader-operated board; no model download."""

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path
from uuid import uuid4

from asr.pi.deploy import SUPPORTED, digest, read_json

HERE = Path(__file__).resolve().parent
CONTROLS = {
    "start.py": HERE / "leader.py",
    "field.py": HERE / "field.py",
    "microphone.py": HERE / "microphone.py",
    "deploy.py": HERE / "deploy.py",
    "remote_release.py": HERE / "remote_release.py",
    "commands.txt": HERE.parent / "evaluation/commands.txt",
    "APP.md": HERE / "LEADER.md",
}


def package(release, out, abi):
    index = release / "release.json"
    meta = read_json(index)
    members = [meta["app"], meta["wheelhouse"][abi]]
    if [row["name"] for row in members] != [
        "mingtu-b-pi.tar.gz",
        f"wheelhouse/wheels-{abi}.tar",
    ]:
        raise ValueError("发布清单与既有上板包目录不符")
    for row in members:
        path = release / row["name"]
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"离线包校验失败 {row['name']}")
    controls = dict(CONTROLS, **{"release.json": index})
    hashes = {name: digest(file) for name, file in controls.items()}
    version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + "." + uuid4().hex + ".part")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_STORED) as archive:
            for name, file in controls.items():
                archive.write(file, name)
            archive.writestr(
                "kit-files.json",
                json.dumps(dict(version=version, controls=hashes), indent=2),
            )
            for item in members:
                archive.write(release / item["name"], item["name"])
        os.replace(temp, out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{out}  {out.stat().st_size} bytes  sha256={digest(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--abi", choices=SUPPORTED, default="cp313")
    args = parser.parse_args()
    package(args.release, args.out, args.abi)
