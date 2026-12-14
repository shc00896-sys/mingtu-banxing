"""Unpack checked local uploads into an immutable, per-user B release on the target."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path.home() / ".local/share/mingtu-b"


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def untar(file, folder):
    folder.mkdir()
    with tarfile.open(file) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (
                not member.isfile()
                or not name.parts
                or name.is_absolute()
                or ".." in name.parts
            ):
                raise ValueError(f"Unexpected archive entry: {member.name}")
            dest = folder.joinpath(*name.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def release(action, nonce, abi, app_hash, wheels_hash):
    if not re.fullmatch(r"[a-f0-9]{32}", nonce) or abi not in (
        "cp311",
        "cp312",
        "cp313",
        "cp314",
    ):
        raise ValueError("invalid staging name or ABI")
    if any(not re.fullmatch(r"[a-f0-9]{64}", v) for v in (app_hash, wheels_hash)):
        raise ValueError("expected SHA-256")
    marker = dict(app=app_hash, wheels=wheels_hash, abi=abi)
    name = f"{app_hash[:16]}-{wheels_hash[:16]}-{abi}"
    dest = ROOT / "releases" / name
    stage = ROOT / "incoming" / nonce
    if ROOT.is_symlink() or dest.is_symlink():
        raise ValueError("unexpected release symlink")
    upload_marker = stage / ".mingtu-upload.json"
    if action == "discard":
        if stage.exists():
            if (
                stage.is_symlink()
                or not upload_marker.is_file()
                or json.loads(upload_marker.read_text()) != marker
            ):
                raise ValueError("refusing to clean an unrelated upload")
            shutil.rmtree(stage)
        return "discarded"
    if dest.exists() and action != "publish":
        if json.loads((dest / "release.json").read_text()) != marker:
            raise ValueError("existing B release marker differs")
        installed = dest / ".installed.json"
        python = dest / "venv/bin/python"
        if action == "installed":
            if not python.is_file() or not (dest / "venv/.mingtu-b-owner").is_file():
                raise ValueError("B venv missing after installation")
            temp = dest / (".installed-" + nonce + ".tmp")
            temp.write_text(json.dumps(marker))
            temp.replace(installed)
        return (
            "ready"
            if python.is_file()
            and installed.is_file()
            and json.loads(installed.read_text()) == marker
            else "unpacked"
        )
    if action == "status":
        return "absent"
    if action == "stage":
        stage.mkdir(mode=0o700, parents=True, exist_ok=False)
        upload_marker.write_text(json.dumps(marker))
        return "upload"
    if action != "publish":
        raise ValueError("unknown staging operation")
    if (
        stage.is_symlink()
        or not upload_marker.is_file()
        or json.loads(upload_marker.read_text()) != marker
    ):
        raise ValueError("missing owned upload")
    for f, expected in [("app.tar.gz", app_hash), ("wheels.tar", wheels_hash)]:
        if sha(stage / f) != expected:
            raise ValueError(f"upload SHA-256 mismatch: {f}")
    payload = stage / "verified"
    payload.mkdir()
    untar(stage / "app.tar.gz", payload / "app")
    untar(stage / "wheels.tar", payload / "wheels")
    (payload / "release.json").write_text(json.dumps(marker))
    dest.parent.mkdir(exist_ok=True)
    with (dest.parent / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            if json.loads((dest / "release.json").read_text()) != marker:
                raise ValueError("conflicting release already exists")
        else:
            payload.rename(dest)
    # The input nonce selects only our own unique upload in ROOT/incoming.
    shutil.rmtree(stage)
    return "ready"


if __name__ == "__main__":
    os.umask(0o077)
    print(release(*sys.argv[1:]))
