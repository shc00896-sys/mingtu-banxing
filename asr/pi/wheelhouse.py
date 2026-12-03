"""Prepare CPU-only Linux ARM64 wheels on a connected host, without installing them."""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def requirements_for_target(files, minor):
    """Check the dependency closure for Linux, including markers pip might evaluate on the host."""
    env = default_environment()
    env.update(
        sys_platform="linux",
        os_name="posix",
        platform_machine="aarch64",
        platform_system="Linux",
        platform_python_implementation="CPython",
        python_version=f"3.{minor}",
        python_full_version=f"3.{minor}.0",
        implementation_name="cpython",
        implementation_version=f"3.{minor}.0",
        extra="",
    )
    selected = {}
    requirements = [
        Requirement(x)
        for x in (HERE / "requirements.txt").read_text().splitlines()
        if x.strip()
    ]
    for path in files:
        name, version, _, tags = parse_wheel_filename(path.name)
        if not any(
            t.platform == "any" or t.platform.endswith("_aarch64") for t in tags
        ):
            raise RuntimeError(f"Unexpected platform: {path.name}")
        if name in selected:
            raise RuntimeError(f"Multiple versions of {name} in wheelhouse")
        selected[name] = version
        with ZipFile(path) as z:
            metadata = next(
                s for s in z.namelist() if s.endswith(".dist-info/METADATA")
            )
            fields = BytesParser().parsebytes(z.read(metadata))
            requirements.extend(
                Requirement(value) for value in fields.get_all("Requires-Dist", [])
            )
    return sorted(
        {
            str(req).split(";")[0]
            for req in requirements
            if (not req.marker or req.marker.evaluate(env))
            and (
                canonicalize_name(req.name) not in selected
                or selected[canonicalize_name(req.name)] not in req.specifier
            )
        }
    )


def acquire(url, folder):
    dest = folder / unquote(urlsplit(url).path.split("/")[-1])
    expected = urlsplit(url).fragment.removeprefix("sha256=")
    if dest.is_file() and digest(dest) == expected:
        return dest
    partial = dest.with_suffix(".part")
    with urlopen(url.split("#")[0], timeout=90) as src, partial.open("wb") as out:
        while block := src.read(1024 * 1024):
            out.write(block)
    if digest(partial) != expected:
        raise RuntimeError(f"CPU wheel checksum mismatch: {dest.name}")
    partial.replace(dest)
    return dest


def build(out, tag):
    folder = out / tag
    folder.mkdir(parents=True, exist_ok=True)
    urls = json.loads((HERE / "cpu-wheels.json").read_text())[tag]
    pinned = [str(acquire(url, folder)) for url in urls]
    minor = int(tag[3:])
    command = [
        sys.executable,
        "-m",
        "pip",
        "--disable-pip-version-check",
        "download",
        "--only-binary=:all:",
        "--implementation",
        "cp",
        "--python-version",
        f"3.{minor}",
        "--abi",
        tag,
        "--dest",
        str(folder),
        "--index-url",
        "https://pypi.org/simple",
    ]
    for version in range(28, 16, -1):
        command += ["--platform", f"manylinux_2_{version}_aarch64"]
    command += ["--platform", "manylinux2014_aarch64"]
    subprocess.run(
        command + ["-r", str(HERE / "requirements.txt"), *pinned], check=True
    )
    for _ in range(3):
        missing = requirements_for_target(sorted(folder.glob("*.whl")), minor)
        if not missing:
            break
        subprocess.run(command + missing, check=True)
    else:
        raise RuntimeError("Unresolved target dependencies: " + str(missing))
    hashes = {f.name: digest(f) for f in sorted(folder.glob("*.whl"))}
    (folder / "wheels.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf8"
    )
    dest = out / f"wheels-{tag}.tar"
    tmp = dest.with_suffix(".partial")
    with tarfile.open(tmp, "w") as archive:
        for name in ["wheels.json", *hashes]:
            archive.add(folder / name, arcname=name, recursive=False)
    tmp.replace(dest)
    print(f"{tag}: {len(hashes)} wheels, {dest.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("tags", nargs="+", choices=("cp311", "cp312", "cp313", "cp314"))
    args = p.parse_args()
    for tag in args.tags:
        build(args.out.resolve(), tag)
