"""Fetch a pinned legacy Linux native runtime; no Python inference wheels needed."""
import argparse
import hashlib
import json
import posixpath
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

RELEASE = "2023.11.14-2"
RUNTIMES = {
    "armv7l": "c6946fcd57c705ed1d4666ea880f80ba0bbbd14de62ecbdd13460baf3bac8e37",
    "x86_64": "a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992",
}


def install(output: Path, arch: str, archive: Path | None = None) -> dict:
    if arch not in RUNTIMES:
        raise ValueError("unsupported explicit runtime architecture")
    if output.exists() and any(output.iterdir()):
        raise ValueError("runtime output must be a new or empty directory")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = f"piper_linux_{arch}.tar.gz"
    target = output / name
    url = f"https://github.com/rhasspy/piper/releases/download/{RELEASE}/{name}"
    if archive is not None:
        shutil.copyfile(archive, target)
    else:
        with urllib.request.urlopen(url, timeout=60) as response, target.open("xb") as file:
            count = 0
            while True:
                data = response.read(1024 * 1024)
                if not data:
                    break
                count += len(data)
                if count > 40_000_000:
                    raise ValueError("runtime download exceeds expected size limit")
                file.write(data)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != RUNTIMES[arch]:
        raise ValueError("runtime SHA-256 mismatch; archive was not extracted")
    with tarfile.open(target, "r:gz") as tar:
        members = tar.getmembers()
        if len(members) > 1000 or sum(x.size for x in members) > 200_000_000:
            raise ValueError("unexpected runtime archive size")
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "piper":
                raise ValueError("unsafe runtime archive path")
            if any(":" in part or "\\" in part for part in path.parts):
                raise ValueError("nonportable runtime archive path")
            if member.issym():
                link = PurePosixPath(member.linkname)
                resolved = PurePosixPath(posixpath.normpath(str(path.parent / link)))
                if link.is_absolute() or not resolved.parts or resolved.parts[0] != "piper" or ".." in resolved.parts:
                    raise ValueError("runtime symlink escapes its directory")
            elif not (member.isfile() or member.isdir()):
                raise ValueError("unsupported runtime archive member")
        # Both runtimes have fixed hashes and were inspected above. Retain their
        # relative library links and bundled notices. Python 3.12+ adds a filter.
        if hasattr(tarfile, "data_filter"):
            tar.extractall(output, filter="data")
        else:
            tar.extractall(output)
    result = {"release": RELEASE, "architecture": arch, "source": url, "sha256": digest,
              "executable": "piper/piper", "scope": "download/extraction only; not an on-device synthesis test",
              "inference_python_packages_required": False,
              "notice": "legacy archived runtime; preserve bundled license/source notices"}
    (output / "runtime-provenance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=list(RUNTIMES))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archive", type=Path, help="reuse a local archive after verifying the pinned hash")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("extract this Linux runtime on the target Linux system")
    try:
        result = install(args.output, args.arch, args.archive)
    except (ValueError, OSError, tarfile.TarError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
