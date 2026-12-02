"""Fetch one pinned optional voice into a local folder; verify all file hashes."""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REVISION = "670c4b326e8dfbdbbe6c14a9c5f56d4bb93dcd05"
BASE = f"https://huggingface.co/rhasspy/piper-voices/resolve/{REVISION}/zh/zh_CN/huayan/medium/"
FILES = {
    "zh_CN-huayan-medium.onnx": "9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d",
    "zh_CN-huayan-medium.onnx.json": "d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b",
    "MODEL_CARD": "25d7d8f7a03e9382e629c5c4f074176e7ca84e08be12a873022e91fcac98c2c7",
}


def download(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for filename, expected in FILES.items():
        destination = output / filename
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                raise ValueError(f"existing file has unexpected hash: {filename}")
        else:
            temporary = output / (filename + ".part")
            created = False
            try:
                request = urllib.request.Request(BASE + filename, headers={"User-Agent": "mingtu-local-tts"})
                with urllib.request.urlopen(request, timeout=60) as response, temporary.open("xb") as file:
                    created = True
                    while True:
                        data = response.read(1024 * 1024)
                        if not data:
                            break
                        file.write(data)
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"download hash mismatch: {filename}")
                temporary.replace(destination)
            except Exception:
                if created:
                    temporary.unlink(missing_ok=True)
                raise
        records.append({"file": filename, "url": BASE + filename, "sha256": expected,
                        "bytes": destination.stat().st_size})
        print(filename, "verified", flush=True)
    result = {"revision": REVISION, "files": records,
              "dataset_license": "Unknown, as declared in MODEL_CARD",
              "distribution": "optional local model; weights are not part of this repository or listening packet"}
    (output / "provenance.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        download(args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
