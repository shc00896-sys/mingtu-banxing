"""File-only deployment check. Does not test microphone, speakers, or audibility."""
import argparse
import json
import platform
import shutil
import subprocess
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

from .engine import SpeechSynthesizer
from .cli_options import add_piper_options, backend_options


def check(output: Path, *, backend: str = "auto", backend_options: dict | None = None) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("diagnostic output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    engine = SpeechSynthesizer(output / "audio", backend=backend, **(backend_options or {}))
    report = {"measured_at_utc": datetime.now(timezone.utc).isoformat(),
              "platform": platform.platform(), "machine": platform.machine(),
              "python": platform.python_version(),
              "python_pointer_bits": struct.calcsize("P") * 8,
              "scope": "file synthesis only; no microphone, speaker, human or end-to-end test",
              "requested_backend": backend, "runs": []}
    for rate in ("normal", "slow"):
        result = engine.synthesize("请带上钥匙和手机。", rate, turn_id=f"check-{rate}")
        if result["audio"]:
            destination = output / "audio" / (rate + ".wav")
            Path(result["audio"]).replace(destination)
            result["audio"] = "audio/" + destination.name
        report["runs"].append(result)
    report["actual_backend"] = report["runs"][0].get("backend")
    if report["actual_backend"] == "espeak-ng" and shutil.which("espeak-ng"):
        version = subprocess.run([shutil.which("espeak-ng"), "--version"], capture_output=True, timeout=10)
        report["engine_version"] = version.stdout.decode("utf-8", errors="replace").strip()
    succeeded = all(row["status"] == "ok" for row in report["runs"])
    report["checks"] = {"both_rates_synthesized": succeeded,
                        "slow_is_longer": succeeded and report["runs"][1]["frames"] > report["runs"][0]["frames"]}
    report["status"] = "ok" if all(report["checks"].values()) else "error"
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "sapi", "espeak-ng", "piper", "piper-cli"], default="auto")
    add_piper_options(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = check(args.output, backend=args.backend, backend_options=backend_options(parser, args))
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    print(json.dumps({key: result[key] for key in ("status", "actual_backend", "machine", "checks")}, ensure_ascii=False))
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
