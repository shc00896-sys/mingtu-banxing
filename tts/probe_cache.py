"""Check repeated normal/slow requests without claiming first-time acceleration."""
import argparse
import json
import platform
import struct
import sys
from pathlib import Path

from .cli_options import add_piper_options, backend_options
from .engine import SpeechSynthesizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["sapi", "espeak-ng", "piper", "piper-cli"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", default="请带上钥匙和手机。")
    add_piper_options(parser)
    parser.set_defaults(cache_size=16)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("cache probe output must be a new or empty directory")
    if not args.cache_size:
        parser.error("cache probe requires --cache-size greater than zero")
    sys.stdout.reconfigure(encoding="utf-8")
    engine = SpeechSynthesizer(args.output / "audio", backend=args.backend, **backend_options(parser, args))
    report = {"scope": "repeat file requests in one instance; no speaker, formal listening or end-to-end test",
              "platform": platform.platform(), "python": platform.python_version(),
              "python_pointer_bits": struct.calcsize("P") * 8, "cache_size": args.cache_size, "runs": []}
    for number, rate in enumerate(("normal", "normal", "slow", "slow", "normal"), 1):
        result = engine.synthesize(args.text, rate, turn_id=f"cache-{number}")
        if result["audio"]:
            destination = args.output / "audio" / f"{number:02}-{rate}.wav"
            Path(result["audio"]).replace(destination)
            result["audio"] = "audio/" + destination.name
        report["runs"].append(result)
        print(result["turn_id"], result["status"], result.get("cache_hits"), result["tts_ms"], flush=True)
    runs = report["runs"]
    report["checks"] = {
        "all_succeeded": all(row["status"] == "ok" for row in runs),
        "normal_repeat_hash_identical": runs[0].get("sha256") == runs[1].get("sha256") == runs[4].get("sha256") and runs[0]["status"] == "ok",
        "slow_repeat_hash_identical": runs[2].get("sha256") == runs[3].get("sha256") and runs[2]["status"] == "ok",
        "repeats_all_hit": all(row.get("cache_misses") == 0 and row.get("cache_hits", 0) > 0 for row in (runs[1], runs[3], runs[4]))}
    report["status"] = "ok" if all(report["checks"].values()) else "error"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
