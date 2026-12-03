"""Render the fixed audible-feedback phrases to named WAVs and a manifest."""
import argparse
import json
import re
import sys
from pathlib import Path

from .engine import SpeechSynthesizer
from .cli_options import add_piper_options, backend_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto", choices=["auto", "sapi", "espeak-ng", "piper", "piper-cli"])
    add_piper_options(parser)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("prompt output must be a new or empty directory")
    sys.stdout.reconfigure(encoding="utf-8")
    engine = SpeechSynthesizer(args.output, backend=args.backend, **backend_options(parser, args))
    records = []
    with Path(__file__).with_name("data").joinpath("prompts.jsonl").open(encoding="utf-8") as file:
        for line in file:
            request = json.loads(line)
            if not re.fullmatch(r"[a-z-]+", request["turn_id"]):
                parser.error("invalid prompt identifier")
            result = engine.synthesize(request["text"], turn_id=request["turn_id"])
            if result["audio"]:
                destination = args.output / (request["turn_id"] + ".wav")
                Path(result["audio"]).replace(destination)
                result["audio"] = destination.name
            records.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"prompts": len(records), "successful": sum(x["status"] == "ok" for x in records)}, ensure_ascii=False))
    return 0 if all(x["status"] == "ok" for x in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
