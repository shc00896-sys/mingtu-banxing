"""Explicit task-aware TTS JSONL entry; legacy tts entry remains unchanged."""
import argparse
import json
import sys
from pathlib import Path

from . import SpeechSynthesizer
from .cli_options import add_piper_options, backend_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["piper-cli"], default="piper-cli")
    add_piper_options(parser)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be a new or empty directory")
    engine = SpeechSynthesizer(args.output / "audio", backend=args.backend, **backend_options(parser, args))
    args.output.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    failed = False
    with args.input.open(encoding="utf-8-sig") as src, (args.output / "events.jsonl").open("x", encoding="utf-8", newline="\n") as dst:
        for number, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("event must be an object")
                if "text" in event and "reply_text" not in event:
                    event = {**event, "reply_text": event["text"]}
                result = engine.handle_dialogue(event)
            except (ValueError, TypeError, OSError) as error:
                result = {"status": "error", "audio": None, "line": number, "error": str(error)}
            failed |= result["status"] == "error"
            dst.write(json.dumps(result, ensure_ascii=False) + "\n")
            dst.flush()
            print(result.get("turn_id"), result["status"], result.get("duration_s"), result.get("cache_hits"), flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
