"""Run the dialogue engine over a sequence of JSON Lines requests."""
import argparse
import json
import sys
from pathlib import Path
from typing import TextIO

from . import DialogueEngine


def run(engine: DialogueEngine, lines: TextIO) -> int:
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("expected a JSON object")
            result = engine.handle_turn(
                request["session_id"], request["text"], perception=request.get("perception"),
            )
        except (KeyError, ValueError) as error:
            print(f"Line {line_number}: {error}", file=sys.stderr)
            return 2
        print(json.dumps({**request, **result}, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="JSONL file; defaults to stdin")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    engine = DialogueEngine()
    if args.input is not None:
        with args.input.open(encoding="utf-8-sig") as lines:
            return run(engine, lines)
    sys.stdin.reconfigure(encoding="utf-8-sig")
    return run(engine, sys.stdin)


if __name__ == "__main__":
    raise SystemExit(main())
