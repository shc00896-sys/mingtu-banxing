"""Run the dialogue engine over a sequence of JSON Lines requests."""
import argparse
import json
import sys
from pathlib import Path
from typing import TextIO

from . import DialogueEngine
from .engine import CONFIRMATION_POLICIES


def run(engine: DialogueEngine, lines: TextIO) -> int:
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("expected a JSON object")
            result = engine.handle_request(request)
        except (KeyError, ValueError) as error:
            print(f"Line {line_number}: {error}", file=sys.stderr)
            return 2
        print(json.dumps({**request, **result}, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="JSONL file; defaults to stdin")
    parser.add_argument("--confirmation-policy", choices=CONFIRMATION_POLICIES, default="direct")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    engine = DialogueEngine(confirmation_policy=args.confirmation_policy)
    if args.input is not None:
        with args.input.open(encoding="utf-8-sig") as lines:
            return run(engine, lines)
    sys.stdin.reconfigure(encoding="utf-8-sig")
    return run(engine, sys.stdin)


if __name__ == "__main__":
    raise SystemExit(main())
