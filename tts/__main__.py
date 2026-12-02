"""Read JSONL text/D events and emit file-only TTS results."""
import argparse
import json
import sys
from pathlib import Path

from .engine import SpeechSynthesizer


def run(engine, lines) -> int:
    failed = False
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("expected a JSON object")
            if "reply_text" in request or "action" in request:
                result = engine.handle_dialogue(request)
            else:
                result = engine.synthesize(request.get("text"), request.get("speech_rate", "normal"),
                                           turn_id=request.get("turn_id"), optimized=request.get("optimized", True))
        except (ValueError, TypeError) as error:
            result = {"status": "error", "audio": None, "error": str(error), "line": number}
        failed |= result["status"] == "error"
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 2 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--backend", choices=["auto", "sapi", "espeak-ng", "tacotron2", "piper"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("output/tts"))
    parser.add_argument("--tacotron-python", help="interpreter with optional course dependencies")
    parser.add_argument("--piper-model", type=Path, help="existing local ONNX voice model; no automatic download")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    options = {"python": args.tacotron_python} if args.tacotron_python and args.backend == "tacotron2" else {}
    if args.backend == "piper":
        if not args.piper_model:
            parser.error("--piper-model is required for the piper backend")
        options = {"model_path": args.piper_model}
    engine = SpeechSynthesizer(args.output_dir, backend=args.backend, **options)
    if args.input:
        with args.input.open(encoding="utf-8-sig") as lines:
            return run(engine, lines)
    sys.stdin.reconfigure(encoding="utf-8-sig")
    return run(engine, sys.stdin)


if __name__ == "__main__":
    raise SystemExit(main())
