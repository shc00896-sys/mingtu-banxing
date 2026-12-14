"""Opt-in local file replay. Choose an unused private output directory outside Git."""
import argparse
import json
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=("P0", "P3"), required=True)
    p.add_argument("--model", type=Path, required=True, help="authorized R2 WeNet ONNX directory")
    p.add_argument("--sense", type=Path, help="SenseVoice directory (P3)")
    p.add_argument("--native-worker", type=Path, help="armhf service executable")
    p.add_argument("--native-lib", type=Path, help="corresponding armhf library directory")
    p.add_argument("--sense-lib", type=Path, help="optional desktop sherpa_onnx package parent")
    p.add_argument("--wav", type=Path, required=True, help="16 kHz mono PCM16 wake + command stream")
    p.add_argument("--session", default="replay")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.wav.is_file() or not re.fullmatch(r"[A-Za-z0-9_-]+", args.session):
        p.error("missing input WAV or invalid session ID")
    if args.route == "P3" and not args.sense:
        p.error("P3 requires --sense")
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        p.error("use an untracked private output directory outside this repository")
    from .runtime import Candidate
    from asr.wake_stream import wav_frames
    args.out.mkdir(exist_ok=False, parents=True)
    engine = Candidate(vars(args), args.route)
    try:
        adapter = engine.adapter(args.out, args.session)
        with (args.out / "events.jsonl").open("x", encoding="utf-8") as f:
            for event in adapter.run(wav_frames(args.wav)):
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
                print(event["event"], event.get("status", ""), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
