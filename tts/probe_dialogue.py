"""Replay text turns through a separately checked-out D module and real TTS."""
import argparse
import hashlib
import json
import platform
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

from .engine import SpeechSynthesizer

TURNS = ["帮我建个出门清单", "把水杯也加上", "把水杯换成雨伞",
         "清单里有什么", "慢一点，再读一遍", "停止播报", "结束清单"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", default="auto", choices=["auto", "sapi", "espeak-ng", "piper"])
    parser.add_argument("--piper-model", type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("dialogue probe output must be a new or empty directory")
    if args.backend == "piper" and not args.piper_model:
        parser.error("--piper-model is required for the piper backend")
    sys.stdout.reconfigure(encoding="utf-8")
    root = args.dialogue_root.resolve()
    if not (root / "dialogue" / "engine.py").is_file():
        parser.error("dialogue-root must contain dialogue/engine.py")
    sys.path.insert(0, str(root))
    from dialogue import DialogueEngine
    options = {"model_path": args.piper_model} if args.backend == "piper" else {}
    d, e = DialogueEngine(), SpeechSynthesizer(args.output / "audio", backend=args.backend, **options)
    records = []
    for index, text in enumerate(TURNS, 1):
        event = {"turn_id": f"d-e-{index:02}", **d.handle_turn("e-file-probe", text)}
        result = e.handle_dialogue(event)
        if result["audio"]:
            destination = args.output / "audio" / (event["turn_id"] + ".wav")
            Path(result["audio"]).replace(destination)
            result["audio"] = "audio/" + destination.name
        records.append({"input_text": text, "dialogue": event, "tts": result})
        print(event["turn_id"], event["route"], result["status"], flush=True)
    hashes = {str(p.relative_to(root)).replace("\\", "/"):
              hashlib.sha256(p.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()
              for p in [root / "dialogue/engine.py", root / "dialogue/faq.py", root / "data/faq/QA.csv"]}
    report = {"measured_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "actual D text engine to actual TTS WAV; no ASR, perception or device playback",
              "platform": platform.platform(), "python": platform.python_version(),
              "python_pointer_bits": struct.calcsize("P") * 8,
              "dialogue_file_hashes_lf_normalized": hashes, "turns": records}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert records[2]["dialogue"]["checklist"] == ["雨伞"]
    assert records[4]["tts"]["text"] == records[3]["dialogue"]["reply_text"]
    assert records[4]["tts"]["speech_rate"] == "slow"
    assert records[5]["tts"]["audio"] is None
    assert records[5]["tts"]["status"] == "control"
    return 0 if all(x["tts"]["status"] in {"ok", "control"} for x in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
