"""Rebuild the historical 34 synthetic WAVs and compare against the archived audio hashes."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from asr.evaluation.compare_commands import jsonl, run
from asr.evaluation.run_dialogue_probe import RENDER_WAV

DATA = Path(__file__).parent / "results" / "delivery_20261201"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dialogue-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    wavs = args.out / "wav"
    wavs.mkdir(parents=True, exist_ok=True)
    labels = DATA / "holdout_labels.jsonl"
    cases = [{k: r[k] for k in ("turn_id", "text")} for r in jsonl(labels)]
    (wavs / "cases.json").write_text(json.dumps(cases, ensure_ascii=False), "utf8")
    env = dict(
        os.environ,
        MINGTU_PROBE_DIR=str(wavs.resolve()),
        MINGTU_PROBE_VOICE="Microsoft Huihui Desktop",
    )
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", RENDER_WAV],
        env=env,
        check=True,
    )
    manifest = args.out / "manifest.jsonl"
    manifest.write_bytes((DATA / "holdout_manifest.jsonl").read_bytes())
    run(manifest, labels, args.dialogue_root.resolve(), args.out / "comparison")
