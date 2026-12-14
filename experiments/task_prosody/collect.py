"""Measure actual native Piper WAV durations for training; no human scores."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tts.engine import inspect_wav


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texts", required=True, type=Path)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("output must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in args.texts.read_text(encoding="utf-8").splitlines() if x]
    model, exe = args.model.resolve(), args.executable.resolve()
    config = Path(str(model) + ".json")
    metadata = {"scope": "actual native Piper audio-duration measurements on desktop; no listener labels",
                "platform": platform.platform(), "python": platform.python_version(),
                "text_sha256": sha(args.texts), "voice_model_sha256": sha(model),
                "voice_config_sha256": sha(config), "executable_sha256": sha(exe),
                "scales": [1.0, 1.35, 2.0], "extra_sentence_silence": 0,
                "one_process_per_scale": True, "human_participants": 0, "human_clarity_scores": None}
    (out / "collection.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "measurements.jsonl").open("x", encoding="utf-8", newline="\n") as records:
        for scale in metadata["scales"]:
            folder = out / f"scale-{scale}"
            folder.mkdir()
            payload = "".join(json.dumps({"text": r["text"], "output_file": str(folder / (r["id"] + ".wav"))}, ensure_ascii=False) + "\n" for r in rows)
            with (out / f"native-{scale}.log").open("wb") as log:
                proc = subprocess.Popen([str(exe), "--model", str(model), "--config", str(config),
                    "--espeak_data", str(exe.parent / "espeak-ng-data"), "--length_scale", str(scale),
                    "--sentence_silence", "0", "--json-input"], stdin=subprocess.PIPE, stdout=log, stderr=log)
                proc.stdin.write(payload.encode("utf-8"))
                proc.stdin.close()
                while True:
                    try:
                        code = proc.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        count = len(list(folder.glob("*.wav")))
                        print(f"scale={scale} native files={count}/{len(rows)}", flush=True)
                if code:
                    raise RuntimeError(f"native synthesis failed; see native-{scale}.log")
            for r in rows:
                path = folder / (r["id"] + ".wav")
                info = inspect_wav(path)
                assert info["sample_rate"] == 22050
                record = {**r, "scale": scale, **info, "audio": path.relative_to(out).as_posix(), "sha256": sha(path),
                          "label_source": "measured_wav_frames_divided_by_sample_rate", "human_clarity": None}
                records.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.flush()
            print(f"scale={scale} complete, {len(rows)} measured WAVs", flush=True)
    print(json.dumps({"status": "ok", "measured_audio": len(rows) * len(metadata["scales"]), "human_participants": 0}))


if __name__ == "__main__":
    main()
