"""Check the four authorized synthetic files without connecting to a device."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sense", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--sense-lib", type=Path)
    parser.add_argument("--native-worker", type=Path)
    parser.add_argument("--native-lib", type=Path)
    config = parser.parse_args()
    from asr.audio_contract import read_pcm
    from asr.wake_stream import wav_frames
    from .runtime import Candidate, verified

    references = json.loads(Path(__file__).with_name("synthetic_check.json").read_bytes())
    for name, digest in references["files"].items():
        verified(config.fixtures / name, digest)
    with tempfile.TemporaryDirectory(prefix="p3_check_") as tmp:
        for route in ("P0", "P3"):
            engine = Candidate(vars(config), route)
            try:
                for run in references["runs"]:
                    if run["route"] != route:
                        continue
                    name = run["fixture"]
                    folder = Path(tmp) / (route + "-" + str(run["iteration"]))
                    folder.mkdir()
                    audio = config.fixtures / (name + ".wav")
                    original = read_pcm(str(audio))
                    observed = []
                    for event in engine.adapter(folder, folder.name).run(wav_frames(audio)):
                        keys = ("event", "status", "text", "reason", "d_status", "deliver_to_d",
                                "start_sample", "end_sample")
                        row = {key: event[key] for key in keys if key in event}
                        if event.get("audio"):
                            pcm = read_pcm(event["audio"])
                            row["cut_sha"] = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
                            if "start_sample" in event and "end_sample" in event:
                                expected = original[event["start_sample"]:event["end_sample"]]
                                if pcm.shape != expected.shape or not (pcm == expected).all():
                                    raise ValueError(f"command cut mismatch: {name}")
                        observed.append(row)
                    if observed != run["events"]:
                        raise ValueError(f"event mismatch: {route} / {name}")
                    if route == "P3" and engine.sense.proc.poll() is not None:
                        raise RuntimeError("resident worker unexpectedly exited")
                    print(route, name, "PASS")
            finally:
                engine.close()


if __name__ == "__main__":
    main()
