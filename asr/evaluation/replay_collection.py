"""Exercise the collection and evaluation path with labelled Windows TTS, no microphone."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import tkinter as tk
import wave

import numpy as np
from asr.evaluation.collect import Recorder
from asr.evaluation.collection import Collection
from asr.evaluation.run_dialogue_probe import RENDER_WAV


def smoke(dialogue, out):
    source = "synthetic-Huihui"

    def open_store(scene, split="dev"):
        return Collection(
            out, "synthetic-huihui", split, scene, dialogue, source=source
        )

    quiet = open_store("quiet")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        cases = [
            dict(text=r["text"], turn_id=f"t{i:02}") for i, r in enumerate(quiet.rows)
        ]
        (tmp / "cases.json").write_text(json.dumps(cases, ensure_ascii=False), "utf8")
        env = dict(
            os.environ,
            MINGTU_PROBE_DIR=directory,
            MINGTU_PROBE_VOICE="Microsoft Huihui Desktop",
        )
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", RENDER_WAV],
            env=env,
            check=True,
        )
        for scene in ("quiet", "noise"):
            store = open_store(scene)
            if store.frozen:
                store.evaluate()
                continue
            # Use the actual GUI constructor, without opening a capture or playback device.
            gui = tk.Tk()
            gui.withdraw()
            Recorder(gui, store)
            gui.update_idletasks()
            gui.destroy()
            for i, row in enumerate(cases):
                with wave.open(str(tmp / (row["turn_id"] + ".wav")), "rb") as wav:
                    assert (
                        wav.getframerate(),
                        wav.getsampwidth(),
                        wav.getnchannels(),
                    ) == (16000, 2, 1)
                    samples = np.frombuffer(
                        wav.readframes(wav.getnframes()), dtype="<i2"
                    ).astype(float)
                if scene == "noise":
                    level = np.sqrt(np.mean(samples[samples != 0] ** 2)) * 10 ** (
                        -10 / 20
                    )
                    samples += np.random.default_rng(2100 + i).normal(
                        0, level, len(samples)
                    )
                pcm = np.rint(samples).clip(-32768, 32767).astype("<i2").tobytes()
                if i == 0:
                    store.skip(i)
                    store = open_store(scene)
                    assert store.rows[i]["status"] == "skip"
                    store.accept(i, pcm)
                store.accept(i, pcm)
            assert store.rows[0]["revision"] == 2
            summary = store.evaluate()
            assert len(summary["modes"]) == 6
            try:
                store.skip(0)
            except ValueError:
                pass
            else:
                raise AssertionError("frozen batch accepted an edit")
        try:
            open_store("noise", "test")
        except ValueError:
            pass
        else:
            raise AssertionError("speaker appeared in both splits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    smoke(args.dialogue_root.resolve(), args.out)
