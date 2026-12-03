"""Run on Windows or Pi with the actual weights. No microphone or D module required."""

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
import wave
from pathlib import Path

import torch
import torchaudio
from asr.recognize import DEFAULT_S1
from asr.wake_head import WEIGHTS
from asr.wake_stream import WakeAsrAdapter, load_config, wav_frames


def peak_mib():
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as wt

        class Counters(c.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [
                (n, c.c_size_t)
                for n in (
                    "peak",
                    "rss",
                    "paged_peak",
                    "paged",
                    "nonpaged_peak",
                    "nonpaged",
                    "pagefile",
                    "pagefile_peak",
                )
            ]

        counters = Counters()
        counters.cb = c.sizeof(counters)
        c.windll.kernel32.GetCurrentProcess.restype = wt.HANDLE
        handle = wt.HANDLE(c.windll.kernel32.GetCurrentProcess())
        if not c.windll.psapi.GetProcessMemoryInfo(
            handle, c.byref(counters), counters.cb
        ):
            raise OSError("GetProcessMemoryInfo")
        return round(counters.peak / 2**20, 2)
    import resource

    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
        2,
    )


def check(wav):
    cfg = load_config(Path(__file__).resolve().parents[1] / "wake_config_trained.json")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        start = time.perf_counter()
        adapter = WakeAsrAdapter(cfg, folder)
        load_ms = round((time.perf_counter() - start) * 1000, 2)
        head, model = adapter.wake_head, adapter.asr.model

        def play():
            return [
                (
                    e["event"],
                    e.get("text"),
                    e.get("head_probability"),
                    e.get("threshold_dbfs"),
                )
                for e in adapter.run(wav_frames(wav))
            ]

        first = play()
        assert any(e[0] == "wake" for e in first), "supply a known positive stream"
        list(adapter.run([b"\x00\x30" * 320] * 100))
        second = play()
        assert (
            first == second and head is adapter.wake_head and model is adapter.asr.model
        )
        assert any(e["event"] == "no_wake" for e in adapter.run([]))
        for bad in (b"x", bytes(642)):
            try:
                list(adapter.run([bad]))
            except ValueError:
                pass
            else:
                raise AssertionError("malformed PCM accepted")
        with wave.open(str(folder / "wrong.wav"), "wb") as f:
            f.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
            f.writeframes(bytes(640))
        bad_event = adapter.asr.recognize_wav(folder / "wrong.wav", "invalid")
        assert bad_event["status"] == "error"
        try:
            WakeAsrAdapter(
                dict(cfg, wake_phrases=["其他口令"]), folder, recognizer=adapter.asr
            )
        except ValueError:
            pass
        else:
            raise AssertionError("incompatible phrase accepted")
        weights = DEFAULT_S1 / "pkd/avg_20.pt"
        with weights.open("rb") as f:
            weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
        return dict(
            machine=platform.machine(),
            system=platform.system(),
            python=platform.python_version(),
            torch=torch.__version__,
            torchaudio=torchaudio.__version__,
            threads=torch.get_num_threads(),
            process_peak_mib=peak_mib(),
            load_ms=load_ms,
            wenet_bytes=weights.stat().st_size,
            wenet_sha256=weight_hash,
            head_bytes=WEIGHTS.stat().st_size,
            head_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
            resident_after_noise=True,
            empty_no_wake=True,
            malformed_pcm_rejected=2,
            invalid_wav_status=bad_event["status"],
            wrong_phrase_rejected=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("known_positive_stream", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(check(args.known_positive_stream), indent=2), "utf8")
