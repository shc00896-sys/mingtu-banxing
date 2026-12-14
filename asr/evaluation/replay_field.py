"""Replay the four field trials on frozen exact/adaptive and trained configurations.
Use a private output directory: complete input and endpoint WAVs are retained there.
"""

import argparse
import hashlib
import io
import json
import platform
import struct
import time
import wave
import zipfile
from pathlib import Path

import numpy as np
from asr.pi.deploy import BASE, HEAD_SHA, MODEL, MODEL_SHA, digest
from asr.wake_stream import WakeAsrAdapter, load_config, wav_frames

FILES = (
    "b01-call-silence.wav",
    "b02-mention-say.wav",
    "b03-mention-no.wav",
    "b04-create.wav",
)
MODES = {"original": "wake_config_adaptive.json", "trained": "wake_config_trained.json"}


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", "utf8")


def inspect_wav(raw):
    if (
        raw[:4] != b"RIFF"
        or raw[8:12] != b"WAVE"
        or int.from_bytes(raw[4:8], "little") + 8 != len(raw)
    ):
        raise ValueError("incomplete RIFF container")
    with wave.open(io.BytesIO(raw)) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (
            1,
            2,
            16000,
            "NONE",
        ):
            raise ValueError("expected mono 16 kHz PCM16")
        n = f.getnframes()
        pcm = f.readframes(n)
    if not n or len(pcm) != 2 * n:
        raise ValueError("incomplete or empty PCM data")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    return dict(
        frames=n,
        seconds=n / 16000,
        channels=1,
        hz=16000,
        bits=16,
        peak=int(np.abs(samples).max()),
        nonzero=int(np.count_nonzero(samples)),
        full_scale=int(np.count_nonzero((samples == -32768) | (samples == 32767))),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


class TraceAdapter(WakeAsrAdapter):
    def _detect(self, tap, wait_ms, max_ms, *, record=False):
        seg, base = super()._detect(tap, wait_ms, max_ms, record=record)
        self.endpoints.append(
            dict(
                state="listen" if record else "wait_wake",
                status=seg.status,
                reason=seg.reason,
                from_ms=base / 16,
                consumed_until_ms=tap.consumed / 16,
                segment_start_ms=(base + seg.start_sample) / 16 if seg.pcm else None,
                segment_end_ms=(base + seg.start_sample + len(seg.pcm) // 2) / 16
                if seg.pcm
                else None,
            )
        )
        return seg, base


def replay(archive, out, *, onnx_model=None):
    if out.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("真人原声和切片请输出到仓库外的独立目录")
    if onnx_model is None and (
        digest(BASE / MODEL) != MODEL_SHA
        or digest(BASE / "asr/models/xiaotu_wake.json") != HEAD_SHA
    ):
        raise ValueError("与已交付的冻结权重不符")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    inputs = out / "input"
    inputs.mkdir()
    report = dict(
        archive_sha256=digest(archive),
        wenet_sha256=MODEL_SHA,
        head_sha256=HEAD_SHA,
        source="file-replay",
        host=dict(
            os=platform.system(),
            machine=platform.machine(),
            bits=8 * struct.calcsize("P"),
        ),
        backend="onnx-cpu" if onnx_model else "pytorch-cpu",
        inputs={},
        modes={},
    )
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(
            n for n in names if n.lower().endswith(".wav")
        ) != set(FILES):
            raise ValueError("四轮录音名称或数量不符")
        for name in FILES:
            if z.getinfo(name).file_size > 16_000_000:
                raise ValueError("unexpected trial size")
            raw = z.read(name)
            report["inputs"][name] = inspect_wav(raw)
            (inputs / name).write_bytes(raw)
    for mode, config_name in MODES.items():
        config = BASE / "asr" / config_name
        started = time.perf_counter()
        backend = None
        if onnx_model:
            from asr.pi.onnx_backend import OnnxRecognizer

            backend = OnnxRecognizer(onnx_model)
        adapter = TraceAdapter(
            load_config(config),
            out / mode,
            session=mode,
            recognizer=backend,
            wake_head=backend,
        )
        details = dict(
            config=config_name,
            config_sha256=digest(config),
            load_ms=round((time.perf_counter() - started) * 1000, 2),
            threshold=adapter.wake_head.threshold if adapter.wake_head else None,
            trials=[],
        )
        for n, name in enumerate(FILES, 1):
            adapter.endpoints = []
            events = []
            for event in adapter.run(wav_frames(inputs / name)):
                row = dict(event)
                if row.get("audio"):
                    row["audio"] = Path(row["audio"]).relative_to(out).as_posix()
                events.append(row)
            wakes = sum(e["event"] == "wake" for e in events)
            details["trials"].append(
                dict(
                    trial=n,
                    wakes=wakes,
                    expected_wakes=int(n in (1, 4)),
                    wake_as_expected=wakes == int(n in (1, 4)),
                    events=events,
                    endpoints=adapter.endpoints,
                )
            )
        report["modes"][mode] = details
    save(out / "full-replay.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--onnx-model", type=Path, help="用私有导出图复核同一协议")
    args = p.parse_args()
    report = replay(args.archive, args.out.resolve(), onnx_model=args.onnx_model)
    for mode, record in report["modes"].items():
        for trial in record["trials"]:
            print(
                mode,
                trial["trial"],
                [
                    (
                        e["event"],
                        e.get("text"),
                        e.get("head_probability"),
                        e.get("status"),
                        e.get("reason"),
                    )
                    for e in trial["events"]
                    if e["event"] != "calibration"
                ],
            )
