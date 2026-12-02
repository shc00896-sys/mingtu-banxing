"""Prepare a same-text speaker probe from verified Pi audio and a local candidate."""
import argparse
import array
import csv
import hashlib
import json
import platform
import shutil
import struct
import sys
import wave
import zipfile
from pathlib import Path

from .engine import SpeechSynthesizer, inspect_wav


def prepare(pi_report: Path, model: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("playback probe output must be a new or empty directory")
    source = json.loads(pi_report.read_text(encoding="utf-8-sig"))
    runs = {row["speech_rate"]: row for row in source["runs"]}
    normal, slow = runs["normal"], runs["slow"]
    if normal["text"] != slow["text"]:
        raise ValueError("Pi normal/slow recordings must contain identical text")
    source_files = {}
    for rate, row in runs.items():
        if row.get("status") != "ok":
            raise ValueError("Pi source run did not succeed")
        audio = (pi_report.parent / row["audio"]).resolve()
        if not audio.is_relative_to(pi_report.parent.resolve()):
            raise ValueError("Pi source path escapes its report directory")
        if hashlib.sha256(audio.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Pi source audio hash mismatch")
        actual = inspect_wav(audio)
        if any(actual[key] != row[key] for key in ("sample_rate", "channels", "sample_width", "frames")):
            raise ValueError("Pi source audio format mismatch")
        source_files[rate] = audio
    packet = output / "packet"
    packet.mkdir(parents=True)
    manifest = {"text": normal["text"], "scope": "unscored same-text playback probe; not a recall study",
                "pi_report_sha256": hashlib.sha256(pi_report.read_bytes()).hexdigest(),
                "candidate_platform": platform.platform(), "candidate_python": platform.python_version(),
                "candidate_python_pointer_bits": struct.calcsize("P") * 8,
                "candidate_tested_on_pi": False, "clips": []}

    def record(path, origin, rate, **details):
        manifest["clips"].append({"file": path.name, "origin": origin, "speech_rate": rate,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  **inspect_wav(path), **details})

    for number, rate in enumerate(("normal", "slow"), 1):
        path = packet / f"0{number}-pi-{rate}.wav"
        shutil.copyfile(source_files[rate], path)
        record(path, "original supplied Pi eSpeak NG file", rate, pcm_gain=1.0)
    engine = SpeechSynthesizer(output / "candidate-work", backend="piper", model_path=model)
    candidate_runs = []
    for number, rate in enumerate(("normal", "slow"), 3):
        row = engine.synthesize(normal["text"], rate)
        if row["status"] != "ok":
            raise ValueError("candidate failed: " + row.get("error", "unknown"))
        path = packet / f"0{number}-desktop-candidate-{rate}.wav"
        Path(row["audio"]).replace(path)
        row["audio"] = "packet/" + path.name
        candidate_runs.append(row)
        record(path, "desktop Piper candidate; no Pi inference test", rate,
               tts_ms=row["tts_ms"], model_sha256=row["segments"][0]["model_sha256"])
    if candidate_runs[1]["frames"] <= candidate_runs[0]["frames"]:
        raise ValueError("candidate slow speech is not longer than normal speech")
    engine.output_dir.rmdir()
    # A gain probe only: preserve the source and do not claim noise removal.
    path = packet / "05-pi-normal-gain075.wav"
    with wave.open(str(source_files["normal"]), "rb") as audio:
        parameters = audio.getparams()
        samples = array.array("h", audio.readframes(audio.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    scaled = array.array("h", (round(x * 0.75) for x in samples))
    if sys.byteorder != "little":
        scaled.byteswap()
    with wave.open(str(path), "wb") as audio:
        audio.setparams(parameters)
        audio.writeframes(scaled.tobytes())
    record(path, "Pi normal with PCM gain 0.75; playback-level probe only", "normal", pcm_gain=0.75,
           original_sha256=normal["sha256"])
    with (packet / "feedback.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "played", "noise_notes", "naturalness_notes", "truncated", "speed_notes", "device_volume"])
        writer.writerows([row["file"], "", "", "", "", "", ""] for row in manifest["clips"])
    (packet / "README.txt").write_text(
        "同句扬声器试听对照（尚无评分）\n"
        f"文字：{normal['text']}\n"
        "01/02 是原树莓派生成的正常/慢速文件；03/04 是电脑生成的神经语音候选正常/慢速文件。\n"
        "候选尚未在树莓派推理；现在只需播放 WAV，无需安装新模型。\n"
        "05 是 01 的 PCM 音量乘 0.75，仅用于排查播放电平，不是降噪结果。\n"
        "先保持同一扬声器和设备音量，依次播放并填写 feedback.csv；再比较 01 与 05。\n"
        "例如：aplay 01-pi-normal.wav（每次播放一条）。\n"
        "若原音与降低电平后杂音不同，请记录；若两种声音都杂，请记录供排查设备。\n"
        "这些现象只能提供排查线索，不能单独证明杂音来源或候选更好。\n"
        "请反馈是否更自然、是否截断、慢速是否合适，以及设备音量；保留原始文件。\n",
        encoding="utf-8")
    (packet / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "candidate-runs.json").write_text(json.dumps(candidate_runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with zipfile.ZipFile(output / "playback-probe.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(packet.iterdir()):
            archive.write(path, path.name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi-report", required=True, type=Path)
    parser.add_argument("--piper-model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        manifest = prepare(args.pi_report, args.piper_model, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"clips": len(manifest["clips"]), "candidate_tested_on_pi": False}))


if __name__ == "__main__":
    main()
