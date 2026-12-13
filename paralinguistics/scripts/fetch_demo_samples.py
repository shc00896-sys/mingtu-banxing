"""Download the public labelled demo tones and convert them to 16 kHz mono.

The plan asks C for "带标签的样例"; the four tones below are the public samples
used in the 12/1 and 12/2 records (same sentence, four emotions).  They are not
committed to the repository (third-party audio), this script reproduces them::

    python -B -m paralinguistics.scripts.fetch_demo_samples --out ../mingtu-c-model/demo

It needs ``ffmpeg``/``afconvert`` for the format conversion; on macOS the
built-in ``afconvert`` is used automatically.
"""

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path

SAMPLES = {
    "neutral": "https://fun-audio-llm.github.io/audios/ser/zh_neutral.wav",
    "sad": "https://fun-audio-llm.github.io/audios/ser/zh_sad.wav",
    "angry": "https://fun-audio-llm.github.io/audios/ser/zh_angry.wav",
    "happy": "https://fun-audio-llm.github.io/audios/ser/zh_happy.wav",
}


def convert(src: Path, dst: Path, sample_rate: int = 16000):
    """Convert to mono 16 kHz PCM16 with whatever converter is available."""
    if shutil.which("afconvert"):
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sample_rate}", "-c", "1",
             str(src), str(dst)],
            check=True,
        )
        return "afconvert"
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst)],
                       check=True)
        return "ffmpeg"
    raise SystemExit("需要 afconvert（macOS）或 ffmpeg 来做 16 kHz 单声道转换")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--keep-source", action="store_true", help="保留原始文件")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = ["wav,expected_emotion"]
    for emotion, url in SAMPLES.items():
        src = args.out / f"src_{emotion}.wav"
        dst = args.out / f"zh_{emotion}.wav"
        if not src.is_file():
            print(f"下载 {url}")
            urllib.request.urlretrieve(url, src)
        tool = convert(src, dst)
        with wave.open(str(dst)) as stream:
            meta = (stream.getframerate(), stream.getnchannels(), stream.getsampwidth())
            duration = stream.getnframes() / stream.getframerate()
        print(f"  {dst.name:16s} {meta[0]} Hz / {meta[1]} ch / {meta[2] * 8} bit / {duration:.2f} s（{tool}）")
        if not args.keep_source:
            src.unlink()
        manifest.append(f"{dst.name},{emotion}")

    (args.out / "manifest.csv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (args.out / "README.md").write_text(
        "# 公开情绪样音\n\n"
        "同一句中文的四种语气，来自 fun-audio-llm 的公开演示页，用于验证接口与阈值。\n"
        "四个标签依次为 neutral / sad / angry / happy，已转成 16 kHz 单声道 16 位 PCM。\n"
        "公开演示样本数量有限，原始分数和检测阈值仍需用组内录音验证。\n"
        "复现：`python -B -m paralinguistics.scripts.fetch_demo_samples --out 目标目录`\n",
        encoding="utf-8",
    )
    print(f"\n写出 {args.out / 'manifest.csv'}")
    print("评估：python -B -m paralinguistics.evaluate --manifest "
          f"{args.out / 'manifest.csv'} --model-dir ../mingtu-c-model --sweep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
