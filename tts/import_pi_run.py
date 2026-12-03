"""Safely import and audit a returned Pi bundle without running archive contents."""
import argparse
import array
import hashlib
import json
import shutil
import statistics
import sys
import tarfile
import wave
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from .engine import inspect_wav


def import_run(archive: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("import output must be a new or empty directory")
    output = output.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if len(members) > 10000 or sum(x.size for x in members) > 500_000_000:
            raise ValueError("bundle is too large")
        names = set()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or any(":" in part or "\\" in part for part in path.parts):
                raise ValueError("unsafe archive path")
            canonical = path.as_posix().casefold()
            if any(PureWindowsPath(part).is_reserved() or part.endswith((".", " ")) for part in path.parts):
                raise ValueError("archive contains a nonportable path")
            if not (member.isdir() or member.isfile()) or canonical in names:
                raise ValueError("links, special files and duplicate archive paths are not supported")
            names.add(canonical)
        extracted = output / "files"
        extracted.mkdir(parents=True)
        for member in members:
            target = extracted.joinpath(*PurePosixPath(member.name).parts).resolve()
            if not target.is_relative_to(extracted):
                raise ValueError("archive path escapes the output directory")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
    (output / "source").mkdir()
    shutil.copyfile(archive, output / "source" / "original.tar.gz")
    report_files = sorted(extracted.rglob("report.json")) + sorted(extracted.rglob("results.json"))
    audited = []
    metadata = []
    for report_path in report_files:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        if not isinstance(report.get("runs"), list):
            continue
        metadata.append({key: report.get(key) for key in
                         ("platform", "machine", "python", "python_pointer_bits", "actual_backend", "engine_version", "scope", "cases_sha256")})
        for row in report["runs"]:
            if row.get("status") != "ok":
                raise ValueError("bundle contains an unsuccessful synthesis run")
            audio = (report_path.parent / row["audio"]).resolve()
            if not audio.is_relative_to(extracted):
                raise ValueError("reported audio path escapes the imported bundle")
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            if digest != row["sha256"]:
                raise ValueError("audio hash differs from returned synthesis record")
            actual = inspect_wav(audio)
            for key in ("sample_rate", "channels", "sample_width", "frames"):
                if actual[key] != row[key]:
                    raise ValueError(f"audio metadata mismatch: {key}")
            with wave.open(str(audio), "rb") as file:
                samples = array.array("h", file.readframes(file.getnframes()))
            if sys.byteorder != "little":
                samples.byteswap()
            audited.append({"audio": str(audio.relative_to(extracted)).replace("\\", "/"),
                            "case_id": row.get("case_id"), "condition": row.get("condition"),
                            "speech_rate": row["speech_rate"], "sha256": digest, **actual,
                            "tts_ms": row["tts_ms"], "pcm_gain": row.get("pcm_gain", 1.0),
                            "rtf": row["tts_ms"] / (actual["duration_s"] * 1000),
                            "full_scale_samples": sum(abs(x) >= 32767 for x in samples),
                            "near_rail_samples": sum(abs(x) >= 32760 for x in samples),
                            "dc_offset_pcm": round(statistics.mean(samples), 3),
                            "first_sample": samples[0], "last_sample": samples[-1]})
    if not audited:
        raise ValueError("no synthesis reports were found")
    evaluation = [row for row in audited if row["case_id"] is not None]
    report = {"audited_at_utc": datetime.now(timezone.utc).isoformat(),
              "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
              "scope": "audit of a supplied device run; no new synthesis or local speaker test",
              "source_metadata": metadata, "verified_audio_count": len(audited),
              "evaluation_count": len(evaluation),
              "evaluation_tts_ms": {"min": min(row["tts_ms"] for row in evaluation),
                                    "median": statistics.median(row["tts_ms"] for row in evaluation),
                                    "max": max(row["tts_ms"] for row in evaluation)} if evaluation else None,
              "full_scale_samples_total": sum(row["full_scale_samples"] for row in audited),
              "note": "No full-scale samples does not prove absence of noise or other distortion. Source scope strings are preserved verbatim.",
              "audio": audited}
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        report = import_run(args.archive, args.output)
    except (ValueError, OSError, KeyError, tarfile.TarError) as error:
        parser.error(str(error))
    print(json.dumps({key: report[key] for key in ("verified_audio_count", "evaluation_count", "evaluation_tts_ms", "full_scale_samples_total")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
