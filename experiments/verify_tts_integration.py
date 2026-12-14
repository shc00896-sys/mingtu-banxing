"""Replay the real D engine into real E synthesis; no speaker or human test."""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tts import SpeechSynthesizer
from tts.engine import inspect_wav

TURNS = ["帮我建个出门清单", "把水杯也加上", "把水杯换成雨伞",
         "清单里有什么", "再读一遍", "慢一点，再读一遍", "再读一遍",
         "正常语速", "再读一遍", "停止播报", "结束清单"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue-root", required=True, type=Path)
    parser.add_argument("--dialogue-commit", required=True)
    parser.add_argument("--piper-executable", required=True, type=Path)
    parser.add_argument("--piper-model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists() and any(target.iterdir()):
        parser.error("output must be a new or empty directory")
    d_root = args.dialogue_root.resolve()
    if not (d_root / "dialogue/engine.py").is_file():
        parser.error("dialogue-root must contain the separately checked out D module")
    sys.path.insert(0, str(d_root))
    from dialogue import DialogueEngine

    d = DialogueEngine()
    e = SpeechSynthesizer(target / "audio", backend="piper-cli",
                          executable=args.piper_executable, model_path=args.piper_model,
                          pcm_gain=0.75, cache_size=16)
    records = []
    for index, text in enumerate(TURNS, 1):
        event = {**d.handle_turn("e-stage-check", text), "turn_id": f"stage-{index:02}"}
        result = e.handle_dialogue(event)
        if result["audio"]:
            original = Path(result["audio"])
            assert inspect_wav(original)["frames"] == result["frames"]
            assert digest(original) == result["sha256"]
            destination = target / "audio" / (event["turn_id"] + ".wav")
            original.replace(destination)
            result["audio"] = destination.relative_to(target).as_posix()
        records.append({"input_text": text, "dialogue": event, "tts": result})
        print(event["turn_id"], result["status"], result.get("cache_hits"), flush=True)

    r = [row["tts"] for row in records]
    checks = {
        "all_events_completed": all(x["status"] in {"ok", "control"} for x in r),
        "replace_preserves_task_state": records[2]["dialogue"]["checklist"] == ["雨伞"],
        "repeats_use_last_reply": all(r[i]["text"] == records[3]["dialogue"]["reply_text"]
                                     for i in (4, 5, 6, 8)),
        "normal_repeats_keep_audio": r[3].get("sha256") == r[4].get("sha256") == r[8].get("sha256")
                                     and r[3]["status"] == "ok",
        "slow_repeats_keep_audio": r[5].get("sha256") == r[6].get("sha256") and r[5]["status"] == "ok",
        "slow_is_longer": r[5].get("frames", 0) > r[3].get("frames", 0) > 0,
        "repeat_requests_hit_cache": all(r[i].get("cache_hits", 0) > 0 and r[i].get("cache_misses") == 0
                                         for i in (4, 6, 8)),
        "controls_have_no_audio": all(r[i]["status"] == "control" and r[i]["audio"] is None
                                       for i in (7, 9)),
        "control_actions_match": r[7].get("action") == "set_rate" and r[9].get("action") == "stop",
        "normal_rate_restored": r[8]["speech_rate"] == "normal",
        "distinct_output_paths_and_turns": len({x["audio"] for x in r if x["audio"]}) == 9
                                           and len({x["turn_id"] for x in r}) == len(r),
        "actual_output_sample_rate": all(x.get("sample_rate") == 22050 for x in r if x["audio"]),
    }
    source_files = ["dialogue/engine.py", "dialogue/faq.py", "dialogue/__init__.py", "data/faq/QA.csv"]
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "real D text engine to real Piper WAV with cache; desktop file integration only",
        "platform": platform.platform(), "python": platform.python_version(),
        "dialogue_commit": args.dialogue_commit,
        "dialogue_source_sha256_lf_normalized": {
            name: hashlib.sha256((d_root / name).read_text(encoding="utf-8-sig").encode()).hexdigest()
            for name in source_files},
        "e_source_sha256_lf_normalized": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8-sig").encode()).hexdigest()
            for p in sorted((ROOT / "tts").glob("*.py"))},
        "human_participant_count": 0, "speaker_playback_tested": False,
        "raspberry_pi_performance_measured": False,
        "cache_capacity": 16, "pcm_gain": 0.75,
        "checks": checks, "status": "ok" if all(checks.values()) else "error", "turns": records,
    }
    target.mkdir(parents=True, exist_ok=True)
    (target / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": checks}, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
