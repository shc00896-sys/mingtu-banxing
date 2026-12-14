"""Audit supplied device event logs; never run programs named in those logs."""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

ARCHIVE_SHA256 = "51e617977b5acb34807a5b59ddd880ad853c78a01eb25ba0479016b5831e68ea"
FINGERPRINTS = {
    "model_sha256": "9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d",
    "config_sha256": "d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b",
    "executable_sha256": "b336c53c8572904c48e55a0aae1978d185d3ca731751929fe4c7c102b3c70f26",
}
FILES = ["给E的验收结论.txt", "pi-playback-events.jsonl", "pi-virtual-capture-events.jsonl", "phone-turns.jsonl"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    assert rows
    clocks = [datetime.fromisoformat(row["timestamp"]) for row in rows]
    elapsed = [row["elapsed_ms"] for row in rows]
    assert all(a <= b for a, b in zip(clocks, clocks[1:]))
    assert all(a <= b for a, b in zip(elapsed, elapsed[1:]))
    return rows


def select(rows, event):
    return [row for row in rows if row["event"] == event]


def keyed(rows, event):
    records = select(rows, event)
    result = {row["turn_id"]: row for row in records}
    assert len(result) == len(records)
    return result


def validate_turns(rows):
    dialogue, tts = keyed(rows, "dialogue"), keyed(rows, "tts_result")
    starts, ends = keyed(rows, "playback_started"), keyed(rows, "playback_ended")
    assert set(dialogue) == set(tts)
    expected_audio = {turn for turn, row in tts.items() if row["tts"]["status"] == "ok"}
    assert set(starts) == set(ends) == expected_audio
    for turn, row in tts.items():
        t = row["tts"]
        d = dialogue[turn]["dialogue"]
        assert t["turn_id"] == d["turn_id"] == turn
        assert t["speech_rate"] == d["speech_rate"]
        assert dialogue[turn]["elapsed_ms"] <= row["elapsed_ms"]
        if t["status"] == "control":
            assert t["audio"] is None and t["action"] == d["action"]
            continue
        assert t["status"] == "ok" and t["backend"] == "piper-native-cli"
        assert t["text"] == d["repeat_text" if d["action"] == "repeat" else "reply_text"]
        assert (t["sample_rate"], t["channels"], t["sample_width"]) == (22050, 1, 2)
        assert t["frames"] > 0 and t["duration_s"] == round(t["frames"] / t["sample_rate"], 4)
        assert t["tts_ms"] >= 0 and row["tts_ms"] == t["tts_ms"]
        assert t["pcm_gain"] == 0.75
        assert len(t["sha256"]) == 64
        for segment in t["segments"]:
            assert all(segment[field] == expected for field, expected in FINGERPRINTS.items())
        start, end = starts[turn], ends[turn]
        assert start["sample_rate"] == 22050 and start["wav_duration_s"] == t["duration_s"]
        assert row["elapsed_ms"] <= start["elapsed_ms"] < end["elapsed_ms"]
        assert end["outcome"] in {"completed", "stopped"}
        assert abs((end["elapsed_ms"] - start["elapsed_ms"]) - end["played_ms"]) <= 0.21
        assert "Rate 22050 Hz, Mono" in end["stderr"]
        if end["outcome"] == "completed":
            assert end["return_code"] == 0 and end["stopped_by_turn_id"] is None
    return dialogue, {k: v["tts"] for k, v in tts.items()}, starts, ends


def audit(folder):
    source = folder / "source"
    archive = source / "E岗_树莓派联调验收回传_20261203.zip"
    assert sha(archive) == ARCHIVE_SHA256
    with ZipFile(archive) as z:
        assert z.testzip() is None and sorted(z.namelist()) == sorted(FILES)
        for name in FILES:
            assert z.read(name) == (source / name).read_bytes()
    playback, virtual, phone = [load(source / n) for n in FILES[1:]]
    d, t, starts, ends = validate_turns(playback)
    assert len(d) == 11 and len(starts) == 9
    assert [ends[k]["outcome"] for k in ends].count("completed") == 8
    assert ends["pi-09"]["outcome"] == "stopped"
    assert t["pi-08"]["action"] == "set_rate" and t["pi-10"]["action"] == "stop"
    assert d["pi-03"]["dialogue"]["checklist"] == ["雨伞"]
    assert t["pi-04"]["sha256"] == t["pi-05"]["sha256"] == t["pi-09"]["sha256"]
    assert t["pi-06"]["sha256"] == t["pi-07"]["sha256"]
    assert t["pi-06"]["frames"] > t["pi-04"]["frames"]
    repeats = ["pi-05", "pi-07", "pi-09"]
    assert all(t[k]["cache_hits"] > 0 and t[k]["cache_misses"] == 0 for k in repeats)
    assert len({x["audio"] for x in t.values() if x["audio"]}) == 9
    stop = select(playback, "stop_requested")
    assert len(stop) == 1 and stop[0]["turn_id"] == "pi-10"
    assert starts["pi-09"]["elapsed_ms"] < stop[0]["elapsed_ms"] < ends["pi-09"]["elapsed_ms"]
    assert ends["pi-09"]["stopped_by_turn_id"] == "pi-10"
    stop_ms = round(ends["pi-09"]["elapsed_ms"] - stop[0]["elapsed_ms"], 3)
    derived = [ends[k]["outcome"] if k in ends else "control" for k in d]
    acceptance = select(playback, "acceptance")[0]
    assert derived == acceptance["expected"] == acceptance["outcomes"] and acceptance["passed"]
    assert not acceptance["capture_checked"]

    run = virtual[0]
    assert run["capture_hardware"] is False and "null" in run["recorder"]
    pause = select(virtual, "capture_paused")[0]
    v_start, v_end = select(virtual, "playback_started")[0], select(virtual, "playback_ended")[0]
    captures = select(virtual, "capture_running")
    assert len(captures) == 2 and all(x["observed_pcm_bytes"] > 0 for x in captures)
    assert captures[0]["elapsed_ms"] < pause["elapsed_ms"] < v_start["elapsed_ms"] < v_end["elapsed_ms"] < captures[1]["elapsed_ms"]
    assert v_start["capture_paused"] and pause["was_running"]
    assert captures[0]["pid"] == pause["pid"] and captures[1]["pid"] != pause["pid"]
    assert select(virtual, "virtual_capture_check")[0]["passed"]

    pd, pt, ps, pe = validate_turns(phone)
    asr = keyed(phone, "asr_result")
    assert len(pd) == 3 and set(asr) == set(pd)
    assert all(x["outcome"] == "completed" for x in pe.values())
    assert all(row["asr"]["text"] == pd[k]["input_text"] for k, row in asr.items())
    assert all(row["asr"]["status"] == "ok" for row in asr.values())
    assert all(row["dialogue"]["status"] == "clarify" and row["dialogue"]["checklist"] is None for row in pd.values())
    assert select(phone, "file_chain_result")[0]["playback_outcomes"] == ["completed"] * 3

    return {
        "scope": "offline consistency audit of supplied Raspberry Pi event logs; no new device run",
        "archive_sha256": ARCHIVE_SHA256,
        "source_sha256": {name: sha(source / name) for name in FILES},
        "event_counts": {name: dict(Counter(x["event"] for x in rows)) for name, rows in zip(FILES[1:], [playback, virtual, phone])},
        "hardware_reported": playback[0]["hardware"], "playback_device": playback[0]["player"],
        "source_git_commit_recorded": False, "a_controller_source_included": False,
        "wav_files_included": 0, "wav_bytes_reverified": False,
        "logged_model_fingerprints_match": True,
        "playback": {"dialogue_turns": 11, "audio_turns": 9, "completed": 8, "stopped": 1,
                     "control_turns": 2, "log_consistency_passed": True,
                     "stop_request_to_process_exit_ms": stop_ms, "stop_latency_is_acoustic_measurement": False},
        "pi_cache_observations": {
            "capacity": 16, "same_normal_audio_sha256_reported": t["pi-04"]["sha256"],
            "same_slow_audio_sha256_reported": t["pi-06"]["sha256"],
            "normal_first_ms": t["pi-04"]["tts_ms"], "normal_repeats_ms": [t[k]["tts_ms"] for k in ["pi-05", "pi-09"]],
            "slow_first_ms": t["pi-06"]["tts_ms"], "slow_repeat_ms": t["pi-07"]["tts_ms"],
            "scope": "single-run logged requests in same instance; no general speedup claim"},
        "capture": {"virtual_null_pause_resume_passed": True, "real_microphone_tested": False,
                    "observed_pcm_bytes_before_after": [x["observed_pcm_bytes"] for x in captures]},
        "phone_files": {"recordings": 3, "responses_played_completely": 3, "live_microphone_tested": False,
                        "task_completed": False, "asr_accuracy_measured": False,
                        "asr_time_scope": "reported inference metrics; no ASR-start/end events to establish continuous end-to-end latency",
                        "turns": [{"recording": asr[k]["asr"]["recording"], "recognized_text": asr[k]["asr"]["text"],
                                   "asr_ms_reported": asr[k]["asr"]["asr_ms"], "dialogue_status": row["dialogue"]["status"],
                                   "reply_text": row["dialogue"]["reply_text"], "tts_ms": pt[k]["tts_ms"],
                                   "playback_outcome": pe[k]["outcome"]} for k, row in pd.items()]},
        "formal_human_listening_status": "deferred_to_next_stage", "formal_human_participants": 0,
        "pending": ["real microphone capture pause/resume and live capture chain",
                    "B/D phone-recording recognition and task completion follow-up", "next-stage human listening study"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.source)
    if args.output:
        if args.output.exists():
            parser.error("output must not already exist")
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        expected = json.loads((args.source / "audit.json").read_text(encoding="utf-8"))
        assert report == expected, "Audit differs from preserved audit.json"
    print(json.dumps({"status": "ok", "playback": report["playback"], "capture": report["capture"],
                      "phone_task_completed": report["phone_files"]["task_completed"]}, ensure_ascii=False))
