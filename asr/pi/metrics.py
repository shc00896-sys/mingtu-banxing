"""B metrics for annotated full streams. Reference text enters only the scoring pass."""

import math
import statistics
import time

from asr.dialogue_bridge import deliver
from asr.evaluation.check_runtime import peak_mib
from asr.evaluation.collection import checksum
from asr.evaluation.compare_commands import (
    decision,
    intent_ok,
    jsonl,
    state,
    write_rows,
)
from asr.evaluation.run_manifest import load_dialogue, make_probe
from asr.pi.live import CONFIG, save_json
from asr.recognize import normalize_spoken
from asr.rerank import edit_distance
from asr.wake_stream import WakeAsrAdapter, load_config, wav_frames


def timing(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0, "median_ms": None, "p95_ms": None}
    return dict(
        n=len(vals),
        median_ms=round(statistics.median(vals), 2),
        p95_ms=round(vals[math.ceil(0.95 * len(vals)) - 1], 2),
    )


def fraction(count, total):
    return {
        "count": count,
        "total": total,
        "rate": round(count / total, 5) if total else None,
    }


def full_streams(rows, folder, dialogue, out, source):
    """rows can include skipped trials. Preserve every actual ok turn and its D decision."""
    out.mkdir(parents=True, exist_ok=True)
    Dialogue = load_dialogue(dialogue.resolve())
    actual = Dialogue()
    start = time.perf_counter()
    adapter = WakeAsrAdapter(load_config(CONFIG), out / "segments", session="pi")
    load_ms = round(1000 * (time.perf_counter() - start), 2)
    observations = {}
    for row in rows:
        if row.get("status") == "skip":
            continue
        key, sid = row["turn_id"], row["session_id"]
        path = folder / row["wav"]
        if checksum(path) != row["sha256"]:
            raise ValueError(f"WAV 哈希不符: {key}")
        start = time.perf_counter()
        events = list(adapter.run(wav_frames(path)))
        run_ms = round(1000 * (time.perf_counter() - start), 2)
        before = state(actual, sid)
        replies = []
        for event in events:
            if event["event"] == "turn":
                replies.append(decision(deliver(actual, dict(event, session_id=sid))))
        observations[key] = dict(
            turn_id=key,
            sha256=row["sha256"],
            session_id=sid,
            events=events,
            replies=replies,
            state_before=before,
            state_after=state(actual, sid),
            run_ms=run_ms,
        )
    write_rows(out / "stream-events.jsonl", observations.values())
    # Evaluate the recorded predictions against the intended task on an independent D session.
    direct = Dialogue()
    details = []
    for row in rows:
        key, sid = row["turn_id"], row["session_id"]
        obs = observations.get(key, {})
        events = obs.get("events", [])
        wakes = sum(e["event"] == "wake" for e in events)
        turns = [e for e in events if e["event"] == "turn"]
        recorded = key in observations
        detail = dict(
            turn_id=key,
            recorded=recorded,
            kind=row.get("kind", "demo"),
            reference=row["text"],
            wakes=wakes,
            statuses=[e["status"] for e in turns],
            expected=row.get("expected_decision"),
        )
        if detail["kind"] == "demo":
            probe, _ = make_probe(direct, sid)
            texts = [e["text"] for e in turns if e["status"] == "ok"]
            text = "".join(texts)
            expected = decision(direct.handle_turn(sid, row["text"]))
            independent = decision(probe(text)) if len(texts) == 1 else None
            replies = obs.get("replies", [])
            output = replies[0] if len(replies) == 1 else None
            ref = normalize_spoken(row["text"])
            detail.update(
                raw_turn_texts=texts,
                ref_chars=len(ref),
                edits=edit_distance(ref, normalize_spoken(text)),
                reference_reply=expected,
                actual_replies=replies,
                state_before=obs.get("state_before"),
                state_after=obs.get("state_after"),
                asr_on_correct_prior=independent,
                correct=bool(
                    recorded
                    and wakes == 1
                    and len(turns) == 1
                    and turns[0]["status"] == "ok"
                    and output
                    and intent_ok(row, output)
                ),
            )
        else:
            targets = {"call": 1, "mention": 0, "room": 0, "empty": 1, "timeout": 1}
            kind = detail["kind"]
            required = {"empty": ["empty"], "timeout": ["timeout"]}
            detail["pass"] = (
                recorded
                and wakes == targets[kind]
                and (
                    kind not in required
                    or (
                        detail["statuses"] == required[kind]
                        and all(r["status"] == "skipped" for r in obs["replies"])
                    )
                )
            )
        details.append(detail)
    write_rows(out / "stream-scores.jsonl", details)
    demo = [d for d in details if d["kind"] == "demo"]
    measured = [d for d in demo if d["recorded"]]
    summary = dict(
        source=source,
        planned=len(rows),
        recorded=len(observations),
        model_load_ms=load_ms,
        process_peak_mib=peak_mib(),
        wake_compute=timing(
            e.get("asr_ms")
            for v in observations.values()
            for e in v["events"]
            if e["event"] in ("wake", "wake_reject")
        ),
        command_decode=timing(
            e.get("asr_ms")
            for v in observations.values()
            for e in v["events"]
            if e["event"] == "turn"
        ),
        stream_compute=timing(v["run_ms"] for v in observations.values()),
    )
    for name in ("call", "mention", "room", "empty", "timeout"):
        group = [d for d in details if d["recorded"] and d["kind"] == name]
        if group:
            metric = {
                "call": "wake_hit",
                "mention": "mention_false_wake",
                "room": "room_false_wake",
                "empty": "empty_guard",
                "timeout": "timeout_guard",
            }[name]
            summary[metric] = fraction(
                sum(
                    (
                        d["wakes"] > 0
                        if name in ("call", "mention", "room")
                        else d["pass"]
                    )
                    for d in group
                ),
                len(group),
            )
    if demo:
        summary.update(
            wake_and_task_correct=fraction(
                sum(d["correct"] for d in measured), len(measured)
            ),
            complete_session_success=(
                len(demo) == 7 and all(d["correct"] for d in demo)
            ),
            cer_including_missed_wakes=fraction(
                sum(d["edits"] for d in measured), sum(d["ref_chars"] for d in measured)
            ),
        )
    save_json(out / "summary.json", summary)
    return summary


def command_results(out):
    rows = jsonl(out / "scores.jsonl")
    records = []
    for r in rows:
        mode = r["modes"]["attention"]
        records.append(
            dict(
                turn_id=r["turn_id"],
                reference=r["reference"],
                raw_text=mode["text"],
                edits=mode["edits"],
                ref_chars=r["ref_chars"],
                ms=mode["decode_ms"],
                keywords=len(r["keywords"]),
                keyword_hits=mode["keywords_hit"],
                same_as_direct=mode["same_as_direct"],
            )
        )
    write_rows(out / "attention-details.jsonl", records)
    return dict(
        recorded=len(rows),
        cer=fraction(
            sum(r["edits"] for r in records), sum(r["ref_chars"] for r in records)
        ),
        keyword_hits=fraction(
            sum(r["keyword_hits"] for r in records), sum(r["keywords"] for r in records)
        ),
        same_as_direct=fraction(
            sum(r["same_as_direct"] for r in records), len(records)
        ),
        command_decode=timing(r["ms"] for r in records),
        process_peak_mib=peak_mib(),
    )
