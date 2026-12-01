"""Decode audio and commit D state first; read the reference file only for offline scoring."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from asr.dialogue_bridge import deliver
from asr.evaluation.run_manifest import (
    domain_terms,
    load_dialogue,
    make_probe,
    read_manifest,
)
from asr.recognize import DEFAULT_BEAM, DEFAULT_S1, WenetRecognizer, normalize_spoken
from asr.rerank import edit_distance, rerank

DECODERS = ("attention", "ctc_greedy", "ctc_prefix")
MODES = DECODERS + ("domain", "context", "joint")
FIELDS = (
    "status",
    "route",
    "action",
    "reply_text",
    "repeat_text",
    "speech_rate",
    "checklist",
)


def jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text("utf-8-sig").splitlines()
        if line.strip()
    ]


def write_rows(path, rows):
    with path.open("w", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def decision(reply):
    return {k: reply.get(k) for k in FIELDS} | {
        "faq_id": (reply.get("faq") or {}).get("id")
    }


def state(engine, sid):
    session = engine.sessions.get(sid)
    return {
        k: getattr(session, k, None) for k in ("checklist", "last_reply", "speech_rate")
    } | {
        "checklist": None
        if not session or session.checklist is None
        else list(session.checklist)
    }


def recognize(manifest, root, s1, out):
    engine_type = load_dialogue(root)
    terms = domain_terms(root)
    started = time.perf_counter()
    recognizer = WenetRecognizer(s1)
    load_ms = (time.perf_counter() - started) * 1000
    seen = set()
    rows = []
    for turns in read_manifest(manifest):
        engines = {mode: engine_type() for mode in MODES}
        for row in turns:
            sid, tid = row["session_id"], row["turn_id"]
            if tid in seen:
                raise ValueError(f"duplicate turn ID: {tid}")
            seen.add(tid)
            wav = manifest.parent / row["wav"]
            digest = hashlib.sha256(wav.read_bytes()).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"audio changed: {tid}")
            events = {
                d: recognizer.recognize_wav(wav, tid, decoder=d, beam=DEFAULT_BEAM)
                for d in DECODERS
            }
            for event in events.values():
                if event["status"] == "error":
                    raise RuntimeError(event.get("error", tid))
            candidates = events["ctc_prefix"].get("candidates", [])
            item = dict(
                session_id=sid,
                turn_id=tid,
                turn_index=row["turn_index"],
                sha256=digest,
                candidates=candidates,
                modes={},
            )
            for mode, engine in engines.items():
                event = events.get(mode, events["ctc_prefix"])
                text = event["text"]
                mode_start = time.perf_counter()
                before = state(engine, sid)
                choice = {"reason": "decoder_top1", "index": 0}
                if mode not in DECODERS and candidates and event["status"] == "ok":
                    probe, checklist = make_probe(engine, sid)
                    choice = rerank(
                        candidates,
                        probe,
                        domain_terms=terms if mode != "context" else (),
                        checklist_before=checklist,
                        use_context_terms=mode != "domain",
                    )
                    text = candidates[choice["index"]]["text"]
                extra = (time.perf_counter() - mode_start) * 1000
                reply = deliver(
                    engine,
                    dict(
                        session_id=sid, turn_id=tid, status=event["status"], text=text
                    ),
                )
                item["modes"][mode] = dict(
                    raw=event["text"],
                    text=text,
                    asr_status=event["status"],
                    decision=decision(reply),
                    before=before,
                    after=state(engine, sid),
                    choice=choice,
                    decode_ms=event["asr_ms"],
                    select_ms=round(extra, 4),
                    dialogue_ms=reply["dialogue_ms"],
                )
            rows.append(item)
    write_rows(out / "predictions.jsonl", rows)
    return load_ms


def effect(result, before):
    return result["checklist"] != before["checklist"] or result["action"] in (
        "repeat",
        "set_rate",
        "stop",
    )


def intent_ok(ref, actual):
    target = ref.get("expected_decision")
    if not target:
        return None
    label = ref.get("expected_label")
    if label is None:
        return all(actual.get(k) == v for k, v in target.items())
    if label == "noop":
        return (
            actual["status"] == "clarify"
            and actual["action"] is None
            and actual["checklist"] == ref["checklist_before"]
        )
    keys = ["status", "route", "action", "checklist"]
    if label.startswith("faq:"):
        keys.append("faq_id")
    if label in ("repeat", "show") or label.endswith("+repeat"):
        keys.append("reply_text" if label == "show" else "repeat_text")
    if label.startswith("set_rate:"):
        keys.append("speech_rate")
    return all(actual[k] == target[k] for k in keys)


def score(predictions, labels, root):
    engine_type = load_dialogue(root)
    terms = domain_terms(root)
    references = {r["turn_id"]: r for r in jsonl(labels)}
    engines = {}
    per_turn = []
    for record in jsonl(predictions):
        tid, sid = record["turn_id"], record["session_id"]
        ref = references[tid]
        if ref.get("sha256", record["sha256"]) != record["sha256"]:
            raise ValueError(f"label/audio mismatch: {tid}")
        direct_engine = engines.setdefault((sid, "direct"), None)
        if direct_engine is None:
            direct_engine = engines[sid, "direct"] = engine_type()
        reference_state_probe, _ = make_probe(direct_engine, sid)
        direct = decision(direct_engine.handle_turn(sid, ref["text"]))
        # Historical frozen decisions or manually specified demo expectations may be partial.
        target = ref.get("expected_decision", {})
        good = lambda d: all(d.get(k) == v for k, v in target.items())
        reference = normalize_spoken(ref["text"])
        keywords = {t for t in terms if normalize_spoken(t) in reference}
        item = dict(
            turn_id=tid,
            session_id=sid,
            reference=ref["text"],
            ref_chars=len(reference),
            keywords=sorted(keywords),
            direct=direct,
            expected=target,
            direct_gold=intent_ok(ref, direct),
            direct_strict=good(direct) if target else None,
            modes={},
        )
        for mode, result in record["modes"].items():
            if (sid, mode) not in engines:
                engines[sid, mode] = engine_type()
            replay = engines[sid, mode]
            probe, _ = make_probe(replay, sid)
            counterfactual = decision(probe(ref["text"]))
            isolated = (
                decision(reference_state_probe(result["text"]))
                if result["asr_status"] == "ok"
                else None
            )
            actual = decision(
                deliver(
                    replay,
                    dict(
                        session_id=sid,
                        turn_id=tid,
                        text=result["text"],
                        status=result["asr_status"],
                    ),
                )
            )
            if actual != result["decision"]:
                raise ValueError(f"D state replay mismatch {tid} {mode}")
            text = normalize_spoken(result["text"])
            exact_d = actual == direct
            correct = intent_ok(ref, actual)
            failure = []
            if target and not intent_ok(ref, direct):
                failure.append("reference_text_D_failure")
            if counterfactual != direct:
                failure.append("earlier_state_divergence")
            if counterfactual != actual:
                failure.append("current_ASR_changes_D")
            if text != reference and exact_d:
                failure.append("transcription_changed_same_D")
            item["modes"][mode] = dict(
                text=result["text"],
                edits=edit_distance(reference, text),
                keywords_hit=sum(normalize_spoken(k) in text for k in keywords),
                same_as_direct=exact_d,
                gold=correct,
                strict_gold=good(actual) if target else None,
                false_execution=effect(actual, result["before"])
                and actual != counterfactual,
                counterfactual=counterfactual,
                asr_on_correct_prior=isolated,
                reasons=failure,
                decode_ms=result["decode_ms"],
                select_ms=result["select_ms"],
            )
        per_turn.append(item)
    summaries = {}
    for mode in MODES:
        rows = [r["modes"][mode] for r in per_turn]
        groups = {}
        for r, m in zip(per_turn, rows):
            if m["gold"] is not None:
                groups.setdefault(r["session_id"], []).append(m["gold"])
        # Incomplete sessions (including skipped audio) cannot pass.
        planned = {}
        for r in references.values():
            if r.get("expected_decision"):
                planned[r["session_id"]] = planned.get(r["session_id"], 0) + 1
        baseline = [r["modes"]["ctc_prefix"] for r in per_turn]
        ms = sorted(r["decode_ms"] + r["select_ms"] for r in rows)
        summaries[mode] = dict(
            turns=len(rows),
            edits=sum(r["edits"] for r in rows),
            ref_chars=sum(r["ref_chars"] for r in per_turn),
            keyword_hits=sum(r["keywords_hit"] for r in rows),
            keywords=sum(len(r["keywords"]) for r in per_turn),
            same_as_direct=sum(r["same_as_direct"] for r in rows),
            correct=sum(r["gold"] is True for r in rows),
            scored=sum(r["gold"] is not None for r in rows),
            sessions_ok=sum(
                len(groups.get(s, [])) == n and all(groups[s])
                for s, n in planned.items()
            ),
            sessions=len(planned),
            false_executions=sum(r["false_execution"] for r in rows),
            fewer_errors=sum(r["edits"] < b["edits"] for r, b in zip(rows, baseline)),
            more_errors=sum(r["edits"] > b["edits"] for r, b in zip(rows, baseline)),
            execution_fixed=sum(
                r["gold"] is True and b["gold"] is False for r, b in zip(rows, baseline)
            ),
            execution_broken=sum(
                r["gold"] is False and b["gold"] is True for r, b in zip(rows, baseline)
            ),
            median_ms=round(statistics.median(ms), 2),
            p95_ms=round(ms[(95 * len(ms) + 99) // 100 - 1], 2),
            mean_selection_ms=round(statistics.mean(r["select_ms"] for r in rows), 3),
        )
    return per_turn, summaries


def run(manifest, labels, dialogue_root, out, s1=DEFAULT_S1):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    load_ms = recognize(manifest, dialogue_root, s1, out)
    rows, summary = score(out / "predictions.jsonl", labels, dialogue_root)
    write_rows(out / "scores.jsonl", rows)
    summary = dict(
        model_load_ms=round(load_ms, 2),
        reference_text_D_correct=sum(r["direct_gold"] is True for r in rows),
        reference_text_strict=sum(r["direct_strict"] is True for r in rows),
        reference_text_scored=sum(r["direct_gold"] is not None for r in rows),
        modes=summary,
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), "utf8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "labels", "dialogue-root", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--s1", type=Path, default=DEFAULT_S1)
    args = parser.parse_args()
    run(args.manifest, args.labels, args.dialogue_root.resolve(), args.out, args.s1)
