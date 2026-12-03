"""从仓库的正常入口回放合成音频，核查唤醒、断句、逐轮交付和超时残句。"""

import argparse
import csv
import hashlib
import json
import sys
import time
import wave
from pathlib import Path

from asr.dialogue_bridge import deliver
from asr.wake_stream import WakeAsrAdapter, load_config, wav_frames

ASR = Path(__file__).resolve().parents[1]


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def c_read(path):
    """C 岗读取同一段原声的最小检查：格式 + 采样数 + 哈希。"""
    with wave.open(str(path), "rb") as w:
        fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype())
        n = w.getnframes()
    return {"c_format_ok": fmt == (1, 2, 16000, "NONE"), "c_samples": n,
            "c_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def stream_slice(stream_path, a, b):
    with wave.open(str(stream_path), "rb") as w:
        w.setpos(a)
        return w.readframes(b - a)


def wav_data(path):
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


def decision(r):
    return {k: r.get(k) for k in ("status", "asr_status", "route", "reply_text", "action", "speech_rate", "checklist")}


def run(config, manifest_path, dialogue_root, out):
    cfg = load_config(config)
    from asr.evaluation.run_manifest import load_dialogue
    DialogueEngine = load_dialogue(dialogue_root.resolve())

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_dir = manifest_path.parent
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    first = WakeAsrAdapter(cfg, out / "audio", session="load")
    load_ms = round((time.perf_counter() - t0) * 1000, 1)
    recognizer = first.asr

    case_rows, turn_rows, wake_rows = [], [], []
    for case in manifest["cases"]:
        cid = case["case_id"]
        stream = data_dir / case["stream"]
        if hashlib.sha256(stream.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"{cid}: WAV hash differs from manifest")
        adapter = WakeAsrAdapter(cfg, out / "audio" / cid, session=cid, recognizer=recognizer)
        engine = DialogueEngine()
        started = time.perf_counter()
        events = list(adapter.run(wav_frames(stream)))
        run_ms = round((time.perf_counter() - started) * 1000, 1)
        marks = case["marks"]
        wakes = [e for e in events if e["event"] == "wake"]
        rejects = [e for e in events if e["event"] == "wake_reject"]
        turns = [e for e in events if e["event"] == "turn"]
        exp = case["expect"]

        # ---- 逐个唤醒/负例口令：是否在其有效段附近产生 wake 事件
        for m in marks:
            if m["kind"] not in ("wake", "negative"):
                continue
            a, b = m["active_start"] / 16, m["active_end"] / 16
            hit = [w for w in wakes if w["start_ms"] <= b and w["end_ms"] >= a]
            cand = [r for r in rejects if r.get("start_ms", -1) <= b and r.get("end_ms", -1) >= a]
            wake_rows.append({"tag": config.stem, "case_id": cid, "group": case["group"], "label": m["label"],
                              "spoken": m["text"], "expected_wake": m["kind"] == "wake",
                              "wake_detected": bool(hit),
                              "asr_text": (hit or cand or [{}])[0].get("text", ""),
                              "reason": (hit or cand or [{}])[0].get("reason", "no_candidate"),
                              "snr_db": case.get("snr_db_actual", "")})
        false_wakes = [w for w in wakes if not any(
            m["kind"] == "wake" and w["start_ms"] <= m["active_end"] / 16 and w["end_ms"] >= m["active_start"] / 16
            for m in marks)]

        # ---- 逐轮：边界、C 可读、交 D
        cmd_marks = [m for m in marks if m["kind"] == "command"]
        exp_turns = exp["turns"]
        for i, ev in enumerate(turns):
            row = {"tag": config.stem, "case_id": cid, "group": case["group"], "turn_id": ev["turn_id"],
                   "status": ev["status"], "reason": ev["reason"], "text": ev["text"],
                   "partial_text": ev.get("partial_text", ""), "audio": ev["audio"],
                   "start_ms": ev["start_ms"], "end_ms": ev["end_ms"], "speech_ms": ev["speech_ms"],
                   "asr_ms": ev.get("asr_ms", ""), "deliver_to_d": ev["deliver_to_d"]}
            e = exp_turns[i] if i < len(exp_turns) else {}
            row["expected_status"] = e.get("status", "<none>")
            row["status_match"] = e.get("status") == ev["status"]
            ref = e.get("ref")
            row["ref"] = ref or ""
            if ref and ev["status"] == "ok":
                hyp = adapter.recognize.normalize_spoken(ev["text"])
                r = adapter.recognize.normalize_spoken(ref)
                row["char_errors"], row["ref_chars"] = edits(r, hyp), len(r)
            # 首尾边界：命令源片段有效段 [active_start, active_end) 是否完整落在交付 WAV 内
            m = next((m for m in cmd_marks if m["active_start"] < ev["end_sample"] and m["active_end"] > ev["start_sample"]), None)
            if m:
                row["src_label"] = m["label"]
                row["head_lost_ms"] = round(max(0, ev["start_sample"] - m["active_start"]) / 16, 1)
                row["tail_lost_ms"] = round(max(0, m["active_end"] - ev["end_sample"]) / 16, 1)
                row["head_margin_ms"] = round((m["active_start"] - ev["start_sample"]) / 16, 1)
                row["tail_margin_ms"] = round((ev["end_sample"] - m["active_end"]) / 16, 1)
                row["wake_leak"] = any(w["end_ms"] * 16 > ev["start_sample"] and w["start_ms"] * 16 < ev["start_sample"]
                                       for w in wakes)
            if ev["audio"]:
                row.update(c_read(ev["audio"]))
                row["bit_exact_vs_stream"] = wav_data(ev["audio"]) == stream_slice(stream, ev["start_sample"], ev["end_sample"])
            # D：ok 轮交原始 text 执行；非 ok 轮按状态交 D 取提示语，D 不改清单
            before = (engine.sessions.get(cid).checklist if cid in engine.sessions else None)
            before = list(before) if before is not None else None
            req = {"turn_id": ev["turn_id"], "session_id": cid, "text": ev["text"] if ev["deliver_to_d"] else "",
                   "status": ev["d_status"]}
            d = deliver(engine, req)
            after = engine.sessions[cid].checklist if cid in engine.sessions else None
            row.update(d_route=d.get("route"), d_reply=d.get("reply_text"), d_action=d.get("action"),
                       d_checklist=json.dumps(after, ensure_ascii=False), d_status=d.get("status"))
            if ev["status"] != "ok":
                row["d_checklist_changed"] = before != after
            if ev["status"] == "timeout":
                # 反事实：若把残句当作 ok 交给 D（错误做法），D 会做什么
                cf = deliver(DialogueEngine(), {"session_id": "cf", "text": ev.get("partial_text", ""), "status": "ok"})
                row["counterfactual_if_partial_sent"] = json.dumps(decision(cf), ensure_ascii=False)
                row["partial_forwarded"] = bool(req["text"])
                row["partial_executed"] = row["partial_forwarded"] and d.get("status") == "ok"
            turn_rows.append(row)

        n_ok = sum(1 for t in turns if t["status"] == "ok")
        verdict = (not false_wakes and len(wakes) == exp["wakes"] and len(turns) == len(exp_turns)
                   and all(t["status"] == e["status"] for t, e in zip(turns, exp_turns)))
        case_rows.append({"tag": config.stem, "case_id": cid, "group": case["group"], "note": case["note"],
                          "source": case["source"], "snr_db": case.get("snr_db_actual"), "noise": case.get("noise"),
                          "expected_wakes": exp["wakes"], "wakes": len(wakes), "false_wakes": len(false_wakes),
                          "expected_turn_status": [e["status"] for e in exp_turns],
                          "turn_status": [t["status"] for t in turns], "ok_turns": n_ok,
                          "pass": verdict, "run_ms": run_ms, "stream_ms": case["duration_ms"],
                          "events": events})
        print(cid, "PASS" if verdict else "FAIL", [e["event"] + ":" + str(e.get("status") or e.get("text") or e.get("reason")) for e in events], flush=True)

    # ---- 写结果
    with (out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for r in case_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name, rows in (("turns.csv", turn_rows), ("wake.csv", wake_rows)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows)

    pos = [r for r in wake_rows if r["expected_wake"]]
    negs = [r for r in wake_rows if not r["expected_wake"]]
    ok_rows = [r for r in turn_rows if r["status"] == "ok" and "char_errors" in r]
    bound = [r for r in turn_rows if "head_lost_ms" in r and r["status"] in ("ok", "timeout")]
    noise_only = [c for c in case_rows if c["group"] == "背景声/底噪" and c["expected_wakes"] == 0]
    summary = {
        "tag": config.stem, "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "dialogue_root": str(dialogue_root),
        "wake_phrases": cfg["wake_phrases"], "wake_aliases": cfg.get("wake_aliases", []),
        "source": "合成样音/文件回放（Microsoft Huihui Desktop）",
        "model_load_ms": load_ms,
        "cases_pass": f"{sum(c['pass'] for c in case_rows)}/{len(case_rows)}",
        "wake_success": f"{sum(r['wake_detected'] for r in pos)}/{len(pos)}",
        "near_miss_false_wake": f"{sum(r['wake_detected'] for r in negs)}/{len(negs)}",
        "noise_only_streams_false_wake": f"{sum(c['false_wakes'] > 0 for c in noise_only)}/{len(noise_only)}",
        "all_false_wake_events": sum(c["false_wakes"] for c in case_rows),
        "ok_turn_cer": (f"{sum(r['char_errors'] for r in ok_rows)}/{sum(r['ref_chars'] for r in ok_rows)}"
                        if ok_rows else "0/0"),
        "boundary_turns_checked": len(bound),
        "head_lost_turns": f"{sum(r['head_lost_ms'] > 0 for r in bound)}/{len(bound)}",
        "tail_lost_turns": f"{sum(r['tail_lost_ms'] > 0 for r in bound if r['status'] == 'ok')}/{sum(r['status'] == 'ok' for r in bound)}",
        "min_head_margin_ms": min((r["head_margin_ms"] for r in bound), default=None),
        "min_tail_margin_ms_ok": min((r["tail_margin_ms"] for r in bound if r["status"] == "ok"), default=None),
        "bit_exact_turn_audio": f"{sum(bool(r.get('bit_exact_vs_stream')) for r in turn_rows if r['audio'])}/{sum(1 for r in turn_rows if r['audio'])}",
        "c_readable": f"{sum(bool(r.get('c_format_ok')) for r in turn_rows if r['audio'])}/{sum(1 for r in turn_rows if r['audio'])}",
        "timeout_turns": sum(r["status"] == "timeout" for r in turn_rows),
        "timeout_partial_forwarded": sum(bool(r.get("partial_forwarded")) for r in turn_rows),
        "timeout_partial_executed": sum(bool(r.get("partial_executed")) for r in turn_rows),
        "non_ok_turns_changed_checklist": sum(r.get("d_checklist_changed") is True for r in turn_rows),
        "failed_cases": [c["case_id"] for c in case_rows if not c["pass"]],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ASR / "wake_config.json")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dialogue-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    summary = run(args.config, args.manifest, args.dialogue_root, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
