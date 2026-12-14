"""Run a WAV manifest through B → D and write one JSONL line per turn.

Manifest: UTF-8 JSONL, one turn per line, fields session_id, turn_index, turn_id,
wav (relative to the manifest, forward slashes) and optional sha256.  Any other
field (for example a reference text) is ignored and never reaches recognition.

Modes, all on the same WAV and the same D version:
  baseline   CTC prefix search, first choice goes to D (no re-ranking)
  rerank     same search and candidates, asr.rerank may pick another candidate
  attention / ctc_greedy   the earlier decoders, as extra baselines

Each session gets a new DialogueEngine and keeps its history across its turns.
In rerank mode the probe runs D on a deep copy of that session's state *before*
the turn (checklist, last reply, speech rate); the real session is updated only
with the chosen text.
"""

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from asr.dialogue_bridge import deliver
from asr.recognize import DEFAULT_BEAM, DEFAULT_S1, WenetRecognizer

MODES = ("baseline", "rerank", "attention", "ctc_greedy")
DECISION_KEYS = ("status", "route", "action", "reply_text", "repeat_text", "speech_rate", "checklist", "faq_score")


def load_dialogue(root):
    sys.path.insert(0, str(root))
    try:
        import dialogue
        if Path(dialogue.__file__).resolve().parent != (root / "dialogue").resolve():
            raise RuntimeError("loaded D package differs from the requested checkout; start a fresh process")
        from dialogue import DialogueEngine
    finally:
        sys.path.remove(str(root))
    return DialogueEngine


def domain_terms(root):
    """Terms D itself treats as domain vocabulary: FAQ required terms and alias table entries."""
    terms = set()
    faq = root / "data" / "faq"
    with (faq / "QA.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for group in row["required_terms"].split(";"):
                terms.update(t.strip() for t in group.split("|") if len(t.strip()) >= 2)
    with (faq / "domain_terms.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            terms.update(t for t in (row["alias"].strip(), row["canonical"].strip()) if len(t) >= 2)
    return tuple(sorted(terms))


def make_probe(engine, session_id):
    """Return probe(text) that answers on a copy of the session as it is now."""
    before = copy.deepcopy(engine.sessions.get(session_id))

    def probe(text):
        shadow = copy.copy(engine)
        shadow.sessions = {} if before is None else {session_id: copy.deepcopy(before)}
        return shadow.handle_turn(session_id, text)

    checklist = None if before is None or before.checklist is None else list(before.checklist)
    return probe, checklist


def read_manifest(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    for row in rows:
        for key in ("session_id", "turn_index", "turn_id", "wav"):
            if key not in row:
                raise ValueError(f"清单缺少字段 {key}: {row}")
    order = {}
    for row in rows:
        order.setdefault(row["session_id"], []).append(row)
    return [sorted(turns, key=lambda r: r["turn_index"]) for turns in order.values()]


def run(manifest, dialogue_root, s1, beam, mode, out, threads=2):
    torch.set_num_threads(threads)
    DialogueEngine = load_dialogue(dialogue_root)
    terms = domain_terms(dialogue_root)
    started = time.perf_counter()
    asr = WenetRecognizer(s1)
    load_ms = round((time.perf_counter() - started) * 1000, 2)
    sessions = read_manifest(manifest)
    decoder = "ctc_prefix" if mode in ("baseline", "rerank") else mode
    count = 0
    with out.open("w", encoding="utf-8", newline="\n") as sink:
        for turns in sessions:
            engine = DialogueEngine()
            for row in turns:
                wav = (manifest.parent / row["wav"]).resolve()
                digest = hashlib.sha256(wav.read_bytes()).hexdigest()
                if row.get("sha256", digest) != digest:
                    raise ValueError(f"WAV hash mismatch: {wav}")
                sid = row["session_id"]
                kwargs = {"decoder": decoder, "beam": beam}
                if mode == "rerank":
                    probe, checklist = make_probe(engine, sid)
                    kwargs.update(probe=probe, domain_terms=terms, checklist_before=checklist)
                event = asr.recognize_wav(wav, row["turn_id"], **kwargs)
                request = {"turn_id": row["turn_id"], "session_id": sid, "text": event["text"],
                           "status": event["status"] if event["status"] != "error" else "error"}
                reply = deliver(engine, request)
                rerank = event.get("rerank")
                record = {
                    "session_id": sid, "turn_index": row["turn_index"], "turn_id": row["turn_id"],
                    "wav": row["wav"], "sha256": digest,
                    "sha256_ok": None if "sha256" not in row else row["sha256"] == digest,
                    "mode": mode, "decoder": decoder, "beam": beam if decoder == "ctc_prefix" else None,
                    "asr_status": event["status"], "raw_text": event.get("raw_text", event["text"]),
                    "candidates": event.get("candidates"),
                    "selected_index": rerank["index"] if rerank else (0 if decoder == "ctc_prefix" else None),
                    "selected_text": event["text"],
                    "reason": rerank["reason"] if rerank else ("baseline_top1" if decoder == "ctc_prefix" else decoder),
                    "rerank_checks": rerank["checks"] if rerank else None,
                    "d": {key: reply.get(key) for key in DECISION_KEYS},
                    "asr_ms": event["asr_ms"], "rerank_ms": event.get("rerank_ms", 0.0),
                    "dialogue_ms": reply.get("dialogue_ms"), "model_load_ms": load_ms,
                }
                if event["status"] == "error":
                    record["error"] = event.get("error")
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dialogue-root", required=True, type=Path, help="含 dialogue/ 与 data/faq/ 的 D 版本目录")
    parser.add_argument("--s1", type=Path, default=DEFAULT_S1, help="课程 wenet_expri/examples/s1 目录")
    parser.add_argument("--beam", type=int, default=DEFAULT_BEAM, help="CTC 前缀搜索宽度")
    parser.add_argument("--mode", choices=MODES, default="baseline")
    parser.add_argument("--out", required=True, type=Path, help="逐轮 JSONL 输出路径")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.beam < 1 or args.threads < 1:
        parser.error("--beam 和 --threads 必须大于零")
    n = run(args.manifest.resolve(), args.dialogue_root.resolve(), args.s1.resolve(), args.beam, args.mode,
            args.out, args.threads)
    print(f"wrote {n} turns to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
