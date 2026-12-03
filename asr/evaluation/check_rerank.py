"""Text-only checks of the asr.rerank guard rules against a fixed D version (no audio, no model).

Candidate lists are hand-written to exercise each guard; scores are made up and only
their gaps matter.  Exit code 1 if any check fails.
"""

import argparse
import sys
from pathlib import Path

from asr.evaluation.run_manifest import domain_terms, load_dialogue, make_probe
from asr.rerank import rerank

CASES = [
    # (name, checklist before or None, candidates [(text, score)], expected reason, expected index)
    ("create_swap", None, [("当我准备出门清单", -0.5), ("帮我准备出门清单", -2.0)], "kept:no_lexical_evidence", 0),
    ("gap_too_large", None, [("当我准备出门清单", -0.5), ("帮我准备出门清单", -4.0)], "kept:gap_too_large", 0),
    ("top1_ok_kept", None, [("月球上有海吗", -0.5), ("帮我准备出门清单", -0.6)], None, 0),
    ("negation_changed", [], [("别加上水杯", -0.5), ("请加上水杯", -0.8)], "kept:negation_changed", 0),
    ("question_to_action", [], [("把水杯也加上吗", -0.5), ("把水杯也加上", -0.8)], "kept:question_to_action", 0),
    ("faq_needs_domain_term", None, [("想带到盲犬坐火车需要什么证件", -0.5), ("想带导盲犬坐火车需要什么证件", -2.0)], "probe_accepts_candidate", 1),
    ("ambiguous", ["水杯"], [("把水杯也架上", -0.5), ("把水杯换成雨伞", -0.9), ("把水杯换成鱼伞", -1.0)], None, 0),
    ("active_item_homophone", ["水杯"], [("把睡杯换成雨伞", -0.5), ("把水杯换成雨伞", -0.8)], "probe_accepts_candidate", 1),
    ("uncovered", None, [("当我准备明天", -0.5), ("帮我准备明天", -1.0)], "uncovered", 0),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.dialogue_root.resolve()
    DialogueEngine = load_dialogue(root)
    terms = domain_terms(root)
    failed = 0
    for name, checklist, cands, reason, index in CASES:
        engine = DialogueEngine()
        if checklist is not None:
            engine.handle_turn("s", "帮我准备出门清单")
            for item in checklist:
                engine.handle_turn("s", f"添加{item}")
        probe, before = make_probe(engine, "s")
        out = rerank([{"text": t, "score": s} for t, s in cands], probe, domain_terms=terms, checklist_before=before)
        ok = out["index"] == index and (reason is None or out["reason"] == reason)
        if name == "ambiguous":
            ok = ok and out["reason"] in ("ambiguous", "kept:too_many_edits")
        if name == "top1_ok_kept":
            ok = ok and out["reason"] in ("top1_accepted", "uncovered", "kept:gap_too_large",
                                          "kept:too_many_edits", "kept:no_lexical_evidence")
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: index={out['index']} reason={out['reason']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
