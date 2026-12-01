"""Re-rank CTC prefix-search candidates with small, checkable rules.

The scores come from WeNet ``_ctc_prefix_beam_search``: the natural-log sum of
CTC path probabilities that survive pruning, ``log(p_blank_end + p_nonblank_end)``.
They are not normalised over all transcripts, so a score gap is a log ratio of
two pruned path masses, not a probability.

Rules (each one can fail and is reported):

1. The acoustic first choice is kept whenever the probe accepts it
   (``status == "ok"``).  Without a probe nothing is re-ranked.
2. Otherwise a lower candidate may replace it only if all hold:
   * its score is within ``max_gap`` of the first choice;
   * it differs from the first choice by at most ``max_edits`` characters;
   * it does not add or drop a negation word;
   * if the first choice reads as a question, the candidate must not change
     the checklist (no create/add/replace/remove/end);
   * the probe accepts it and every changed character is a homophone
     covered by a domain term or an item in the current checklist.
3. If eligible candidates lead to different probe outcomes, the first choice is
   kept and the turn is marked ``ambiguous`` so the dialogue side can clarify.
4. If no candidate is accepted by the probe the turn is marked ``uncovered``.

The probe is supplied by the caller.  It must look only at the state the
dialogue manager had before this turn (e.g. a throw-away copy of the current
session) and must not see reference text or later turns.
"""

from functools import lru_cache
import re

NEGATION = re.compile(r"不用|不要|别|不|没|未|取消")
QUESTION = re.compile(r"吗|呢|怎么|怎样|什么|哪|为什么|能不能|是不是|要不要|可不可以|多少|几")
DEFAULT_MAX_GAP = 3.0
DEFAULT_MAX_EDITS = 2


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def _negations(text):
    return sorted(NEGATION.findall(text))


def _outcome(decision):
    return (decision.get("route"), decision.get("action"),
            tuple(decision["checklist"]) if decision.get("checklist") is not None else None,
            decision.get("reply_text"))


def _changes_checklist(before, decision):
    return decision.get("route") == "task" and decision.get("checklist") != before


@lru_cache(maxsize=4096)
def _pronunciation(char):
    from pypinyin import lazy_pinyin
    return tuple(lazy_pinyin(char))


def lexical_evidence(raw, candidate, vocabulary):
    """All changed characters must be homophones inside a newly supported term."""
    if len(raw) != len(candidate):
        return []
    changed = {i for i, pair in enumerate(zip(raw, candidate)) if pair[0] != pair[1]}
    if not changed or any(_pronunciation(raw[i]) != _pronunciation(candidate[i]) for i in changed):
        return []
    covered = set()
    gained = []
    for term in sorted(set(vocabulary)):
        if len(term) < 2:
            continue
        for match in re.finditer(re.escape(term), candidate):
            positions = changed.intersection(range(*match.span()))
            if positions:
                gained.append(term)
                covered.update(positions)
    return gained if covered == changed else []


def rerank(candidates, probe=None, *, max_gap=DEFAULT_MAX_GAP, max_edits=DEFAULT_MAX_EDITS,
           domain_terms=(), checklist_before=None, use_context_terms=True):
    """Choose one candidate.

    candidates: list of {"text", "score"} in decoder order (index 0 = acoustic first choice).
    probe: callable(text) -> dialogue decision dict, evaluated on a copy of the current state.
    Returns {"index", "reason", "checks"}; ``checks`` lists the per-candidate rule results.
    """
    if not candidates:
        return {"index": None, "reason": "no_candidates", "checks": []}
    if probe is None:
        return {"index": 0, "reason": "no_probe", "checks": []}
    top = candidates[0]
    top_decision = probe(top["text"])
    checks = [{"index": 0, "probe_status": top_decision.get("status"), "probe_route": top_decision.get("route"),
               "probe_action": top_decision.get("action")}]
    if top_decision.get("status") == "ok":
        return {"index": 0, "reason": "top1_accepted", "checks": checks}

    top_negations = _negations(top["text"])
    top_question = bool(QUESTION.search(top["text"]))
    vocabulary = tuple(domain_terms) + (tuple(checklist_before or ()) if use_context_terms else ())
    eligible, accepted_any, blocked = [], False, []
    for index, cand in enumerate(candidates[1:], 1):
        decision = probe(cand["text"])
        check = {"index": index, "gap": round(top["score"] - cand["score"], 4),
                 "edits": edit_distance(top["text"], cand["text"]),
                 "probe_status": decision.get("status"), "probe_route": decision.get("route"),
                 "probe_action": decision.get("action")}
        checks.append(check)
        if decision.get("status") != "ok":
            continue
        accepted_any = True
        if check["gap"] > max_gap:
            check["blocked"] = "gap_too_large"
        elif check["edits"] > max_edits:
            check["blocked"] = "too_many_edits"
        elif _negations(cand["text"]) != top_negations:
            check["blocked"] = "negation_changed"
        elif top_question and _changes_checklist(checklist_before, decision):
            check["blocked"] = "question_to_action"
        elif not (evidence := lexical_evidence(top["text"], cand["text"], vocabulary)):
            check["blocked"] = "no_lexical_evidence"
        else:
            check["evidence"] = evidence
            eligible.append((index, _outcome(decision)))
            continue
        blocked.append(check["blocked"])
    if not eligible:
        if not accepted_any:
            return {"index": 0, "reason": "uncovered", "checks": checks}
        return {"index": 0, "reason": "kept:" + blocked[0], "checks": checks}
    if len({outcome for _, outcome in eligible}) > 1:
        return {"index": 0, "reason": "ambiguous", "checks": checks}
    return {"index": eligible[0][0], "reason": "probe_accepts_candidate", "checks": checks}
