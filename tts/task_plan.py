"""Conserve reply text while allocating task-unit prosody under a predicted budget."""
import hashlib
import json
import math
import re

from .duration import DurationPredictor
from .text import normalize

TASKS = {"general", "phone", "checklist", "steps", "confirmation", "service", "time"}
CRITICAL_KINDS = {"phone_group", "item", "step", "old_value", "new_value", "condition", "action", "status"}


def _speakable(text):
    return bool(re.search(r"[\u3400-\u9fffA-Za-z0-9]", text))


def task_units(text, task_type=None, supplied=None):
    from .keyword import has_time, spoken_time, time_pieces
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError("task text must contain 1 to 4000 characters")
    canonical = normalize(text)
    if not _speakable(canonical):
        raise ValueError("task text contains no speakable content")
    if task_type is None:
        task_type = ("phone" if re.search("电话|热线|号码", canonical) else
                     "steps" if re.search("第[一二三四五六七八九十百0-9]+步", canonical) else
                     "confirmation" if re.search("换成|改成|替换为", canonical) else
                     "checklist" if "清单" in canonical and "、" in canonical else
                     "time" if has_time(canonical) else "service")
    if task_type not in TASKS:
        raise ValueError("unsupported task_type")
    if task_type == 'time':
        canonical = spoken_time(canonical)
    pieces = []

    def add(value, kind="context", critical=False, unit_id=None):
        if not value:
            return
        if not _speakable(value) and pieces:
            pieces[-1]["text"] += value
        else:
            pieces.append({"unit_id": unit_id or f"unit-{len(pieces)+1}", "text": value,
                           "kind": kind, "critical": critical})

    if supplied is not None:
        if not isinstance(supplied, list) or not 1 <= len(supplied) <= 64:
            raise ValueError("units must be a list of 1 to 64 objects")
        for u in supplied:
            if not isinstance(u, dict) or not isinstance(u.get("text"), str) or not u["text"] or not isinstance(u.get("critical", False), bool):
                raise ValueError("invalid unit text or critical flag")
            ident, kind = u.get("unit_id"), u.get("kind", "context")
            if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ident) or not isinstance(kind, str) or len(kind) > 32:
                raise ValueError("unit_id and kind must be bounded strings")
            if not _speakable(u["text"]):
                raise ValueError("supplied units must be speakable")
            pieces.append({"unit_id": ident, "text": u["text"], "kind": kind, "critical": u.get("critical", False)})
    elif task_type == 'time':
        pieces = time_pieces(canonical)
    elif task_type == "phone":
        last, number = 0, 0
        for match in re.finditer(r"[零一二三四五六七八九幺〇0-9]{3,}", canonical):
            add(canonical[last:match.start()])
            digits = match.group()
            sizes = [3, 4, 4] if len(digits) == 11 else [4, 4] if len(digits) == 8 else [len(digits)]
            offset = 0
            for size in sizes:
                number += 1
                add(digits[offset:offset+size], "phone_group", True, f"number-{number}")
                offset += size
            last = match.end()
        add(canonical[last:])
    elif task_type == "checklist":
        prefix = re.match(r".*?(?:清单里有|清单中有|清单包括|物品包括|需要准备|已添加)", canonical)
        offset = prefix.end() if prefix else 0
        add(canonical[:offset], unit_id="intro")
        for i, match in enumerate(re.finditer(r"[^、，,。；;！？!?]+[、，,。；;！？!?]*", canonical[offset:]), 1):
            add(match.group(), "item", True, f"item-{i}")
    elif task_type == "steps":
        markers = list(re.finditer(r"第[一二三四五六七八九十百0-9]+步", canonical))
        if markers:
            add(canonical[:markers[0].start()], unit_id="intro")
            for i, marker in enumerate(markers):
                end = markers[i+1].start() if i + 1 < len(markers) else len(canonical)
                add(canonical[marker.start():end], "step", True, f"step-{i+1}")
        else:
            for i, match in enumerate(re.finditer(r"[^。；;！？!?]+[。；;！？!?]*", canonical), 1):
                add(match.group(), "step", True, f"step-{i}")
    elif task_type == "confirmation":
        match = re.fullmatch(r"(.*?(?:把|将))(.+?)(换成|改成|替换为)(.+?)([。！？!?]*)", canonical)
        if match:
            add(match[1], "status", bool(re.search("未|不|确认", match[1])), "status")
            add(match[2], "old_value", True, "old-value")
            add(match[3], "action", True, "action")
            add(match[4] + match[5], "new_value", True, "new-value")
        else:
            add(canonical, "condition", True, "confirmation")
    else:
        for match in re.finditer(r"[^。；;！？!?]+[。；;！？!?]*", canonical):
            value = match.group()
            critical = bool(re.search("不能|不需要|无需|必须|需要|预约|仅限|尚未|不要|不得|未完成", value))
            add(value, "condition" if critical else "context", critical)
    if not pieces or "".join(x["text"] for x in pieces) != canonical:
        raise ValueError("units must cover normalized source text exactly and in order")
    if len(pieces) > 64 or len({x["unit_id"] for x in pieces}) != len(pieces):
        raise ValueError("units must have unique IDs and at most 64 items")
    if any(len(x["text"]) > 240 for x in pieces):
        raise ValueError("task unit exceeds 240 characters; provide smaller semantic units")
    offset = 0
    for u in pieces:
        u["start_char"], offset = offset, offset + len(u["text"])
        u["end_char"] = offset
    return canonical, task_type, pieces


def _pause(unit, last):
    if last:
        return 0
    return {"phone_group": 180, "item": 220, "step": 360,
            "old_value": 180, "new_value": 240, "condition": 360,
            "action": 120, "status": 180}.get(unit["kind"], 180)


def make_plan(text, *, task_type=None, units=None, policy="budget", budget_s=None,
              predictor=None, base_rate="normal"):
    from .keyword import KEYWORD_RATIO, KEYWORD_VERSION, keyword_units
    keyword = policy in {'keyword', 'keyword-no-stretch'}
    if policy not in {"budget", "semantic", "uniform-normal", "uniform-slow", 'keyword', 'keyword-no-stretch'}:
        raise ValueError("unsupported prosody policy")
    if base_rate not in {"normal", "slow"}:
        raise ValueError("base_rate must be normal or slow")
    if budget_s is not None and (isinstance(budget_s, bool) or not isinstance(budget_s, (int, float)) or not math.isfinite(budget_s) or not 0 < budget_s <= 120):
        raise ValueError("budget_s must be finite, positive and at most 120 seconds")
    canonical, kind, prepared = task_units(text, task_type, units)
    if keyword and units is None:
        prepared = keyword_units(prepared, kind)
    predictor = predictor or DurationPredictor()
    options = []
    for i, unit in enumerate(prepared):
        pause = _pause(unit, i == len(prepared) - 1)
        if policy == "uniform-slow" or base_rate == "slow":
            scales = [2.0]
        elif policy == 'keyword':
            scales = [KEYWORD_RATIO if unit['critical'] else 1.0]
        elif policy in {"semantic", "uniform-normal", 'keyword-no-stretch'}:
            scales = [1.0]
        else:
            scales = [1.0, 1.35, 2.0] if unit["critical"] else [1.0]
        candidates = []
        for scale in scales:
            predicted = predictor.predict(unit["text"], 1)*scale if keyword else predictor.predict(unit["text"], scale)
            upper = predictor.upper(unit["text"], 1)*scale if keyword else predictor.upper(unit["text"], scale)
            # Utility is an explicit design prior, not a learned intelligibility score.
            weight = 3 if unit["kind"] in {"phone_group", "old_value", "new_value", "condition"} else 2
            utility = weight * ({1.0: 0, 1.35: 1, 2.0: 1.12}[scale]) if unit["critical"] else 0
            candidates.append({**unit, "scale": scale, "pause_ms": pause, "predicted_duration_s": predicted,
                               "conservative_duration_s": upper, "utility": utility,
                               "cost_cs": math.ceil((upper + pause / 1000) * 100)})
        options.append(candidates)
    normal_total = sum(predictor.upper(u["text"], 1) + _pause(u, i == len(prepared)-1)/1000 for i, u in enumerate(prepared))
    budget = budget_s if budget_s is not None else min(120.0, normal_total * 1.4)
    limit = math.floor(budget * 100)
    # Sparse multiple-choice knapsack; dominated states are removed after each unit.
    states = {0: (0.0, [])}
    for candidates in options:
        expanded = {}
        for cost, (score, path) in states.items():
            for c in candidates:
                total = cost + c["cost_cs"]
                if total > limit:
                    continue
                value = score + c["utility"]
                if total not in expanded or value > expanded[total][0]:
                    expanded[total] = value, path + [c]
        states = {}
        best = -1.0
        for cost in sorted(expanded):
            if expanded[cost][0] > best + 1e-9:
                states[cost] = expanded[cost]
                best = expanded[cost][0]
        if not states:
            break
    feasible = bool(states)
    if feasible:
        _, (score, chosen) = max(states.items(), key=lambda p: (p[1][0], -p[0]))
    else:
        # Never drop words to force a budget. Return the full shortest legal plan.
        chosen = [min(cs, key=lambda c: c["cost_cs"]) for cs in options]
        score = sum(c["utility"] for c in chosen)
    for c in chosen:
        c.pop("cost_cs", None)
    result = {"schema": "task-speech-plan-v1", "policy": policy, "task_type": kind,
              "source_text": text, "normalized_text": canonical, "base_rate": base_rate,
              "units": chosen, "budget_s": budget, "budget_origin": "explicit" if budget_s is not None else "1.4_times_predicted_normal_with_pauses",
              "budget_feasible_on_prediction": feasible,
              "predicted_total_s": sum(c["predicted_duration_s"] + c["pause_ms"]/1000 for c in chosen),
              "conservative_total_s": sum(c["conservative_duration_s"] + c["pause_ms"]/1000 for c in chosen),
              "proxy_utility": score, "utility_is_heuristic": True,
              "human_comprehension_validated": False, **predictor.identity()}
    if keyword:
        result.update(render_method='wsola-v1', keyword_version=KEYWORD_VERSION,
                      keyword_ratio=KEYWORD_RATIO, duration_estimation='normal_native_prediction_times_stretch_ratio')
    result["plan_sha256"] = hashlib.sha256(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result
