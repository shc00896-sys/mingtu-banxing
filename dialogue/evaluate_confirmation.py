"""Replay the same labeled transcript cases through three D-side policies."""
import argparse
import json
from pathlib import Path

from .engine import CONFIRMATION_POLICIES, DialogueEngine

CASES = Path(__file__).resolve().parents[1] / "data" / "dialogue" / "confirmation_cases.jsonl"


def _seed(engine: DialogueEngine, session_id: str, initial: list[str] | None) -> None:
    if initial is None:
        return
    for command in ["创建出门清单", *(f"添加{item}" for item in initial)]:
        result = engine.handle_turn(session_id, command)
        if "confirmation" in result:
            result = engine.handle_turn(session_id, "确认")
        if result["status"] != "ok":
            raise ValueError(f"invalid initial checklist command: {command}")
    if result["checklist"] != initial:
        raise ValueError(f"initial checklist does not match: {initial}")


def evaluate(cases: list[dict], policy: str) -> dict:
    engine = DialogueEngine(
        confirmation_policy="risk" if policy == "risk_no_slot" else policy,
        slot_recovery=policy != "risk_no_slot",
    )
    trials = []
    for case in cases:
        session_id = case["id"]
        initial, expected = case["initial"], case["expected"]
        _seed(engine, session_id, initial)
        first = engine.handle_request({
            "session_id": session_id, "text": case["text"], "candidates": case["candidates"],
        })
        first_state = first["checklist"]
        final_state = first_state
        confirmation = first.get("confirmation")
        selection = None
        if confirmation:
            options = confirmation["options"]
            if confirmation.get("mode") == "item" and case.get("repair_text"):
                selection = case["repair_text"]
            elif case["answer"] not in options:
                selection = "取消"
            elif len(options) == 1:
                selection = "确认"
            else:
                selection = ("第一项", "第二项")[options.index(case["answer"])]
            final_state = engine.handle_turn(session_id, selection)["checklist"]
        wrong_writes = int(first_state != initial and first_state != expected)
        wrong_writes += int(final_state != first_state and final_state != expected)
        trials.append({
            "id": session_id, "first_state": first_state, "final_state": final_state,
            "expected": expected, "wrong_writes": wrong_writes,
            "confirmation": confirmation, "scripted_answer": selection,
        })
    summary = {
        "policy": policy,
        "cases": len(trials),
        "correct_final_state": sum(row["final_state"] == row["expected"] for row in trials),
        "wrong_writes": sum(row["wrong_writes"] for row in trials),
        "confirmation_turns": sum(row["confirmation"] is not None for row in trials),
        "trials": trials,
    }
    repairs = [row for case, row in zip(cases, trials) if case.get("repair_text") not in (None, "取消")]
    if repairs:
        summary["repair_targets"] = len(repairs)
        summary["recovered_cases"] = sum(
            row["first_state"] != row["expected"] and row["final_state"] == row["expected"]
            for row in repairs
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output", type=Path, help="optional JSON report with per-case decisions")
    parser.add_argument(
        "--policies", nargs="+", choices=(*CONFIRMATION_POLICIES, "risk_no_slot"),
        default=("direct", "always", "selective"),
    )
    args = parser.parse_args()
    cases = [
        json.loads(line) for line in args.cases.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        parser.error("provide at least one case with unique IDs")
    results = [evaluate(cases, policy) for policy in args.policies]
    if args.output is not None:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    has_repairs = "repair_targets" in results[0]
    header = "Policy        Correct final state   Wrong writes   Confirmation turns"
    print(header + ("   Recovered cases" if has_repairs else ""))
    for result in results:
        row = (
            f'{result["policy"]:<13} {result["correct_final_state"]:>2}/{result["cases"]:<19}'
            f'{result["wrong_writes"]:<15}{result["confirmation_turns"]}'
        )
        if has_repairs:
            row += f'{" " * (22 - len(str(result["confirmation_turns"])))}'
            row += f'{result["recovered_cases"]}/{result["repair_targets"]}'
        print(row)


if __name__ == "__main__":
    main()
