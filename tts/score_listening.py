"""Score completed listening forms; empty forms never become a zero/100% result."""
import argparse
import csv
import json
import statistics
import sys
import unicodedata
from pathlib import Path

CONDITIONS = {"raw-normal", "optimized-normal", "optimized-slow"}


def score(responses: Path, answer_key: Path) -> dict:
    with answer_key.open(encoding="utf-8-sig", newline="") as file:
        key = {row["case_id"]: row["targets"].split("|") for row in csv.DictReader(file)}
    with responses.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    seen = set()
    groups = {condition: [] for condition in CONDITIONS}
    for row in rows:
        participant = row["participant_id"].strip()
        condition, case_id = row["condition"], row["case_id"]
        identity = (participant, condition, case_id)
        if not participant or condition not in CONDITIONS or case_id not in key or identity in seen:
            raise ValueError(f"invalid or duplicate listening response: {identity}")
        seen.add(identity)
        clarity = int(row["clarity_1_to_5"])
        if not 1 <= clarity <= 5:
            raise ValueError("clarity must be between 1 and 5")
        heard = {unicodedata.normalize("NFKC", x).replace(" ", "").strip()
                 for x in row["heard_items"].split("|")}
        targets = key[case_id]
        groups[condition].append({"participant": participant,
                                  "hits": sum(x in heard for x in targets),
                                  "total": len(targets), "clarity": clarity})
    results = {}
    for condition, group in sorted(groups.items()):
        results[condition] = {
            "response_count": len(group),
            "target_hits": sum(x["hits"] for x in group),
            "target_count": sum(x["total"] for x in group),
            "recall_accuracy": sum(x["hits"] for x in group) / sum(x["total"] for x in group) if group else None,
            "mean_clarity": statistics.mean(x["clarity"] for x in group) if group else None,
        }
    return {"status": "scored" if rows else "not_measured",
            "participant_count": len({x[0] for x in seen}), "response_count": len(rows),
            "conditions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--answer-key", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = score(args.responses, args.answer_key)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
