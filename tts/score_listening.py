"""Score completed listening forms; empty forms never become a zero/100% result."""
import argparse
import csv
import json
import statistics
import sys
import unicodedata
from pathlib import Path

CONDITIONS = {"raw-normal", "optimized-normal", "optimized-slow"}


def score(responses: Path, answer_key: Path, *, blind_key: Path | None = None,
          participant_id: str | None = None) -> dict:
    with answer_key.open(encoding="utf-8-sig", newline="") as file:
        key = {row["case_id"]: row["targets"].split("|") for row in csv.DictReader(file)}
    with responses.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    clips = None
    study_id = None
    if blind_key is not None:
        with blind_key.open(encoding="utf-8-sig", newline="") as file:
            mapping = list(csv.DictReader(file))
        clips = {row["clip_id"]: row for row in mapping}
        if len(clips) != len(mapping):
            raise ValueError("duplicate clip identifiers in private key")
        studies = {row.get("study_id", "") for row in mapping}
        if len(studies) > 1:
            raise ValueError("private key mixes listening studies")
        study_id = next(iter(studies), "") or None
    seen = set()
    groups = {condition: [] for condition in CONDITIONS}
    for row in rows:
        if clips is not None:
            if row.get("clip_id") not in clips:
                raise ValueError("unknown listening clip identifier")
            if (row.get("study_id") or None) != study_id:
                raise ValueError("listening study_id differs from private key; do not mix packets")
        heard_text = (row.get("heard_items") or "").strip()
        clarity_text = (row.get("clarity_1_to_5") or "").strip()
        if not heard_text and not clarity_text:
            continue
        participant = (row.get("participant_id") or participant_id or "").strip()
        if clips is not None:
            clip = clips[row["clip_id"]]
            condition, case_id = clip["condition"], clip["case_id"]
        else:
            condition, case_id = row["condition"], row["case_id"]
        identity = (participant, condition, case_id)
        if not participant or condition not in CONDITIONS or case_id not in key or identity in seen:
            raise ValueError(f"invalid or duplicate listening response: {identity}")
        seen.add(identity)
        clarity = int(clarity_text)
        if not 1 <= clarity <= 5:
            raise ValueError("clarity must be between 1 and 5")
        heard = {unicodedata.normalize("NFKC", x).replace(" ", "").strip()
                 for x in heard_text.split("|")}
        targets = key[case_id]
        groups[condition].append({"participant": participant,
                                  "hits": sum(x in heard for x in targets),
                                  "total": len(targets), "clarity": clarity})
    results = {}
    for condition, group in sorted(groups.items()):
        results[condition] = {
            "response_count": len(group),
            "participant_count": len({x["participant"] for x in group}),
            "target_hits": sum(x["hits"] for x in group),
            "target_count": sum(x["total"] for x in group),
            "recall_accuracy": sum(x["hits"] for x in group) / sum(x["total"] for x in group) if group else None,
            "mean_clarity": statistics.mean(x["clarity"] for x in group) if group else None,
        }
    return {"status": "scored" if seen else "not_measured",
            "study_id": study_id,
            "participant_count": len({x[0] for x in seen}), "response_count": len(seen),
            "conditions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--answer-key", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blind-key", type=Path, help="examiner-only clip key for anonymous forms")
    parser.add_argument("--participant-id", help="anonymous ID when the form has no participant ID")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = score(args.responses, args.answer_key, blind_key=args.blind_key, participant_id=args.participant_id)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
