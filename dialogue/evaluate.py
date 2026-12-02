"""Compare FAQ retrieval with and without the domain dictionary."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .faq import DEFAULT_DICTIONARY, DEFAULT_FAQ, FaqIndex

DEFAULT_CASES = DEFAULT_FAQ.with_name("evaluation.csv")


def text_sha256(path: Path) -> str:
    """Ignore checkout-specific BOM and CRLF when hashing text inputs."""
    return hashlib.sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()


def evaluate(index: FaqIndex, cases: list[dict[str, str]]) -> dict:
    hits = rejected = 0
    details = []
    positive = sum(bool(case["expected_id"]) for case in cases)
    for case in cases:
        expected = case["expected_id"] or None
        entry, score = index.match(case["query"])
        actual = entry.id if entry else None
        details.append({"query": case["query"], "expected_id": expected,
                        "actual_id": actual, "score": round(score, 6), "correct": actual == expected})
        if expected is not None:
            hits += actual == expected
        else:
            rejected += actual is None
        if actual != expected:
            print(f"  {case['query']} | expected={expected} actual={actual} score={score:.4f}")
    negative = len(cases) - positive
    print(f"  Top-1: {hits}/{positive} ({hits / positive:.1%})")
    print(f"  Out-of-scope rejection: {rejected}/{negative} ({rejected / negative:.1%})")
    return {"top1_hits": hits, "positive_count": positive,
            "rejected": rejected, "negative_count": negative, "cases": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faq", type=Path, default=DEFAULT_FAQ)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY)
    parser.add_argument("--output", type=Path, help="save reproducible JSON results")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with args.cases.open(encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file))
    baseline = FaqIndex(args.faq, dictionary_path=None)
    entries = {entry.id for entry in baseline.entries}
    labels = {case["expected_id"] for case in cases}
    if "" not in labels or labels == {""}:
        parser.error("evaluation requires both FAQ and out-of-scope cases")
    if labels - entries - {""}:
        parser.error(f"unknown FAQ IDs: {sorted(labels - entries - {''})}")
    print("TF-IDF baseline")
    baseline_result = evaluate(baseline, cases)
    print("TF-IDF with domain dictionary")
    dictionary_result = evaluate(FaqIndex(args.faq, dictionary_path=args.dictionary), cases)
    if args.output is not None:
        inputs = {name: {"file": path.name, "sha256": text_sha256(path)}
                  for name, path in {"faq": args.faq, "cases": args.cases,
                                     "dictionary": args.dictionary}.items()}
        report = {
            "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "platform": platform.platform(),
            "scope": "人工文本开发集；非独立盲测、真实 ASR 或树莓派测量",
            "algorithm": "scope_filter_then_candidate_vocabulary_tf_idf_v2",
            "minimum_score": 0.27, "minimum_margin": 0.035,
            "hash_normalization": "UTF-8 without BOM; universal newlines normalized to LF",
            "implementation_sha256": text_sha256(Path(__file__).with_name("faq.py")),
            "inputs": inputs, "baseline": baseline_result, "with_dictionary": dictionary_result,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
