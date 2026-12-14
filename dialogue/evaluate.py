"""Compare FAQ retrieval with and without the domain dictionary."""
import argparse
import csv
import sys
from pathlib import Path

from .faq import DEFAULT_DICTIONARY, DEFAULT_FAQ, FaqIndex

DEFAULT_CASES = DEFAULT_FAQ.with_name("evaluation.csv")


def evaluate(index: FaqIndex, cases: list[dict[str, str]]) -> None:
    hits = rejected = 0
    positive = sum(bool(case["expected_id"]) for case in cases)
    for case in cases:
        expected = case["expected_id"] or None
        entry, score = index.match(case["query"])
        actual = entry.id if entry else None
        if expected is not None:
            hits += actual == expected
        else:
            rejected += actual is None
        if actual != expected:
            print(f"  {case['query']} | expected={expected} actual={actual} score={score:.4f}")
    negative = len(cases) - positive
    print(f"  Top-1: {hits}/{positive} ({hits / positive:.1%})")
    print(f"  Out-of-scope rejection: {rejected}/{negative} ({rejected / negative:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faq", type=Path, default=DEFAULT_FAQ)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY)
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
    evaluate(baseline, cases)
    print("TF-IDF with domain dictionary")
    evaluate(FaqIndex(args.faq, dictionary_path=args.dictionary), cases)


if __name__ == "__main__":
    main()
