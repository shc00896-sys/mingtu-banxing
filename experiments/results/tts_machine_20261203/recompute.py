"""Recompute machine CER from the preserved raw outputs, without running ASR."""
import argparse
import hashlib
import importlib.metadata
import json
import unicodedata
from pathlib import Path

from opencc import OpenCC


def distance(left, right):
    previous = list(range(len(right) + 1))
    for i, x in enumerate(left, 1):
        row = [i]
        for j, y in enumerate(right, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def recompute(folder):
    a = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    b = json.loads((folder / "whisper-results.json").read_text(encoding="utf-8"))
    assert len(a["runs"]) == len(b["runs"]) == 15
    converter = OpenCC("t2s")

    def norm(value):
        value = converter.convert(unicodedata.normalize("NFKC", value).casefold())
        value = value.translate(str.maketrans("0123456789幺〇", "零一二三四五六七八九一零"))
        return "".join(c for c in value if unicodedata.category(c)[0] in {"L", "N"})

    lookup = {(x["case_id"], x["condition"]): x for x in b["runs"]}
    assert len(lookup) == 15
    rows = []
    for x in a["runs"]:
        y = lookup[x["case_id"], x["condition"]]
        assert x["original_audio_sha256"] == y["original_audio_sha256"]
        assert x["derived_audio_sha256"] == y["derived_audio_sha256"]
        reference = norm(x["reference_text"])
        assert reference
        first, second = norm(x["recognized_text"]), norm(y["recognized_text"])
        rows.append({"case_id": x["case_id"], "condition": x["condition"], "reference_length": len(reference),
                     "normalized_reference": reference, "normalized_wenet": first, "normalized_whisper": second,
                     "wenet_edit_distance": distance(reference, first), "whisper_edit_distance": distance(reference, second),
                     "original_audio_sha256": x["original_audio_sha256"]})
    groups = []
    for condition in ["raw-normal", "optimized-normal", "optimized-slow"]:
        group = [x for x in rows if x["condition"] == condition]
        total = sum(x["reference_length"] for x in group)
        assert len(group) == 5 and total > 0
        groups.append({"condition": condition, "clips": len(group), "reference_characters": total,
                       "wenet_cer": sum(x["wenet_edit_distance"] for x in group) / total,
                       "whisper_cer": sum(x["whisper_edit_distance"] for x in group) / total})
    return {"assessment_type": "machine_asr_crosscheck", "human_participants": 0, "human_clarity_scores": None,
            "reference_or_keyword_hints_to_asr": False, "raw_transcripts_manually_corrected": False,
            "analysis_normalization": "NFKC + casefold + OpenCC t2s + remove punctuation/space + digit spelling normalization; no homophone correction",
            "opencc_package": importlib.metadata.version("opencc-python-reimplemented"),
            "analysis_scope": "exploratory text match between ASR outputs and requested spoken text; not a human intelligibility score",
            "source_json_sha256": {n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
                                   for n in ["results.json", "whisper-results.json"]},
            "conditions": groups, "runs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    actual = recompute(args.source)
    expected = json.loads((args.source / "comparison.json").read_text(encoding="utf-8"))
    assert actual == expected, "Recomputed statistics differ from archived comparison.json"
    print(json.dumps({"status": "ok", "conditions": actual["conditions"]}, ensure_ascii=False, indent=2))
