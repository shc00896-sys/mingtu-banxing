"""Prepare anonymous clip filenames and unanswered forms; keep keys private."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

from .engine import inspect_wav


def build_packet(results: Path, output: Path, *, forms: int = 3, seed: int = 20261201) -> dict:
    if not isinstance(forms, int) or isinstance(forms, bool) or not 1 <= forms <= 50:
        raise ValueError("forms must be between 1 and 50; prepared forms are not measured participants")
    if output.exists() and any(output.iterdir()):
        raise ValueError("listening output must be a new or empty directory")
    source = results.resolve().parent
    report = json.loads(results.read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(results.read_bytes()).hexdigest()
    study_id = "tts-" + source_hash[:16]
    runs = report["runs"]
    if not runs or any(x.get("status") != "ok" for x in runs):
        raise ValueError("all source synthesis runs must be successful")
    seen = set()
    for run in runs:
        identity = (run["case_id"], run["condition"])
        if identity in seen or run["condition"] not in {"raw-normal", "optimized-normal", "optimized-slow"}:
            raise ValueError("source runs contain invalid or duplicate conditions")
        seen.add(identity)
        path = (source / run["audio"]).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError("source audio must stay within the evaluation directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["sha256"]:
            raise ValueError("source audio hash does not match its synthesis record")
        inspect_wav(path)
    public = output / "public"
    private = output / "private"
    (public / "clips").mkdir(parents=True)
    private.mkdir()
    order = list(runs)
    random.Random(seed).shuffle(order)
    records = []
    for number, run in enumerate(order, 1):
        clip_id = f"C{number:03}"
        shutil.copyfile(source / run["audio"], public / "clips" / (clip_id + ".wav"))
        records.append({"study_id": study_id, "clip_id": clip_id, "case_id": run["case_id"],
                        "condition": run["condition"], "sha256": run["sha256"]})
    with (private / "clip_key.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["study_id", "clip_id", "case_id", "condition", "sha256"])
        writer.writeheader()
        writer.writerows(records)
    shutil.copyfile(source / "answer_key.csv", private / "answer_key.csv")
    for number in range(1, forms + 1):
        form_order = list(records)
        random.Random(seed + number).shuffle(form_order)
        with (public / f"form-{number:02}.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["study_id", "participant_id", "clip_id", "heard_items", "clarity_1_to_5", "notes"])
            writer.writerows((study_id, "", row["clip_id"], "", "", "") for row in form_order)
    (public / "README.txt").write_text(
        f"听测说明\n材料编号：{study_id}。请使用本包内表格，不要混用其他批次。\n"
        "请选择分配的一份 form CSV，按行顺序播放 clips 目录中的同编号音频。\n"
        "使用匿名 participant_id；听完再填写，不提前看答案。\n"
        "heard_items 记录听到的关键物品或完整电话号码，用竖线分隔，如：帽子|车票。\n"
        "电话号码写完整阿拉伯数字；clarity_1_to_5 为 1（很不清晰）到 5（很清晰）。\n"
        "没听到目标项时可留空 heard_items，但仍填写清晰度。未听的行保持未填写。\n"
        "各人使用相同设备和音量。是否允许重听应由测试者提前统一约定。\n",
        encoding="utf-8")
    manifest = {"study_id": study_id, "prepared_forms": forms, "clips": len(records), "seed": seed,
                "actual_responses": 0, "actual_participants": 0,
                "scope": "unanswered listening materials; anonymous labels, randomized orders; not human results",
                "source_results_sha256": source_hash}
    (private / "preparation.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with zipfile.ZipFile(output / "public-listening.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(public.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(public).as_posix())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forms", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = build_packet(args.results, args.output, forms=args.forms, seed=args.seed)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
