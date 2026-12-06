"""Write deterministic authored text stimuli; no human measurements or labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tts.text import normalize


def build():
    rows = []
    item_sets = {
        "train": ["钥匙", "水杯", "雨伞", "手机", "纸巾", "公交卡"],
        "validation": ["口罩", "耳机", "钱包", "充电器", "手杖", "保温杯"],
        "test": ["学生证", "药盒", "门卡", "折叠伞", "手帕", "电源线"],
    }
    templates = {
        "train": [
            ("short", "请带上{a}。"), ("short", "出门前请检查{a}和{b}。"), ("short", "已为你找到{a}。"),
            ("phone", "联系电话是{phone}。"), ("phone", "需要帮助时请拨打电话{phone}。"), ("phone", "一 三 八，零 零 一 三，八 零 零 {digit}。"),
            ("checklist", "清单里有{a}、{b}、{c}。"), ("checklist", "已添加{a}、{b}、{c}和{d}。"), ("checklist", "请检查{a}、{b}、{c}、{d}、{e}。"),
            ("steps", "1. 打开设置；2. 找到{a}；3. 确认后返回。"), ("steps", "第一步，检查{a}。第二步，带上{b}。"), ("steps", "先取出{a}，再检查{b}，最后确认{c}。"),
            ("confirmation", "已把{a}换成{b}。"), ("confirmation", "尚未删除{a}，请先确认。"), ("service", "此项服务需要提前预约。请带上{a}和{b}。"),
        ],
        "validation": [
            ("short", "请确认已经准备好{a}。"), ("phone", "预约联系号码是{phone}。"),
            ("checklist", "本次需要准备{a}、{b}、{c}、{d}。"),
            ("steps", "第一步，拿出{a}；第二步，确认{b}；第三步，收好{c}。"),
            ("confirmation", "确认要用{b}替换原来的{a}吗？"),
        ],
        "test": [
            ("short", "请核对随身携带的{a}与{b}。"), ("phone", "服务窗口留下的电话号码为{phone}。"),
            ("checklist", "已核对的随身物品包括{a}、{b}、{c}以及{d}。"),
            ("steps", "第一步，找出{a}。第二步，检查{b}是否齐全。第三步，将{c}放入包中。"),
            ("service", "该服务并非随到随办，需要先预约，并准备{a}。"),
        ],
    }
    for split, group in templates.items():
        items = item_sets[split]
        for ti, (task, template) in enumerate(group):
            for j in range(6):
                values = {key: items[(j + k) % len(items)] for k, key in enumerate("abcde")}
                values.update(phone=str({"train": 138, "validation": 139, "test": 137}[split]) + f"{31415926 + j * 7123:08d}", digit=str(j))
                raw = template.format(**values)
                rows.append({"id": f"{split}-{ti:02}-{j}", "split": split, "family": f"{split}-template-{ti:02}",
                             "task_type": task, "raw_text": raw, "text": normalize(raw),
                             "source_type": "authored_template_text_not_human_recording"})
        for j, item in enumerate(items):
            rows.append({"id": f"{split}-fragment-{j}", "split": split, "family": f"{split}-fragment-lexicon",
                         "task_type": "fragment", "raw_text": item + "、", "text": item + "、",
                         "source_type": "authored_template_text_not_human_recording"})
        for j in range(4):
            digits = "".join("零一二三四五六七八九"[int(c)] for c in str(138 + j + {"train": 0, "validation": 10, "test": 20}[split]))
            rows.append({"id": f"{split}-digits-{j}", "split": split, "family": f"{split}-digit-fragments",
                         "task_type": "fragment", "raw_text": digits, "text": digits,
                         "source_type": "authored_template_text_not_human_recording"})
    assert len({r["text"] for r in rows}) == len(rows)
    assert len({r["id"] for r in rows}) == len(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "splits": {k: sum(r["split"] == k for r in rows) for k in ["train", "validation", "test"]},
                      "text_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))
