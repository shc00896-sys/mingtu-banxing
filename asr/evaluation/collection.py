"""Persistent, local recording sessions; no reference text in the inference manifest."""

import hashlib
import json
import os
import re
import wave
from pathlib import Path

from asr.evaluation.compare_commands import jsonl, write_rows

COMMANDS = Path(__file__).with_name("commands.txt")
GOLD = [
    dict(route="faq", faq_id="rail-guide-dog"),
    dict(route="task", checklist=[]),
    dict(route="task", checklist=["水杯"]),
    dict(route="task", checklist=["雨伞"]),
    dict(route="task", checklist=["雨伞"], reply_text="清单里有雨伞。"),
    dict(
        route="playback",
        action="repeat",
        speech_rate="slow",
        repeat_text="清单里有雨伞。",
    ),
    dict(route="task", checklist=None),
]


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf8")
    os.replace(tmp, path)


def prompts(dialogue, prefix):
    rows = []
    for n, text in enumerate(COMMANDS.read_text("utf-8-sig").splitlines(), 1):
        if text.strip():
            key = f"{prefix}-cmd{n:02}"
            rows.append(dict(turn_id=key, session_id=key, turn_index=1, text=text))
    demo = {r["turn_id"]: r for r in jsonl(dialogue / "dialogue/demo.jsonl")}
    for n, gold in enumerate(GOLD, 1):
        rows.append(
            dict(
                turn_id=f"{prefix}-demo{n}",
                session_id=prefix + "-demo",
                turn_index=n,
                text=demo[f"demo-{n}"]["text"],
                expected_decision=dict(status="ok", **gold),
            )
        )
    return rows


class Collection:
    def __init__(self, root, speaker, split, scene, dialogue, source="human"):
        if not re.fullmatch("[A-Za-z0-9_-]{1,48}", speaker):
            raise ValueError("人员代号请用英文、数字、下划线或短横线")
        if split not in ("dev", "test") or scene not in ("quiet", "noise"):
            raise ValueError("invalid split or condition")
        self.dialogue = dialogue
        self.root = root / speaker
        self.root.mkdir(parents=True, exist_ok=True)
        enrollment = self.root / "enrollment.json"
        if not enrollment.exists():
            with enrollment.open("x", encoding="utf8") as f:
                json.dump(dict(split=split, source=source), f)
        if json.loads(enrollment.read_text("utf8")) != dict(split=split, source=source):
            raise ValueError("此代号已有不同分组或来源；同一人须沿用同一分组")
        self.folder = self.root / scene
        self.folder.mkdir(exist_ok=True)
        self.progress = self.folder / "progress.json"
        if self.progress.exists():
            self.rows = json.loads(self.progress.read_text("utf8"))
        else:
            self.rows = prompts(dialogue, speaker + "-" + scene)
            self.save()
        self.frozen = (self.folder / "frozen.json").exists()
        self.split = split
        if split == "test":
            protocol = self.root / "test_protocol.json"
            current = self.protocol()
            if not protocol.exists():
                atomic(protocol, current)
            if json.loads(protocol.read_text("utf8")) != current:
                raise ValueError("此测试批次的模型、词表或程序已改变，请恢复登记版本")

    def protocol(self):
        from asr.recognize import DEFAULT_S1

        asr = Path(__file__).resolve().parents[1]
        files = {
            name: asr / name
            for name in (
                "recognize.py",
                "rerank.py",
                "dialogue_bridge.py",
                "evaluation/compare_commands.py",
                "evaluation/run_manifest.py",
                "evaluation/collection.py",
            )
        }
        files.update(
            {
                name: self.dialogue / name
                for name in (
                    "dialogue/engine.py",
                    "dialogue/faq.py",
                    "data/faq/QA.csv",
                    "data/faq/domain_terms.csv",
                )
            }
        )
        files.update(
            {
                name: DEFAULT_S1 / name
                for name in ("pkd/avg_20.pt", "pkd/train.yaml", "data/lang_char.txt")
            }
        )
        import yaml

        cmvn = yaml.safe_load((DEFAULT_S1 / "pkd/train.yaml").read_text("utf8"))[
            "cmvn_file"
        ]
        files[cmvn] = DEFAULT_S1 / cmvn
        return {name: checksum(path) for name, path in files.items()}

    def save(self):
        atomic(self.progress, self.rows)

    def check_open(self):
        if self.frozen:
            raise ValueError("本批录音已封存")

    def accept(self, i, pcm):
        self.check_open()
        if len(pcm) % 2 or len(pcm) < 3200:
            raise ValueError("需要至少 0.1 秒的 16 kHz 单声道 PCM16")
        if not any(pcm):
            raise ValueError("全零录音，请检查麦克风")
        row = self.rows[i]
        rev = row.get("revision", 0) + 1
        wav = self.folder / f"{i + 1:03d}-r{rev:02d}.wav"
        tmp = wav.with_suffix(".part")
        with wave.open(str(tmp), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(pcm)
        os.replace(tmp, wav)
        row.update(status="ok", wav=wav.name, revision=rev, sha256=checksum(wav))
        self.save()

    def skip(self, i):
        self.check_open()
        self.rows[i]["status"] = "skip"
        self.save()

    def freeze(self):
        if self.frozen:
            frozen = json.loads((self.folder / "frozen.json").read_text("utf8"))
            if any(
                checksum(self.folder / name) != digest
                for name, digest in frozen["files"].items()
            ):
                raise ValueError("封存文件校验失败")
            return
        if any(r.get("status") not in ("ok", "skip") for r in self.rows):
            raise ValueError("请先录完或跳过剩余句子")
        records = []
        for row in self.rows:
            if row["status"] == "ok":
                if checksum(self.folder / row["wav"]) != row["sha256"]:
                    raise ValueError("WAV 校验失败：" + row["wav"])
                records.append(
                    {
                        k: row[k]
                        for k in (
                            "turn_id",
                            "session_id",
                            "turn_index",
                            "wav",
                            "sha256",
                        )
                    }
                )
        if not records:
            raise ValueError("至少需要一条有效录音")
        write_rows(self.folder / "manifest.jsonl", records)
        write_rows(
            self.folder / "labels.jsonl",
            [
                {
                    k: r[k]
                    for k in ("turn_id", "session_id", "text", "expected_decision")
                    if k in r
                }
                for r in self.rows
            ],
        )
        names = ["manifest.jsonl", "labels.jsonl", "progress.json"] + [
            r["wav"] for r in records
        ]
        provenance = json.loads((self.root / "enrollment.json").read_text("utf8"))
        atomic(
            self.folder / "frozen.json",
            dict(
                **provenance,
                condition=self.folder.name,
                recorded=len(records),
                skipped=len(self.rows) - len(records),
                files={n: checksum(self.folder / n) for n in names},
            ),
        )
        self.frozen = True

    def evaluate(self):
        from asr.evaluation.compare_commands import run

        self.freeze()
        if (
            self.split == "test"
            and json.loads((self.root / "test_protocol.json").read_text("utf8"))
            != self.protocol()
        ):
            raise ValueError("独立测试参数已改变")
        return run(
            self.folder / "manifest.jsonl",
            self.folder / "labels.jsonl",
            self.dialogue,
            self.folder / "comparison",
        )
