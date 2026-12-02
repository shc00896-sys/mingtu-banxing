"""Headless SSH collection and scoring of actual microphone recordings."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from asr.evaluation.collection import Collection
from asr.pi.deploy import BASE, target_info
from asr.pi.live import new_run, save_json
from asr.pi.metrics import command_results, full_streams
from asr.pi.microphone import backend_name, capture

CALLS = ("小途小途", "小途，小途", "小途小途", "小途小途")
MENTIONS = (
    "他说的唤醒词是小途小途",
    "不用小途小途",
    "请说小途小途",
    "小途小途怎么用",
    "我刚才听见了小途小途这几个字",
    "小途小途是这个助手的名字",
)


def wake_prompts(prefix):
    cases = [("call", s, 5) for s in CALLS] + [("mention", s, 7) for s in MENTIONS]
    cases.extend(
        [
            ("room", "保持安静，保留房间本底声", 8),
            ("empty", "只说小途小途，然后保持安静", 10),
            ("timeout", "说小途小途，停约一秒，然后连续说话至少十秒，中途不要停顿", 18),
        ]
    )
    return [
        dict(
            turn_id=f"{prefix}-w{n:02}",
            session_id=f"{prefix}-w{n:02}",
            turn_index=1,
            kind=kind,
            text=text,
            seconds=seconds,
        )
        for n, (kind, text, seconds) in enumerate(cases, 1)
    ]


class BoardCollection(Collection):
    def __init__(self, root, speaker, split, scene, part, dialogue, source="human"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", speaker):
            raise ValueError("人员代号限英文、数字、下划线或短横线")
        # A participant stays in one split across all parts/rooms under the collection root.
        identity = root / speaker
        identity.mkdir(mode=0o700, parents=True, exist_ok=True)
        enrollment = identity / "participant.json"
        try:
            with enrollment.open("x", encoding="utf8") as f:
                json.dump(dict(split=split, source=source), f)
        except FileExistsError:
            pass
        if json.loads(enrollment.read_text("utf8")) != dict(split=split, source=source):
            raise ValueError("请沿用此人的原始开发／测试分组")
        self.part = part
        self.source = source
        super().__init__(root / part, speaker, split, scene, dialogue, source=source)
        if len(self.rows) == 37:
            if self.frozen or any(r.get("status") for r in self.rows):
                raise ValueError("已有非空的旧采集清单；请选择独立的上板采集目录")
            if part == "wake":
                self.rows = wake_prompts(speaker + "-" + scene)
            else:
                self.rows = [
                    r
                    for r in self.rows
                    if bool(r.get("expected_decision")) == (part == "demo")
                ]
            self.save()

    def protocol(self):
        from asr.pi.deploy import digest

        p = super().protocol()
        for rel in (
            "asr/wake_config_trained.json",
            "asr/models/xiaotu_wake.json",
            "asr/wake_head.py",
            "asr/wake_stream.py",
            "asr/endpoint.py",
            "asr/evaluation/commands.txt",
            "asr/pi/microphone.py",
            "asr/pi/metrics.py",
            "asr/pi/record.py",
        ):
            p[rel] = digest(BASE / rel)
        return p

    def score(self):
        self.freeze()
        if (
            self.split == "test"
            and json.loads((self.root / "test_protocol.json").read_text("utf8"))
            != self.protocol()
        ):
            raise ValueError("测试协议已变化，请恢复采集时的版本")
        out = new_run(self.folder / "reports", "score")
        if self.part == "commands":
            from asr.evaluation.compare_commands import run

            suite = run(
                self.folder / "manifest.jsonl",
                self.folder / "labels.jsonl",
                self.dialogue,
                out,
            )
            results = dict(
                command_results(out),
                planned=len(self.rows),
                model_load_ms=suite["model_load_ms"],
            )
        else:
            results = full_streams(
                self.rows, self.folder, self.dialogue, out, self.source
            )
        save_json(
            out / "board-report.json",
            dict(
                results,
                part=self.part,
                source=self.source,
                host=target_info(),
                split=self.split,
                condition=self.folder.name,
                frozen_manifest=str(self.folder / "frozen.json"),
            ),
        )
        print(out / "board-report.json", flush=True)
        return out


def record(store, backend, device, notes=""):
    print(
        f"批次 {store.folder}；已处理 {sum(bool(r.get('status')) for r in store.rows)}/{len(store.rows)}",
        flush=True,
    )
    for i, row in enumerate(store.rows):
        if row.get("status"):
            continue
        seconds = row.get("seconds", 14 if store.part == "demo" else 7)
        hint = "先说小途小途，停约 1.5 秒，再说：" if store.part == "demo" else ""
        while True:
            print(
                f"\n{i + 1}/{len(store.rows)}  {hint}{row['text']}  （{seconds} 秒）",
                flush=True,
            )
            key = input("回车开始，s 跳过，q 保存已有进度并退出 > ").strip().lower()
            if key == "q":
                return False
            if key == "s":
                store.skip(i)
                break
            if key:
                continue
            started = datetime.now(timezone.utc).isoformat()
            with capture(backend, device, seconds) as frames:
                print("开始，留半秒环境声再说。", flush=True)
                pcm = b"".join(frames)
            key = (
                input("已停止。念词和设备正常请回车保留，r 重录，q 退出 > ")
                .strip()
                .lower()
            )
            if key == "q":
                return False
            if key:
                continue
            row["capture"] = {
                "backend": backend_name(backend),
                "device": device or "default",
                "started_utc": started,
                "duration_ms": len(pcm) / 32,
                "field_notes": notes,
            }
            store.accept(i, pcm)
            break
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("wake", "commands", "demo"))
    p.add_argument("--speaker", required=True)
    p.add_argument("--scene", choices=("quiet", "noise"), required=True)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--out", type=Path, default=Path.home() / "mingtu-b-human")
    p.add_argument("--dialogue-root", type=Path, default=BASE / "formal-d")
    p.add_argument("--backend", choices=("auto", "alsa", "portaudio"), default="auto")
    p.add_argument("--device")
    p.add_argument("--notes", default="", help="可选，记录实际设备、麦距和环境声来源")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    store = BoardCollection(
        args.out,
        args.speaker,
        args.split,
        args.scene,
        args.part,
        args.dialogue_root.resolve(),
    )
    if (
        store.frozen
        or args.score_only
        or record(store, args.backend, args.device, args.notes)
    ):
        store.score()


if __name__ == "__main__":
    if os.name == "posix":
        os.umask(0o077)
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("本次输入已结束，已保留的录音可续录")
