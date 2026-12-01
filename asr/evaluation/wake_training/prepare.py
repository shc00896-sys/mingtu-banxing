"""Freeze speech sources, partitions and perturbations before fitting."""

from pathlib import Path
from itertools import product
import json

ROOT = Path(__file__).resolve().parent
POS = ["小途小途", "小途，小途"]
TRAIN = [
    "小兔小兔",
    "小途",
    "小土豆",
    "小兔你好",
    "不用小途小途",
    "小途小途怎么用",
    "小王小王",
    "打开清单",
    "你好小途",
    "兔兔",
    "小陈小陈",
    "请把水杯加入清单",
    "今天星期几",
    "小图书馆",
]
VAL = [
    "小兔小兔",
    "小途",
    "不用小途小途",
    "小途小途怎么用",
    "小途助手",
    "小土小土",
    "查询天气",
    "小朱小朱",
    "小途今天不出门",
    "给小途打电话",
]
TEST = [
    "小兔小兔",
    "小途",
    "不用小途小途",
    "小途小途怎么用",
    "小土豆",
    "小猪小猪",
    "请说小途小途",
    "我听见小途小途了",
    "小路小路",
    "小途你好呀",
    "关闭清单",
    "打开导航",
    "把钥匙加进清单",
    "图书馆在哪里",
    "几点了",
    "小王你好",
    "小兔子",
    "你好你好",
    "请再说一遍小途小途",
    "小福小福",
    "小吴小吴",
    "不要唤醒小途",
    "帮我查询公交车",
]


def main():
    voices = {
        "train": (["Huihui"], [-3, -2, 0, 2, 3], TRAIN),
        "validation": (["Huihui"], [-1, 1], VAL),
        "test": (["Yaoyao"], [-3, 3, 4], TEST),
    }
    rows = []
    clips = {}
    for split, (speakers, rates, neg) in voices.items():
        for voice, rate, text in product(speakers, rates, POS + neg):
            ci = f"{voice}_{rate}_{text}"
            key = clips.setdefault(
                ci, dict(id=f"s{len(clips):04}", voice=voice, rate=rate, text=text)
            )["id"]
            cond = ["clean", "white20", "white10", "hum15"]
            if split == "test":
                cond += ["pink10"]
            if split == "train" and text in POS:
                cond += ["pink10", "white5", "white15"]
            for noise in cond:
                rows.append(
                    dict(
                        split=split,
                        voice=voice,
                        rate=rate,
                        text=text,
                        label=int(text in POS),
                        clip=key,
                        noise=noise,
                        seed=981203 + len(rows),
                    )
                )
        for i in range(12):
            rows.append(
                dict(
                    split=split,
                    voice="none",
                    rate=0,
                    text="",
                    label=0,
                    clip=None,
                    noise=["pure_white", "pure_hum", "silence"][i % 3],
                    seed=981203 + len(rows),
                )
            )
    for i, row in enumerate(rows):
        row["id"] = f"{row['split']}_{i:04}"
    for name, data in [("sources", list(clips.values())), ("manifest", rows)]:
        (ROOT / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1), "utf8"
        )


if __name__ == "__main__":
    main()
