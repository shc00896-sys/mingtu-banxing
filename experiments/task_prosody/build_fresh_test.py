"""Freeze predictions for new task texts before any corresponding audio is generated."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tts.duration import DurationPredictor
from tts.text import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--corpus", type=Path, default=ROOT/'output/task-prosody-20261206/corpus.jsonl')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    model = DurationPredictor()
    old = {json.loads(x)["text"] for x in args.corpus.read_text(encoding='utf-8').splitlines() if x}
    items = ["身份证", "折叠手杖", "移动电源", "遮阳帽", "保温壶", "围巾", "湿纸巾", "门禁卡"]
    rows = []
    for task in ["phone", "checklist", "steps", "confirmation", "service"]:
        for j in range(6):
            a, b, c, d = [items[(j+k)%len(items)] for k in range(4)]
            if task == "phone":
                number = "186" + f"{27182818+j*6317:08d}"
                raw = f"本条测试的预约联系电话是{number}，请记下号码。"
                targets, ordered, question = [number], True, "请复述完整电话号码。"
            elif task == "checklist":
                raw = f"今天的出门清单里有{a}、{b}、{c}、{d}。"
                targets, ordered, question = [a,b,c,d], False, "请复述清单物品，用竖线分隔。"
            elif task == "steps":
                locations = ["读屏菜单", "语音选项", "辅助功能", "声音设置", "朗读设置", "快捷菜单"]
                raw = f"1. 打开{locations[j]}；2. 调整朗读音量；3. 保存后返回。"
                targets, ordered, question = ["打开"+locations[j], "调整朗读音量", "保存后返回"], True, "请按顺序复述三个操作。"
            elif task == "confirmation":
                raw = f"本轮准备将{a}换成{b}。"
                targets, ordered, question = [a,b], True, "请依次复述原物品和准备换入的物品。"
            else:
                services = ["甲窗口", "乙窗口", "丙窗口", "丁窗口", "戊窗口", "己窗口"]
                if j%2:
                    raw = f"本条模拟规定：{services[j]}无需提前预约，可以现场登记。请记住办理条件。"
                    targets = ["无需预约", "可以现场登记"]
                else:
                    raw = f"本条模拟规定：{services[j]}需要提前预约，不能现场直接登记。请记住办理条件。"
                    targets = ["需要预约", "不能现场登记"]
                ordered, question = False, "请复述是否需要预约及是否可以现场登记。"
            text = normalize(raw)
            assert text not in old
            rows.append({"id": f"Q{len(rows)+1:03}", "split": "fresh_test", "family": f"fresh-{task}",
                         "task_type": task, "raw_text": raw, "text": text, "targets": targets,
                         "ordered": ordered, "question": question,
                         "source_type": "authored_synthetic_task_text_not_human_recording",
                         "scenario_status": "experimental_text_not_real_service_policy",
                         "model_frozen_sha256": model.sha256})
    assert len(rows) == len({r["text"] for r in rows}) == 30
    corpus = args.output/'cases.jsonl'
    with corpus.open('x',encoding='utf-8',newline='\n') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    preds = args.output/'predictions-before-audio.jsonl'
    with preds.open('x',encoding='utf-8',newline='\n') as f:
        for r in rows:
            for scale in [1.0,1.35,2.0]:
                f.write(json.dumps({'id':r['id'],'scale':scale,'predicted_duration_s':model.predict(r['text'],scale),
                                    'upper_s':model.upper(r['text'],scale)},ensure_ascii=False)+'\n')
    manifest={'created_at_utc':datetime.now(timezone.utc).isoformat(),'model_sha256':model.sha256,
              'prediction_code_sha256':hashlib.sha256((ROOT/'tts/duration.py').read_bytes()).hexdigest(),
              'cases_sha256':hashlib.sha256(corpus.read_bytes()).hexdigest(),
              'predictions_sha256':hashlib.sha256(preds.read_bytes()).hexdigest(),
              'fresh_texts':30,'predictions':90,'audio_generated_at_freeze':False,
              'old_test_used_to_fit_v2':False,'human_participants':0}
    (args.output/'frozen.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False))


if __name__=='__main__':main()
