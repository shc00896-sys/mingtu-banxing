"""Freeze a new task study before audio generation; no human outcomes."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tts.keyword import spoken_time
from tts.text import normalize


def build(split):
    dev=split=='development'
    items=(['钥匙','水杯','耳机','帽子','纸巾','口罩','雨伞','钱包'] if dev else
           ['学生卡','折叠手杖','移动电源','保温壶','门禁卡','湿纸巾','药盒','遮阳帽'])
    clocks=['08:15','18:30'] if dev else ['09:05','15:40','07:30','12:00','16:25','20:10']
    menus=['测试菜单','声音选项'] if dev else ['无障碍菜单','读屏设置','语音菜单','朗读选项','辅助菜单','声音设置']
    rows=[]
    for kind in ['phone','checklist','time','steps']:
        for j in range(2 if dev else 6):
            a,b,c=[items[(j+k)%len(items)] for k in range(3)]
            if kind=='phone':
                number=str((13862530000 if dev else 15973840123)+j*673)
                templates=['示例联系电话是{}，请记下号码。','请记住测试电话{}，稍后需要复述。','这次实验使用的号码是{}，请记住。']
                raw=templates[j%3].format(number)
                targets=[number[:3],number[3:7],number[7:]]
                question='请复述完整电话号码。';ordered=True
            elif kind=='checklist':
                raw=f'出发前的清单里有{a}、{b}、{c}。'
                targets=[a,b,c];question='请复述清单中的三件物品。';ordered=False
            elif kind=='time':
                templates=['预约取件时间是{}，请按时到达。','提醒你在{}领取物品，请记住时间。','本次测试的预约时刻是{}，请记下。']
                raw=templates[j%3].format(clocks[j]);targets=[clocks[j]]
                question='请复述预约或领取物品的时间。';ordered=False
            else:
                actions=['打开'+menus[j],'调整朗读音量','保存后返回']
                raw=f'第一步，{actions[0]}。第二步，{actions[1]}。第三步，{actions[2]}。'
                targets=actions;question='请按顺序复述三个操作。';ordered=True
            # All conditions receive exactly this same already-spoken text,
            # preventing a time-front-end difference from contaminating rate tests.
            text=normalize(spoken_time(normalize(raw)))
            rows.append({'id':('V' if dev else 'F')+f'{len(rows)+1:03d}','split':split,
                         'task_type':kind,'raw_text':raw,'text':text,'targets':targets,
                         'ordered':ordered,'question':question,
                         'source':'authored synthetic task stimulus, not real policy or participant data'})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):p.error('output must be new or empty')
    a.output.mkdir(parents=True,exist_ok=True)
    sets={name:build(name) for name in ['development','test']}
    assert not {r['text'] for r in sets['development']} & {r['text'] for r in sets['test']}
    for name,rows in sets.items():
        assert len({r['text'] for r in rows})==len(rows)
        (a.output/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
    paths=['tts/keyword.py','tts/stretch.py','tts/task_plan.py','tts/task_render.py','tts/duration.py','tts/data/duration_model.json',
           'experiments/final_tts_20261213/evaluate.py']
    frozen={'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'baseline_commit':'22559eb28bbe76b84886947c25078c8fcfa145b5',
            'method':'normal native batch once, keyword PCM WSOLA 1.35; context unchanged',
            'ratio_selection':'fixed design prior, not optimized on listeners or final test',
            'hypothesis':'key-slot recall may improve; untested in humans',
            'primary_conditions':['normal','slow','budget','keyword'],
            'ablation':'same base PCM and pauses, remove keyword time editing',
            'counts':{k:len(v) for k,v in sets.items()},
            'sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths},
            'test_sha256':hashlib.sha256((a.output/'test.jsonl').read_bytes()).hexdigest(),
            'development_sha256':hashlib.sha256((a.output/'development.jsonl').read_bytes()).hexdigest(),
            'human_participants':0,'human_accuracy':None,'clarity':None}
    (a.output/'frozen.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(frozen,ensure_ascii=False))


if __name__=='__main__':main()
