"""Prepare a new four-condition offline listener packet; every response is blank."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

CONDITIONS=['normal','slow','budget','keyword']


def assignments(cases):
    result=[]
    for f in range(4):
        rows=[{'case_id':c['id'],'condition':CONDITIONS[(i+f)%4]} for i,c in enumerate(cases)]
        random.Random(20261213+f).shuffle(rows);result.append(rows)
    return result


def prepare(cases_path,results_path,out):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('output must be new or empty')
    cases=[json.loads(x) for x in Path(cases_path).read_text(encoding='utf-8').splitlines() if x]
    if len(cases)!=24 or len({c['id'] for c in cases})!=24:raise ValueError('expected 24 unique cases')
    raw=Path(results_path).read_bytes();source=json.loads(raw)
    runs={(r['case_id'],r['condition']):r for r in source['runs'] if r['condition'] in CONDITIONS}
    if len(runs)!=96:raise ValueError('four primary conditions are incomplete')
    study='keyword-'+hashlib.sha256(raw).hexdigest()[:16]
    public,private=out/'public',out/'private';(public/'audio').mkdir(parents=True);private.mkdir()
    pairs=list(runs);random.Random(20261233).shuffle(pairs)
    key=[];names={}
    for i,pair in enumerate(pairs,1):
        row=runs[pair];source_path=Path(results_path).parent/row['audio'];audio=source_path.read_bytes()
        if hashlib.sha256(audio).hexdigest()!=row['sha256']:raise ValueError('audio fingerprint mismatch')
        name=f'clip-{i:03}.wav';(public/'audio'/name).write_bytes(audio)
        names[pair]=name;key.append({'clip':name,'case_id':pair[0],'condition':pair[1],'sha256':row['sha256']})
    lookup={c['id']:c for c in cases}
    template=Path(__file__).with_name('listen.html').read_text(encoding='utf-8')
    form_clips={}
    for f,rows in enumerate(assignments(cases),1):
        trials=[];blank=[]
        for n,r in enumerate(rows,1):
            name=names[r['case_id'],r['condition']]
            trials.append({'clip':'audio/'+name,'question':lookup[r['case_id']]['question'],'sha256':runs[r['case_id'],r['condition']]['sha256']})
            blank.append({'study_id':study,'form':f,'trial':n,'participant_id':'','clip':'audio/'+name,
                          'audio_sha256':trials[-1]['sha256'],'verbatim_response':'','clarity_1_to_5':None,
                          'additional_plays':None,'first_pass_submitted':False,'first_listen_completed':False})
        data=json.dumps({'study_id':study,'form':f,'trials':trials},ensure_ascii=False).replace('<','\\u003c')
        (public/f'form-{f}.html').write_text(template.replace('/*DATA*/null',data),encoding='utf-8')
        (public/f'form-{f}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in blank),encoding='utf-8')
        form_clips[str(f)]=[Path(r['clip']).name for r in blank]
    (private/'answer-key.json').write_text(json.dumps({'study_id':study,'conditions':CONDITIONS,'clips':key,'cases':cases,'forms':form_clips},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    status={'study_id':study,'status':'prepared_only','forms':4,'trials_per_person':24,'completed_participants':0,
            'recall_accuracy':None,'clarity':None,'replay_measure':'extra whole-clip plays after first response is locked'}
    (public/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (public/'开始这里.txt').write_text('''真人听测材料（尚未收集结果）
请把整个压缩包解压，在安静环境保持设备、耳机与音量一致。
组织者给每人分配一份form，四份轮换；同一个人只完成一份。
双击对应的form-1.html等文件，用浏览器打开，填写匿名编号。
每条先播放一次，填写实际复述和本人1至5分的清晰度，然后提交首遍记录。
没有听出可以如实勾选。提交后才能重听，工具会保留首遍答案并记录额外重听次数。
点击“下载我的记录”，将得到的jsonl文件发给组织者。工具不上传数据。
主实验重读次数指整条音频额外重放，局部片段重读另有功能实验，两个口径不混用。
可在电脑完成；按实际参与者群体报告，普通同学的结果不代表真实视障用户。
所有时间、清单和号码均为虚构刺激，请勿据此办理业务或拨号。
组织者不要把private答案、条件映射或研究结果提前交给参与者。
''',encoding='utf-8')
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['cases','results','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.cases,a.results,a.output),ensure_ascii=False))
