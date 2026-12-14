"""Real file-only Pi/desktop cold/warm and indexed-replay probe."""
import argparse
import json
import platform
import statistics
import struct
from pathlib import Path

from . import SpeechSynthesizer
from .cli_options import add_piper_options,backend_options

CASES=[('phone','测试联系电话是15973840123。','number-3'),
       ('checklist','清单里有钥匙、水杯、雨伞。','item-2'),
       ('time','预约取件时间是09:05，请记住。','time-1'),
       ('steps','第一步，打开语音菜单。第二步，保存设置。','step-2')]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--backend',choices=['piper-cli'],default='piper-cli');p.add_argument('--trials',type=int,default=3)
    add_piper_options(p);a=p.parse_args()
    if a.trials<1 or a.trials>5:p.error('trials must be 1..5')
    if a.output.exists() and any(a.output.iterdir()):p.error('output must be new or empty')
    if a.cache_size<8:p.error('use --cache-size 16 or another value of at least 8')
    options=backend_options(p,a);a.output.mkdir(parents=True,exist_ok=True)
    meta={'platform':platform.platform(),'python':platform.python_version(),'python_pointer_bits':struct.calcsize('P')*8,
          'scope':'file generation only; cold means empty segment cache, not flushed OS cache',
          'physical_playback':False,'physical_microphone':False,'human_participants':0,'runs':[]}
    path=a.output/'results.json'
    def save(case,trial,label,r):
        if r['status']!='ok':raise RuntimeError(r.get('error','generation failed'))
        audio=Path(r['audio']);dest=audio.with_name(f'{case}-{trial}-{label}.wav');audio.replace(dest)
        r['audio']=dest.relative_to(a.output.resolve()).as_posix()
        meta['runs'].append({'case':case,'trial':trial,'condition':label,**r})
        path.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(case,trial,label,r['total_task_ms'],r['duration_s'],r['cache_misses'],flush=True)
    for kind,text,unit_id in CASES:
        for trial in range(1,a.trials+1):
            e=SpeechSynthesizer(a.output/'audio',backend=a.backend,**options)
            cold=e.synthesize_task(text,task_type=kind,policy='keyword',session_id=kind,turn_id='cold')
            save(kind,trial,'keyword-cold',cold)
            warm=e.synthesize_task(text,task_type=kind,policy='keyword',session_id=kind,turn_id='warm')
            if warm['sha256']!=cold['sha256'] or warm['cache_misses']!=0:raise RuntimeError('warm cache/hash mismatch')
            save(kind,trial,'keyword-warm',warm)
            if trial==1:
                piece=e.repeat_units(session_id=kind,source_turn_id='cold',unit_ids=[unit_id],turn_id='piece')
                save(kind,trial,'keyword-piece',piece)
    # Same checklist text under the previous native-budget policy, new instances.
    for trial in range(1,a.trials+1):
        e=SpeechSynthesizer(a.output/'audio',backend=a.backend,**options)
        cold=e.synthesize_task(CASES[1][1],task_type='checklist',policy='budget',turn_id='budget-cold')
        save('budget-checklist',trial,'budget-cold',cold)
        warm=e.synthesize_task(CASES[1][1],task_type='checklist',policy='budget',turn_id='budget-warm')
        if warm['sha256']!=cold['sha256'] or warm['cache_misses']!=0:raise RuntimeError('budget warm mismatch')
        save('budget-checklist',trial,'budget-warm',warm)
    meta['summary']={}
    for kind,_,_ in CASES:
        meta['summary'][kind]={label:statistics.median(r['total_task_ms'] for r in meta['runs'] if r['case']==kind and r['condition']==label)
                              for label in ['keyword-cold','keyword-warm']}
    path.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
