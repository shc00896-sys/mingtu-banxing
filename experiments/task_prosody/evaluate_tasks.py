"""Measure real offline task audio; no comprehension or real-device claims."""
import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tts import SpeechSynthesizer
from tts.duration import DurationPredictor
from tts.engine import inspect_wav
from tts.text import normalize

CONDITIONS=['legacy-normal','legacy-slow','semantic-normal','budget-neural']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--executable',required=True,type=Path)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):p.error('output must be new or empty')
    out.mkdir(parents=True,exist_ok=True)
    tasks=[json.loads(x) for x in args.cases.read_text(encoding='utf-8').splitlines() if x]
    assert len(tasks)==30
    predictor=DurationPredictor()
    assert all(r['model_frozen_sha256']==predictor.sha256 for r in tasks)
    options={'backend':'piper-cli','executable':args.executable,'model_path':args.model,'pcm_gain':.75}
    engines={condition:SpeechSynthesizer(out/'audio'/condition,cache_size=0,**options) for condition in CONDITIONS}
    report={'scope':'desktop x86_64 native Piper file experiment; no physical playback or human listening',
            'duration_model_sha256':predictor.sha256,'conditions':CONDITIONS,'cache_size_for_comparison':0,
            'order_seed':20261206,'formal_participants':0,'formal_clarity':None,'runs':[]}
    target=out/'results.json'
    for n,task in enumerate(tasks):
        order=list(CONDITIONS);random.Random(20261206+n).shuffle(order)
        for condition in order:
            engine=engines[condition]
            turn=f"{task['id']}-{condition}"
            if condition.startswith('legacy'):
                result=engine.synthesize(task['raw_text'],'slow' if condition.endswith('slow') else 'normal',turn_id=turn,optimized=True)
                canonical=''.join(s['text'] for s in result['segments'])
            else:
                result=engine.synthesize_task(task['raw_text'],task_type=task['task_type'],
                    policy='semantic' if condition=='semantic-normal' else 'budget',turn_id=turn)
                canonical=''.join(s['text'] for s in result['prosody_plan']['units'])
            assert result['status']=='ok',result
            assert canonical==normalize(task['raw_text'])==task['text']
            path=Path(result['audio'])
            assert inspect_wav(path)['frames']==result['frames']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==result['sha256']
            destination=path.with_name(task['id']+'.wav');path.replace(destination)
            result['audio']=destination.relative_to(out).as_posix()
            report['runs'].append({'case_id':task['id'],'condition':condition,'task_type':task['task_type'],**result})
            target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            print(n+1,condition,result['duration_s'],result.get('actual_within_budget'),flush=True)
    # Separate session-indexed replay demonstration, with actual raw-unit cache enabled.
    replay_engine=SpeechSynthesizer(out/'replay-audio',cache_size=16,**options)
    replays=[]
    for task_type in ['phone','checklist','steps','confirmation','service']:
        task=next(r for r in tasks if r['task_type']==task_type)
        whole=replay_engine.synthesize_task(task['raw_text'],task_type=task_type,session_id='replay-demo',
            turn_id=task['id']+'-whole')
        assert whole['status']=='ok'
        units=whole['prosody_plan']['units']
        if task_type=='phone':selected=[u['unit_id'] for u in units if u['kind']=='phone_group'][-1:]
        elif task_type=='checklist':selected=['item-2']
        elif task_type=='steps':selected=['step-2']
        elif task_type=='confirmation':selected=['new-value']
        else:selected=[u['unit_id'] for u in units if u['critical']][:1]
        piece=replay_engine.repeat_units(session_id='replay-demo',source_turn_id=task['id']+'-whole',
            unit_ids=selected,turn_id=task['id']+'-piece')
        assert piece['status']=='ok' and piece['cache_misses']==0
        assert piece['text']==''.join(u['text'] for u in units if u['unit_id'] in selected)
        for label,result in [('whole',whole),('piece',piece)]:
            path=Path(result['audio']);dest=path.with_name(task['id']+'-'+label+'.wav');path.replace(dest)
            result['audio']=dest.relative_to(out).as_posix()
        replays.append({'case_id':task['id'],'selected_unit_ids':selected,'whole':whole,'piece':piece})
    (out/'replay-results.json').write_text(json.dumps({'scope':'file replay, not user task success','runs':replays},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={'conditions':{},'cases':30,'generated_comparison_wavs':120,'partial_replay_cases':5,
             'human_participants':0,'human_comprehension_improvement':None,'pi_new_optimization_tested':False}
    for condition in CONDITIONS:
        rows=[r for r in report['runs'] if r['condition']==condition]
        summary['conditions'][condition]={'mean_audio_s':statistics.mean(r['duration_s'] for r in rows),
            'mean_processing_ms':statistics.mean(r.get('total_task_ms',r['tts_ms']) for r in rows),
            'median_processing_ms':statistics.median(r.get('total_task_ms',r['tts_ms']) for r in rows)}
    rows=[r for r in report['runs'] if r['condition']=='budget-neural']
    summary['predicted_budget_feasible']=sum(r['prosody_plan']['budget_feasible_on_prediction'] for r in rows)
    summary['actual_within_budget']=sum(r['actual_within_budget'] for r in rows)
    summary['predicted_budget_is_hard_guarantee']=False
    summary['partial_replay']=[{'case_id':r['case_id'],'whole_s':r['whole']['duration_s'],
        'piece_s':r['piece']['duration_s'],'piece_processing_ms':r['piece']['total_task_ms'],
        'cache_misses':r['piece']['cache_misses']} for r in replays]
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
