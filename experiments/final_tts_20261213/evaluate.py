"""Four genuine native-audio conditions and a base-matched WSOLA ablation."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tts import SpeechSynthesizer
from tts.piper_cli import PiperCliBackend
from tts.engine import inspect_wav
from tts.text import normalize

CONDITIONS=['normal','slow','budget','keyword']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['cases','executable','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):p.error('output must be new or empty')
    out.mkdir(parents=True,exist_ok=True)
    frozen=json.loads(a.frozen.read_text(encoding='utf-8'))
    for name,sha in frozen['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
    cases=[json.loads(x) for x in a.cases.read_text(encoding='utf-8').splitlines() if x]
    backend=PiperCliBackend(executable=a.executable,model_path=a.model)
    options={'backend':backend,'pcm_gain':.75}
    report={'platform':platform.platform(),'python':platform.python_version(),'scope':'desktop file synthesis; no playback or listener outcomes',
            'conditions':CONDITIONS,'cases_sha256':hashlib.sha256(a.cases.read_bytes()).hexdigest(),
            'voice_model_sha256':backend.model_sha256,'voice_config_sha256':backend.config_sha256,
            'executable_sha256':backend.executable_sha256,'order_seed':20261213,
            'primary_cache':'fresh instance per case/condition, no previous request hits',
            'ablation_cache':'same normal base reused; ablation timing is warm and excluded from cold ranking',
            'human_participants':0,'human_accuracy':None,'human_clarity':None,'runs':[]}
    def save_result(case,condition,result,scope='primary-cold'):
        assert result['status']=='ok',result.get('error')
        canonical=''.join(s['text'] for s in result.get('segments',result.get('units',[])))
        assert canonical==case['text']==normalize(case['text'])
        path=Path(result['audio']);info=inspect_wav(path)
        assert info['frames']==result['frames'] and hashlib.sha256(path.read_bytes()).hexdigest()==result['sha256']
        dest=out/'audio'/condition/(case['id']+'.wav');dest.parent.mkdir(parents=True,exist_ok=True);path.replace(dest)
        result['audio']=dest.relative_to(out).as_posix()
        row={'case_id':case['id'],'task_type':case['task_type'],'condition':condition,'timing_scope':scope,**result}
        report['runs'].append(row)
        (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(case['id'],condition,result['duration_s'],result.get('total_task_ms',result['tts_ms']),flush=True)
        return row
    for n,case in enumerate(cases):
        order=list(CONDITIONS);random.Random(20261213+n).shuffle(order)
        for condition in order:
            engine=SpeechSynthesizer(out/'working'/condition,cache_size=16 if condition=='keyword' else 0,**options)
            if condition in ['normal','slow']:
                r=engine.synthesize(case['text'],condition,optimized=True,turn_id=case['id']+'-'+condition)
            else:
                r=engine.synthesize_task(case['text'],task_type=case['task_type'],policy=condition,
                    session_id='case-'+case['id'],turn_id=case['id']+'-'+condition)
            row=save_result(case,condition,r)
            if condition=='keyword':
                assert row['native_groups_with_misses']==1 and row['cache_hits']==0
                source_cache=engine._task_renderer.keyword_cache.entries
                for unit in r['units']:
                    raw=source_cache[(unit['text'],1.0)][0]
                    base=out/'paired-base'/case['id']/(unit['unit_id']+'.wav')
                    base.parent.mkdir(parents=True,exist_ok=True);base.write_bytes(raw)
                ab=engine.synthesize_task(case['text'],task_type=case['task_type'],policy='keyword-no-stretch',
                    session_id='case-'+case['id'],turn_id=case['id']+'-ablation')
                assert ab['cache_misses']==0
                for x,y in zip(r['units'],ab['units']):
                    assert x['text']==y['text'] and x['pause_ms']==y['pause_ms']
                    assert x['unstretched_pcm_sha256']==y['unstretched_pcm_sha256']
                save_result(case,'ablation-no-stretch',ab,'paired-base-warm-not-cold-benchmark')
                warm=engine.synthesize_task(case['text'],task_type=case['task_type'],policy='keyword',
                    session_id='case-'+case['id'],turn_id=case['id']+'-warm')
                assert warm['cache_misses']==0 and warm['sha256']==r['sha256']
                save_result(case,'keyword-warm',warm,'warm-cache-repeat')
                chosen=[u['unit_id'] for u in r['units'] if u['critical']][-1:]
                if case==next(c for c in cases if c['task_type']==case['task_type']):
                    piece=engine.repeat_units(session_id='case-'+case['id'],source_turn_id=case['id']+'-keyword',
                        unit_ids=chosen,turn_id=case['id']+'-piece')
                    assert piece['status']=='ok' and piece['cache_misses']==0
                    save_result({**case,'text':piece['text']},'keyword-piece',piece,'selected-unit-replay')
    summary={'cases':len(cases),'primary_conditions':{},'human_participants':0,'human_accuracy':None,'human_clarity':None,
             'new_keyword_policy_tested_on_pi':False,'ablation_base_pcm_identical':True,'warm_repeat_wav_identical':True,
             'samples_per_condition':len(cases),'generated_result_wavs':len(report['runs'])}
    for condition in CONDITIONS+['ablation-no-stretch','keyword-warm']:
        rows=[r for r in report['runs'] if r['condition']==condition]
        summary['primary_conditions'][condition]={'n':len(rows),'mean_audio_s':statistics.mean(r['duration_s'] for r in rows),
            'median_processing_ms':statistics.median(r.get('total_task_ms',r['tts_ms']) for r in rows),
            'mean_processing_ms':statistics.mean(r.get('total_task_ms',r['tts_ms']) for r in rows),
            'scope':rows[0]['timing_scope']}
    summary['by_task']={kind:{condition:statistics.mean(r['duration_s'] for r in report['runs'] if r['task_type']==kind and r['condition']==condition)
                                for condition in CONDITIONS} for kind in sorted({c['task_type'] for c in cases})}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
