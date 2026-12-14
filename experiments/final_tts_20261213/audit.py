"""Audit frozen code, transcripts, paired base PCM, repeats and actual WAVs."""
import argparse
import hashlib
import json
import statistics
import sys
import wave
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pcm(path):
    with wave.open(str(path),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())==(1,2,22050,'NONE')
        n=f.getnframes();raw=f.readframes(n)
    assert n>0 and len(raw)==n*2 and any(raw)
    return raw,n


def audit(root,require_all=False):
    root=Path(root);frozen=load(root/'protocol/frozen.json')
    for name,value in frozen['sha256'].items():assert sha(ROOT/name)==value,name
    assert sha(root/'protocol/test.jsonl')==frozen['test_sha256']
    cases=[json.loads(x) for x in (root/'protocol/test.jsonl').read_text(encoding='utf-8').splitlines() if x]
    case_lookup={c['id']:c for c in cases}
    report=load(root/'evaluation/results.json');rows=report['runs'];summary=load(root/'evaluation/summary.json')
    assert len(rows)==len({(r['case_id'],r['condition']) for r in rows})==148
    counts=Counter(r['condition'] for r in rows)
    assert counts==Counter({'normal':24,'slow':24,'budget':24,'keyword':24,'ablation-no-stretch':24,'keyword-warm':24,'keyword-piece':4})
    lookup={(r['case_id'],r['condition']):r for r in rows}
    verified=missing=base_verified=base_missing=0
    for r in rows:
        assert r['status']=='ok'
        units=r.get('units',r.get('segments'))
        canonical=''.join(u['text'] for u in units)
        if r['condition']!='keyword-piece':assert canonical==case_lookup[r['case_id']]['text']
        path=root/'evaluation'/r['audio']
        if path.is_file():
            raw,n=pcm(path);assert sha(path)==r['sha256'] and n==r['frames'];verified+=1
        else:missing+=1
        if 'units' in r:
            assert r['units'][0]['start_frame']==0 and r['units'][-1]['end_frame']==r['frames']
            assert all(x['end_frame']==y['start_frame'] for x,y in zip(r['units'],r['units'][1:]))
            plan=dict(r['prosody_plan']);value=plan.pop('plan_sha256')
            assert hashlib.sha256(json.dumps(plan,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()==value
        if r['condition']=='keyword':
            assert r['native_groups_with_misses']==1 and r['cache_hits']==0
            ab=lookup[r['case_id'],'ablation-no-stretch'];warm=lookup[r['case_id'],'keyword-warm']
            assert warm['sha256']==r['sha256'] and warm['cache_misses']==ab['cache_misses']==0
            for u,v in zip(r['units'],ab['units']):
                assert u['text']==v['text'] and u['pause_ms']==v['pause_ms']
                assert u['unstretched_pcm_sha256']==v['unstretched_pcm_sha256']
                assert u['stretched_frames']==round(u['unstretched_frames']*u['scale'])
                base=root/'evaluation/paired-base'/r['case_id']/(u['unit_id']+'.wav')
                if base.is_file():
                    raw,n=pcm(base);assert n==u['unstretched_frames'] and hashlib.sha256(raw).hexdigest()==u['unstretched_pcm_sha256'];base_verified+=1
                else:base_missing+=1
        if r['condition']=='keyword-piece':
            whole=lookup[r['case_id'],'keyword']
            ids=r['replay_unit_ids'];chosen=[u for u in whole['units'] if u['unit_id'] in ids]
            assert r['text']==''.join(u['text'] for u in chosen)
            wp=root/'evaluation'/whole['audio']
            if path.is_file() and wp.is_file():
                raw,_=pcm(wp);piece,_=pcm(path)
                assert len(chosen)==1 and piece==raw[chosen[0]['start_frame']*2:chosen[0]['content_end_frame']*2]
    if require_all:assert missing==base_missing==0
    for condition,values in summary['primary_conditions'].items():
        rr=[r for r in rows if r['condition']==condition]
        assert abs(statistics.mean(r['duration_s'] for r in rr)-values['mean_audio_s'])<1e-8
        assert abs(statistics.mean(r.get('total_task_ms',r['tts_ms']) for r in rr)-values['mean_processing_ms'])<1e-8
    return {'status':'verified','test_texts':24,'primary_wavs':96,'paired_ablation_wavs':24,'same_text_warm_wavs':24,
            'partial_replay_wavs':4,'result_wavs_verified_here':verified,'result_wavs_not_in_archive':missing,
            'base_unit_wavs_verified_here':base_verified,'base_unit_wavs_not_in_archive':base_missing,
            'single_native_group_keyword_cases':24,'paired_ablation_base_pcm_match':24,'warm_output_hash_match':24,
            'scope':'file and timing evidence; no human comprehension inference','human_participants':0,'human_accuracy':None,
            'new_keyword_policy_pi_tested':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--require-all-audio',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();result=audit(a.root,a.require_all_audio);raw=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if a.output:a.output.write_text(raw,encoding='utf-8')
    print(raw)
