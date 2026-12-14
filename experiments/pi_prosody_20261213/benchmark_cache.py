"""Matched PCM timing: keep versus discard post-edit cache, with native cache warm."""
import argparse,json,platform,statistics
from pathlib import Path
from tts import SpeechSynthesizer
from tts.probe_keyword import CASES

def run(output,executable,model):
    if output.exists():raise ValueError('use a new output')
    output.mkdir(parents=True);rows=[]
    for kind,text,_ in CASES:
        e=SpeechSynthesizer(output/kind,backend='piper-cli',executable=executable,model_path=model,pcm_gain=.75,cache_size=16)
        first=e.synthesize_task(text,task_type=kind,policy='keyword')
        if first['status']!='ok':raise RuntimeError(first.get('error'))
        for trial in range(1,4):
            order=['reuse_edit','repeat_edit'] if trial%2 else ['repeat_edit','reuse_edit']
            for condition in order:
                if condition=='repeat_edit':
                    e._task_renderer.stretch_cache.entries.clear();e._task_renderer.stretch_cache.bytes_used=0
                r=e.synthesize_task(text,task_type=kind,policy='keyword')
                assert r['status']=='ok' and r['sha256']==first['sha256'] and r['cache_misses']==0
                if condition=='reuse_edit':assert r['stretch_cache_hits']==len(r['units'])
                else:assert r['stretch_cache_hits']==0
                rows.append({'case':kind,'trial':trial,'condition':condition,'total_task_ms':r['total_task_ms'],
                    'dsp_ms':sum(u['stretch_ms'] for u in r['units']),'sha256':r['sha256'],
                    'native_cache_misses':r['cache_misses'],'stretch_cache_hits':r['stretch_cache_hits']})
    summary={kind:{condition:{'n':3,'median_total_task_ms':statistics.median(r['total_task_ms'] for r in rows if r['case']==kind and r['condition']==condition),
        'median_dsp_ms':statistics.median(r['dsp_ms'] for r in rows if r['case']==kind and r['condition']==condition)}
        for condition in ['repeat_edit','reuse_edit']} for kind,_,_ in CASES}
    report={'platform':platform.platform(),'scope':'local matched PCM timing, not a new Pi benchmark or human quality result',
        'trials_per_case_condition':3,'all_output_hashes_match_primed_source':True,'summary':summary,'runs':rows}
    (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--executable',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.output.resolve(),a.executable.resolve(),a.model.resolve()),ensure_ascii=True))
