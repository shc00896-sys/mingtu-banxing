"""Read-only validation of the leader's nested Pi return; never executes its files."""
import argparse,csv,hashlib,io,json,statistics,tarfile,wave,zipfile
from pathlib import Path,PurePosixPath

def audit(path):
    def sha(data):return hashlib.sha256(data).hexdigest()
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))==5
        outer={n:z.read(n) for n in z.namelist()}
    for line in outer['SHA256SUMS'].decode('utf-8-sig').splitlines():
        expected,name=line.split(maxsplit=1);assert sha(outer[name.strip()])==expected
    with tarfile.open(fileobj=io.BytesIO(outer['pi-keyword-01.tar.gz']),mode='r:gz') as t:
        assert sum(m.size for m in t.getmembers())<40*1024*1024
        files={}
        for m in t.getmembers():
            p=PurePosixPath(m.name)
            assert not p.is_absolute() and '..' not in p.parts and not m.issym() and not m.islnk()
            if m.isfile():
                assert m.name not in files
                files[m.name]=t.extractfile(m).read()
    result_name=next(n for n in files if n.endswith('/run/results.json'))
    root=str(PurePosixPath(result_name).parent)+'/'
    result=json.loads(files[result_name]);runs=result['runs']
    assert len(runs)==34 and all(r['status']=='ok' for r in runs)
    pcm={}
    for r in runs:
        data=files[root+r['audio']];assert sha(data)==r['sha256']
        with wave.open(io.BytesIO(data),'rb') as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype())==(1,2,22050,'NONE')
            assert w.getnframes()==r['frames']
            raw=w.readframes(w.getnframes());assert len(raw)==2*r['frames']
            pcm[r['audio']]=raw
        assert abs(r['duration_s']-r['frames']/22050)<0.000051
        plan=dict(r['prosody_plan']);expected=plan.pop('plan_sha256')
        assert sha(json.dumps(plan,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())==expected
        for u in r['units']:
            assert u['model_sha256']=='9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d'
            assert u['config_sha256']=='d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b'
            assert u['executable_sha256']=='b336c53c8572904c48e55a0aae1978d185d3ca731751929fe4c7c102b3c70f26'
    expected_audio={root+r['audio'] for r in runs}
    assert expected_audio=={n for n in files if n.endswith('.wav')}
    by={(r['case'],r['trial'],r['condition']):r for r in runs}
    warm_pairs=0;piece_matches=0
    for r in runs:
        if r['condition'].endswith('-warm'):
            cold=by[r['case'],r['trial'],r['condition'].replace('-warm','-cold')]
            assert r['sha256']==cold['sha256'] and r['cache_misses']==0
            warm_pairs+=1
        if r['condition']=='keyword-piece':
            cold=by[r['case'],1,'keyword-cold'];unit=r['units'][0]
            src=next(u for u in cold['units'] if u['unit_id']==unit['unit_id'])
            assert pcm[r['audio']]==pcm[cold['audio']][src['start_frame']*2:src['content_end_frame']*2]
            piece_matches+=1
    played=[json.loads(x) for x in outer['play.jsonl'].decode('utf-8-sig').splitlines() if x.strip()]
    lookup={r['audio']:r for r in runs}
    assert len(played)==8 and len({p['audio'] for p in played})==8
    for p in played:
        assert p['code']==0 and p['sha256']==lookup[p['audio']]['sha256']
        assert abs(p['duration']-lookup[p['audio']]['duration_s'])<0.000051
        assert p['device']=='plughw:CARD=Headphones,DEV=0'
    rows=list(csv.DictReader(io.StringIO(outer['合成明细.csv'].decode('utf-8-sig'))))
    assert len(rows)==34
    for row in rows:
        r=by[row['case'],int(row['trial']),row['condition']]
        for field in ['duration_s','total_task_ms','cache_hits','cache_misses']:
            assert abs(float(row[field])-r[field])<0.0001
        assert row['sha256']==r['sha256'] and row['audio']==r['audio']
    def med(case,condition):return statistics.median(r['total_task_ms'] for r in runs if r['case']==case and r['condition']==condition)
    return {'archive_sha256':sha(Path(path).read_bytes()),'zip_members_sha256':{n:sha(d) for n,d in outer.items()},
            'platform':result['platform'],'python':result['python'],'python_pointer_bits':result['python_pointer_bits'],
            'validated_wav':34,'cold_warm_identical_pairs':warm_pairs,'piece_pcm_source_matches':piece_matches,
            'playback_log_successes':8,'playback_log_device':played[0]['device'],
            'speaker_setup_source':'leader reported Pi 4B 3.5mm out to USB-powered speaker; USB is power only',
            'audible_complete_no_noise_no_truncation':'leader subjective report, 8 played samples, not all 34 played',
            'tone_issue':'leader reports 9/九、三、点、分、步、单、置; exact timestamps not supplied',
            'clarity_listening_note':'prior 24-clip P01 headphone scores belong to a separate study; this return has no new scores',
            'checklist_same_text_medians_ms':{'budget_cold':med('budget-checklist','budget-cold'),'keyword_cold':med('checklist','keyword-cold'),
                'budget_warm':med('budget-checklist','budget-warm'),'keyword_warm':med('checklist','keyword-warm')},
            'limits':['No acoustic recording or character-level tone ground truth in return',
                'Process exit success does not independently prove sound quality',
                'Cache-empty is not OS-cache-flushed; n=3 trials per condition for one checklist text',
                'No new human recall accuracy or naturalness scores']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    report=audit(a.archive);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True))
