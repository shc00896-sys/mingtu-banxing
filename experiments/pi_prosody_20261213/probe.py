"""Controlled pronunciation diagnostics; not human quality scores or a new default."""
import argparse,hashlib,json,platform,shutil,subprocess,time,wave
from pathlib import Path

from tts.engine import apply_pcm_gain,inspect_wav
from tts.task_plan import make_plan
from tts.stretch import stretch_wav
from tts.probe_keyword import CASES

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def join(parts,units,destination,ratio):
    edits=[];rate=None
    with wave.open(str(destination),'wb') as sink:
        sink.setparams((1,2,22050,0,'NONE','not compressed'))
        for i,(source,u) in enumerate(zip(parts,units)):
            edited=destination.parent/f'.{destination.stem}-{i}.wav'
            detail=stretch_wav(source,edited,ratio if u['critical'] else 1)
            with wave.open(str(edited),'rb') as f:
                if rate is None:rate=f.getframerate();sink.setframerate(rate)
                assert rate==f.getframerate()
                sink.writeframes(f.readframes(f.getnframes()))
            sink.writeframes(b'\0\0'*round(rate*u['pause_ms']/1000))
            edits.append({'unit_id':u['unit_id'],'text':u['text'],**detail});edited.unlink()
    apply_pcm_gain(destination,.75)
    return edits

def run(output,executable,model,config,espeak_data):
    if output.exists():raise ValueError('output must be a new directory')
    if not all(p.is_file() for p in [executable,model,config]):raise ValueError('existing local runtime, model and config required')
    if not espeak_data.is_dir():raise ValueError('missing espeak data')
    output.mkdir(parents=True);base=output/'base';base.mkdir();audio=output/'audio';audio.mkdir()
    plans={kind:make_plan(text,task_type=kind,policy='keyword') for kind,text,_ in CASES}
    jobs=[];sources={}
    for kind,plan in plans.items():
        full=base/f'{kind}-full.wav';jobs.append({'text':plan['normalized_text'],'output_file':str(full.resolve())})
        units=[]
        for i,u in enumerate(plan['units']):
            f=base/f'{kind}-unit-{i}.wav';units.append(f);jobs.append({'text':u['text'],'output_file':str(f.resolve())})
        sources[kind]=(full,units)
    repeat=base/'phone-repeat-control.wav'
    jobs.append({'text':plans['phone']['normalized_text'],'output_file':str(repeat.resolve())})
    command=[str(executable),'--model',str(model),'--config',str(config),'--espeak_data',str(espeak_data),
        '--length_scale','1','--sentence_silence','0','--noise_scale','0','--noise_w','0','--json-input']
    frozen={'schema':'prosody-diagnosis-v1','platform':platform.platform(),'python':platform.python_version(),
        'native_command':command,'model_sha256':digest(model),'config_sha256':digest(config),'executable_sha256':digest(executable),
        'runtime_inference_overrides':{'noise_scale':0,'noise_w':0,'length_scale':1,'sentence_silence':0},
        'purpose':'isolate segmentation and matched-source duration edits; diagnostic voice settings differ from live defaults',
        'candidates':{'A':'whole sentence native, no extra silence','B':'same keyword units, normal speed and existing pauses',
            'C':'same base PCM as B, critical units x1.35 (existing WSOLA)','D':'same base PCM as B, critical units x1.15 (candidate)'},
        'plans':plans,'jobs':jobs,'code_sha256':{n:digest(Path(n)) for n in ['tts/stretch.py','tts/task_plan.py','tts/keyword.py',__file__]},
        'human_scores':None,'pitch_contour_or_tone_accuracy':None}
    (output/'frozen.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    started=time.perf_counter()
    proc=subprocess.run(command,input=''.join(json.dumps(j,ensure_ascii=False)+'\n' for j in jobs).encode(),capture_output=True,timeout=300)
    (output/'native.stdout.txt').write_bytes(proc.stdout);(output/'native.stderr.txt').write_bytes(proc.stderr)
    if proc.returncode:raise RuntimeError('native probe failed; inspect native.stderr.txt')
    native_ms=(time.perf_counter()-started)*1000
    for j in jobs:inspect_wav(Path(j['output_file']))
    identical=digest(repeat)==digest(sources['phone'][0])
    if not identical:raise RuntimeError('zero-noise repeated source is not deterministic; do not claim controlled comparison')
    rows=[]
    for kind,plan in plans.items():
        full,parts=sources[kind]
        for name,ratio in [('A',None),('B',1),('C',1.35),('D',1.15)]:
            f=audio/f'{kind}-{name}.wav';start=time.perf_counter()
            if ratio is None:shutil.copyfile(full,f);apply_pcm_gain(f,.75);edits=[]
            else:edits=join(parts,plan['units'],f,ratio)
            rows.append({'case':kind,'candidate':name,'audio':f.relative_to(output).as_posix(),
                'sha256':digest(f),'postprocessing_ms':round((time.perf_counter()-start)*1000,3),
                'base_files_sha256':{p.relative_to(output).as_posix():digest(p) for p in ([full] if ratio is None else parts)},
                'units':edits,**inspect_wav(f)})
    # The pinned native phonemizer shows frontend symbols, not measured F0 or correctness.
    phonemizer=executable.with_name('piper_phonemize')
    texts=list(dict.fromkeys(['九','三','点','分','步','单','置']+[j['text'] for j in jobs]))
    if phonemizer.is_file():
        ph=subprocess.run([str(phonemizer),'-l','cmn','--espeak_data',str(espeak_data)],
            input=('\n'.join(texts)+'\n').encode(),capture_output=True,timeout=60)
        (output/'phonemizer.stdout.jsonl').write_bytes(ph.stdout);(output/'phonemizer.stderr.txt').write_bytes(ph.stderr)
        (output/'phonemizer-inputs.json').write_text(json.dumps(texts,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        phoneme_status=ph.returncode
    else:phoneme_status='unavailable'
    report={'native_batch_ms':round(native_ms,3),'native_files':len(jobs),'repeat_control_identical':identical,
        'comparison_wav':len(rows),'phonemizer_exit_code':phoneme_status,'runs':rows,
        'naturalness_improved':None,'tone_corrected':None,'physical_pi':False,'human_participants':0,
        'limits':'A vs B is a segmentation/context diagnostic. B/C/D share exact PCM and pauses. No human scores, no production-default change.'}
    (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>声调与变速对照试听</title><style>body{font:16px sans-serif;max-width:1000px;margin:30px auto}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd}audio{max-width:220px}</style><h1>声调与变速对照试听</h1><p>这是发音问题排查，不是盲听准确率测试。请重点听九、三、点、分、步、单、置，记录具体音频和异常字。A为整句原速，B为分块原速，C为原1.35倍时长，D为温和1.15倍时长。B/C/D来自同一份原始PCM，停顿完全相同。使用零噪声推理作控制，与原上线设置不同。</p>']
    for kind,plan in plans.items():
        html.append('<h2>'+plan['source_text']+'</h2><table><tr><th>条件</th><th>试听</th></tr>')
        for r in rows:
            if r['case']==kind:html.append(f'<tr><td>{r["candidate"]}</td><td><audio controls preload="none" src="{r["audio"]}"></audio></td></tr>')
        html.append('</table>')
    html.append('<p>若B已读错而C/D相似，优先排查分块上下文或原音色。若主要在C/D变差，优先排查变速。请勿仅凭试听猜测记录替代正式评分。</p></html>')
    (output/'试听对照.html').write_text(''.join(html),encoding='utf-8')
    return {k:v for k,v in report.items() if k!='runs'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--executable',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--config',type=Path);p.add_argument('--espeak-data',type=Path)
    a=p.parse_args();a.executable=a.executable.resolve();a.model=a.model.resolve()
    print(json.dumps(run(a.output.resolve(),a.executable,a.model,a.config.resolve() if a.config else Path(str(a.model)+'.json'),
        a.espeak_data.resolve() if a.espeak_data else a.executable.parent/'espeak-ng-data'),ensure_ascii=True))
