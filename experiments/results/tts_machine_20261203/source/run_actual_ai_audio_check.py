"""Actual offline ASR of returned TTS audio; no human listening scores."""
import hashlib
import json
import platform
import sys
import time
import unicodedata
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT=Path(__file__).resolve().parents[1]
B_ROOT=ROOT/'tmp/b-asr-for-tts'
sys.path.insert(0,str(B_ROOT))
from asr.recognize import WenetRecognizer


def normalized(text,digits=False):
    text=unicodedata.normalize('NFKC',text).casefold()
    if digits:
        text=text.translate(str.maketrans('0123456789幺〇','零一二三四五六七八九一零'))
    return ''.join(c for c in text if unicodedata.category(c)[0] in {'L','N'})


def edit_distance(reference,hypothesis):
    previous=list(range(len(hypothesis)+1))
    for i,a in enumerate(reference,1):
        current=[i]
        for j,b in enumerate(hypothesis,1):
            current.append(min(previous[j]+1,current[j-1]+1,previous[j-1]+(a!=b)))
        previous=current
    return previous[-1]


def main():
    out=ROOT/'output/tts-machine-audio-check-20261203'
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Existing results preserved; choose a new run directory')
    (out/'resampled-16k').mkdir(parents=True)
    source=ROOT/'output/pi-piper-imported-20261203/files/output/pi-piper-armhf-01/evaluation/results.json'
    source_report=json.loads(source.read_text(encoding='utf-8'))
    s1=ROOT/'speech/语音识别/wenet_expri/examples/s1'
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sys.stdout.reconfigure(encoding='utf-8')
    report={'scope':'offline machine ASR round trip of actual Pi TTS files; not human listening',
             'measured_at_utc':datetime.now(timezone.utc).isoformat(),
             'python':platform.python_version(),'platform':platform.platform(),
             'torch':torch.__version__,'torchaudio':torchaudio.__version__,
             'asr_source_commit':'c146b27269f971ea156b48d2b31fb992bade8a4f',
             'asr_decoder':'attention','cpu_threads':2,'cpu_interop_threads':1,
             'reference_or_grammar_supplied_to_decoder':False,
             'source_results_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'asr_weights_sha256':hashlib.sha256((s1/'pkd/avg_20.pt').read_bytes()).hexdigest(),
             'asr_config_sha256':hashlib.sha256((s1/'pkd/train.yaml').read_bytes()).hexdigest(),
             'asr_vocab_sha256':hashlib.sha256((s1/'data/lang_char.txt').read_bytes()).hexdigest(),
             'human_participant_count':0,'human_clarity_score':None,
             'normalization':'NFKC, casefold, retain Unicode letters and numbers; second metric also maps Arabic digits to Chinese single digits and 幺/〇 to 一/零',
             'resampling':'torchaudio.functional.resample, sinc_interp_hann, lowpass_filter_width=6, rolloff=0.99; round and clip to PCM16',
             'runs':[]}
    started=time.perf_counter()
    recognizer=WenetRecognizer(s1)
    report['asr_model_load_ms']=round((time.perf_counter()-started)*1000,3)
    print('ASR model loaded',report['asr_model_load_ms'],'ms',flush=True)
    for number,row in enumerate(source_report['runs'],1):
        audio=(source.parent/row['audio']).resolve()
        assert hashlib.sha256(audio.read_bytes()).hexdigest()==row['sha256']
        with wave.open(str(audio),'rb') as wav:
            assert wav.getnchannels()==1 and wav.getsampwidth()==2
            original_rate=wav.getframerate()
            pcm=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').copy()
        resampled=torchaudio.functional.resample(torch.from_numpy(pcm.astype(np.float32)),original_rate,16000,
                     lowpass_filter_width=6,rolloff=0.99,resampling_method='sinc_interp_hann').numpy()
        clipped=int(np.count_nonzero((resampled<-32768)|(resampled>32767)))
        pcm16=np.clip(np.rint(resampled),-32768,32767).astype('<i2')
        derived=out/'resampled-16k'/f"{row['case_id']}-{row['condition']}.wav"
        with wave.open(str(derived),'wb') as wav:
            wav.setparams((1,2,16000,0,'NONE','not compressed'))
            wav.writeframes(pcm16.tobytes())
        # Reference is not passed to the recognizer. Compare only after decoding.
        event=recognizer.recognize_wav(derived,f"machine-{number:02}",decoder='attention')
        reference=''.join(segment['text'] for segment in row['segments'])
        hypothesis=event.get('text','')
        record={'case_id':row['case_id'],'condition':row['condition'],
                 'audio':row['audio'],'original_audio_sha256':row['sha256'],
                 'original_sample_rate':original_rate,'duration_s':row['duration_s'],
                 'derived_audio':str(derived.relative_to(out)).replace('\\','/'),
                 'derived_audio_sha256':hashlib.sha256(derived.read_bytes()).hexdigest(),
                 'resample_clipped_samples':clipped,'assessment_type':'machine_asr',
                 'status':event['status'],'recognized_text':hypothesis,
                 'reference_text':reference,'asr_ms':event['asr_ms'],
                 'clarity_1_to_5':None,'human_participant_id':None}
        if 'error' in event:
            record['error']=event['error']
        for name,digit_mode in [('strict',False),('digit_normalized',True)]:
            ref,hyp=normalized(reference,digit_mode),normalized(hypothesis,digit_mode)
            record[name+'_reference']=ref
            record[name+'_hypothesis']=hyp
            record[name+'_reference_length']=len(ref)
            errors=edit_distance(ref,hyp) if event['status']=='ok' else None
            record[name+'_edit_distance']=errors
            record[name+'_cer']=errors/len(ref) if errors is not None and ref else None
        report['runs'].append(record)
        (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(number,row['case_id'],row['condition'],event['status'],hypothesis,flush=True)
    print('Complete:',len(report['runs']),'machine records; no human clarity scores',flush=True)


if __name__=='__main__':
    main()
