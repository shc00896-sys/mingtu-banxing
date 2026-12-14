import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
import torch
import whisper


def normalize(text):
    text=unicodedata.normalize('NFKC',text).casefold()
    text=text.translate(str.maketrans('0123456789幺〇','零一二三四五六七八九一零'))
    return ''.join(c for c in text if unicodedata.category(c)[0] in {'L','N'})


def distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(previous[j]+1,row[j-1]+1,previous[j-1]+(x!=y)))
        previous=row
    return previous[-1]


def main():
    root=Path(__file__).resolve().parents[1]
    source=root/'output/tts-machine-audio-check-20261203'
    wenet=json.loads((source/'results.json').read_text(encoding='utf-8'))
    assert len(wenet['runs'])==15
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261203)
    sys.stdout.reconfigure(encoding='utf-8')
    report={'scope':'independent local Whisper crosscheck; not a human listening study',
             'model':'base multilingual','package':importlib.metadata.version('openai-whisper'),
             'model_source':'https://github.com/openai/whisper','python':platform.python_version(),
             'device':'cpu','threads':2,'language':'zh','temperature':0,'beam_size':5,
             'condition_on_previous_text':False,'initial_prompt':None,
             'reference_or_keyword_prompt_supplied':False,'runs':[]}
    started=time.perf_counter()
    model=whisper.load_model('base',device='cpu',download_root=str(root/'tmp/whisper-models'))
    report['model_load_and_first_download_ms']=round((time.perf_counter()-started)*1000,3)
    report['model_weights_sha256']=hashlib.sha256((root/'tmp/whisper-models/base.pt').read_bytes()).hexdigest()
    print('Whisper loaded',flush=True)
    for number,row in enumerate(wenet['runs'],1):
        path=source/row['derived_audio']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['derived_audio_sha256']
        with wave.open(str(path),'rb') as audio:
            assert audio.getframerate()==16000 and audio.getnchannels()==1 and audio.getsampwidth()==2
            pcm=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype(np.float32)/32768
        started=time.perf_counter()
        result=model.transcribe(pcm,language='zh',task='transcribe',fp16=False,temperature=0.0,
             beam_size=5,condition_on_previous_text=False,initial_prompt=None,verbose=None,
             without_timestamps=True,word_timestamps=False)
        text=result['text'].strip()
        ref,hyp=normalize(row['reference_text']),normalize(text)
        errors=distance(ref,hyp)
        record={'case_id':row['case_id'],'condition':row['condition'],'recognized_text':text,
                 'asr_ms':round((time.perf_counter()-started)*1000,3),
                 'digit_normalized_reference':ref,'digit_normalized_hypothesis':hyp,
                 'digit_normalized_reference_length':len(ref),'digit_normalized_edit_distance':errors,
                 'digit_normalized_cer':errors/len(ref) if ref else None,
                 'clarity_1_to_5':None,'assessment_type':'machine_asr',
                 'original_audio_sha256':row['original_audio_sha256'],
                 'derived_audio_sha256':row['derived_audio_sha256']}
        report['runs'].append(record)
        (source/'whisper-results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(number,row['case_id'],row['condition'],text,flush=True)
    print('Completed 15 Whisper crosscheck records',flush=True)


if __name__=='__main__':
    main()
