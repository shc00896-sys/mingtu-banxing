"""Small mono PCM16 WSOLA duration editor; no resampling or new ML weights.

This is a standard signal-processing building block, not a replication of the
2026 paper's MatchaTTS/phoneme-context algorithm. Human quality remains untested.
"""
import array
import hashlib
import math
import sys
import time
import wave

VERSION = 'pcm16-wsola-v1'


def stretch_pcm(raw, sample_rate, ratio):
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 1 <= ratio <= 2:
        raise ValueError('stretch ratio must be finite and in [1,2]')
    if not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 48000 or len(raw) % 2:
        raise ValueError('WSOLA requires bounded-rate PCM16 samples')
    if not raw:
        raise ValueError('cannot stretch empty PCM')
    if ratio == 1:
        return raw
    signal = array.array('h', raw)
    if sys.byteorder != 'little':
        signal.byteswap()
    n = len(signal)
    if n > sample_rate*120:
        raise ValueError('WSOLA unit exceeds 120 seconds')
    window = max(32, round(sample_rate*.02)//2*2)
    hop, search = window//2, max(8, round(sample_rate*.005))
    target = round(n*ratio)
    if n < window:
        raise ValueError('keyword unit shorter than the WSOLA analysis window')
    samples = signal.tolist()+[0]*(window*2)
    output = array.array('d', [0.0])*(target+window)
    weight = array.array('d', [0.0])*(target+window)
    taper = [.5-.5*math.cos(2*math.pi*(j+.5)/window) for j in range(window)]
    previous = 0
    for position in range(0, target, hop):
        expected = min(n-1, round(position/ratio))
        chosen = expected
        if position and expected < n-window:
            # Match the previous window's tail, sampling every fourth value.
            reference = [samples[previous+hop+j] for j in range(0,hop,4)]
            if sum(x*x for x in reference) > 256*len(reference):
                left, right = max(previous+1, expected-search), min(n-window, expected+search)
                def score(start):
                    values = [samples[start+j] for j in range(0,hop,4)]
                    return sum(a*b for a,b in zip(reference,values))/math.sqrt(max(1,sum(x*x for x in values)))
                if left <= right:
                    coarse = range(left, right+1, 8)
                    chosen = max(coarse, key=score)
                    chosen = max(range(max(left,chosen-7),min(right,chosen+7)+1),key=score)
        for j, w in enumerate(taper):
            output[position+j] += samples[chosen+j]*w
            weight[position+j] += w
        previous = chosen
    result = array.array('h', (max(-32768,min(32767,round(output[i]/weight[i]))) if weight[i] else 0 for i in range(target)))
    if sys.byteorder != 'little':
        result.byteswap()
    return result.tobytes()


def stretch_wav(source, destination, ratio):
    started = time.perf_counter()
    with wave.open(str(source), 'rb') as f:
        if (f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (1,2,'NONE'):
            raise ValueError('WSOLA requires mono PCM16 WAV')
        rate, frames = f.getframerate(), f.getnframes()
        pcm = f.readframes(frames)
    if len(pcm) != frames*2:
        raise ValueError('truncated WSOLA input')
    transformed = stretch_pcm(pcm, rate, ratio)
    with wave.open(str(destination), 'wb') as f:
        f.setparams((1,2,rate,0,'NONE','not compressed'))
        f.writeframes(transformed)
    return {'duration_editor': VERSION, 'stretch_ratio': ratio, 'unstretched_frames': frames,
            'unstretched_pcm_sha256': hashlib.sha256(pcm).hexdigest(),
            'stretched_frames': len(transformed)//2,
            'stretch_ms': round((time.perf_counter()-started)*1000,3)}
