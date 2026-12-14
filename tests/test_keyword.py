import array
import hashlib
import math
import tempfile
import unittest
import wave
from unittest.mock import patch
from pathlib import Path

from tts import SpeechSynthesizer
from tts.keyword import spoken_time
from tts.stretch import stretch_pcm, StretchCache, stretch_wav
from tts.task_plan import make_plan, task_units
from test_task_prosody import Predictor


class ToneBackend:
    name = 'tone-unit-fixture-not-experiment-audio'
    def __init__(self):self.calls=[]
    def synthesize_scaled_batch(self, segments, folder, scale):
        self.calls.append((scale,[s['text'] for s in segments]))
        for i,s in enumerate(segments):
            n=max(2205,len(s['text'])*800)
            raw=array.array('h',(round(7000*math.sin(2*math.pi*220*j/22050)) for j in range(n))).tobytes()
            with wave.open(str(folder/f'part-{i}.wav'),'wb') as f:
                f.setparams((1,2,22050,0,'NONE','not compressed'));f.writeframes(raw)
        return [{'length_scale':scale,'voice':'unit-fixture'} for s in segments]


class KeywordTest(unittest.TestCase):
    def test_time_readout_range_and_identifiable_target(self):
        self.assertEqual(spoken_time('取件09:05，截止15:40，开始00:00。'),'取件九点零五分，截止十五点四十分，开始零点整。')
        for s in ['25:00','12:60']:
            with self.assertRaises(ValueError):spoken_time(s)
        text,kind,units=task_units('取件时间是09:05，请记住。','time')
        self.assertEqual(kind,'time')
        self.assertEqual(''.join(u['text'] for u in units),text)
        self.assertEqual([u['text'] for u in units if u['critical']],['九点零五分'])

    def test_keyword_and_ablation_have_identical_text_boundaries_and_pauses(self):
        raw='第一步，打开语音菜单。第二步，保存设置。'
        a=make_plan(raw,task_type='steps',policy='keyword',predictor=Predictor())
        b=make_plan(raw,task_type='steps',policy='keyword-no-stretch',predictor=Predictor())
        self.assertEqual(a['render_method'],'wsola-v1')
        for x,y in zip(a['units'],b['units']):
            for key in ['unit_id','text','pause_ms','start_char','end_char']:self.assertEqual(x[key],y[key])
            self.assertEqual(x['scale'],1.35 if x['critical'] else 1)
            self.assertEqual(y['scale'],1)
        self.assertEqual(''.join(u['text'] for u in a['units']),a['normalized_text'])
        self.assertEqual([u['unit_id'] for u in a['units'] if u['critical']],['step-1','step-2'])

    def test_slow_choice_and_infeasible_budget_do_not_remove_words(self):
        p=make_plan('清单里有钥匙、水杯。',policy='keyword',base_rate='slow',budget_s=.1,predictor=Predictor())
        self.assertFalse(p['budget_feasible_on_prediction'])
        self.assertTrue(all(u['scale']==2 for u in p['units']))
        self.assertEqual(''.join(u['text'] for u in p['units']),p['normalized_text'])

    def test_wsola_exact_duration_identity_and_pitch_on_known_tone(self):
        sr=16000
        raw=array.array('h',(round(9000*math.sin(2*math.pi*220*j/sr)) for j in range(sr))).tobytes()
        self.assertEqual(stretch_pcm(raw,sr,1),raw)
        for ratio in [1.35,2]:
            result=stretch_pcm(raw,sr,ratio)
            self.assertEqual(len(result)//2,round(sr*ratio))
            values=array.array('h',result)
            lo,hi=len(values)//5,len(values)*4//5
            crossings=sum(values[i]<=0<values[i+1] for i in range(lo,hi-1))
            self.assertAlmostEqual(crossings/((hi-lo)/sr),220,delta=5)
            self.assertLessEqual(max(abs(x) for x in values),9001)
        for ratio in [True,0,.9,2.1,float('nan'),float('inf'),'1.35']:
            with self.assertRaises(ValueError):stretch_pcm(raw,sr,ratio)
        with self.assertRaises(ValueError):stretch_pcm(b'\0',sr,1.35)

    def test_one_native_group_and_cached_replay_keeps_same_processed_pcm(self):
        with tempfile.TemporaryDirectory() as d:
            backend=ToneBackend()
            e=SpeechSynthesizer(d,backend=backend,cache_size=16,pcm_gain=.75)
            a=e.synthesize_task('清单里有钥匙、水杯、雨伞。',policy='keyword',session_id='s',turn_id='one')
            self.assertEqual(a['status'],'ok',a.get('error'))
            self.assertEqual(len(backend.calls),1)
            self.assertEqual(backend.calls[0][0],1)
            b=e.repeat_units(session_id='s',source_turn_id='one',unit_ids=['item-2'],turn_id='two')
            self.assertEqual(b['status'],'ok')
            self.assertEqual(b['cache_misses'],0)
            self.assertEqual(b['stretch_cache_hits'],1)
            self.assertEqual(b['units'][0]['stretch_ms'],0)
            self.assertEqual(len(backend.calls),1)
            u=next(u for u in a['units'] if u['unit_id']=='item-2')
            with wave.open(a['audio'],'rb') as f:
                f.setpos(u['start_frame']);piece=f.readframes(u['content_end_frame']-u['start_frame'])
            with wave.open(b['audio'],'rb') as f:self.assertEqual(piece,f.readframes(f.getnframes()))
            self.assertEqual(hashlib.sha256(Path(b['audio']).read_bytes()).hexdigest(),b['sha256'])

    def test_warm_keyword_and_replay_skip_dsp_without_changing_pcm(self):
        with tempfile.TemporaryDirectory() as d:
            backend=ToneBackend();e=SpeechSynthesizer(d,backend=backend,cache_size=16)
            with patch('tts.stretch.stretch_wav',wraps=stretch_wav) as edit:
                a=e.synthesize_task('取件时间是09:05，请记住。',policy='keyword',session_id='s',turn_id='cold')
                calls=edit.call_count
                b=e.synthesize_task('取件时间是09:05，请记住。',policy='keyword',session_id='s',turn_id='warm')
                self.assertEqual((a['status'],b['status']),('ok','ok'))
                self.assertGreater(calls,0);self.assertEqual(edit.call_count,calls)
                self.assertEqual(a['sha256'],b['sha256'])
                self.assertEqual(b['stretch_cache_hits'],len(b['units']))
                self.assertLessEqual(e._task_renderer.keyword_cache.max_bytes+e._task_renderer.stretch_cache.max_bytes,8*1024*1024)

    def test_editor_cache_distinguishes_ratio_source_and_evicts_by_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);backend=ToneBackend()
            backend.synthesize_scaled_batch([{'text':'九点零五分'}],folder,1)
            source=folder/'part-0.wav';dest=folder/'edited.wav'
            cache=StretchCache(2,max_bytes=20000)
            a=cache.render(source,dest,1.15);self.assertFalse(a['stretch_cache_hit'])
            b=cache.render(source,dest,1.15);self.assertTrue(b['stretch_cache_hit'])
            c=cache.render(source,dest,1.35);self.assertFalse(c['stretch_cache_hit'])
            self.assertLessEqual(cache.bytes_used,20000)
            self.assertFalse(cache.render(source,dest,1.15)['stretch_cache_hit'])
            backend.synthesize_scaled_batch([{'text':'九点零五分整'}],folder,1)
            self.assertFalse(cache.render(source,dest,1.35)['stretch_cache_hit'])

    def test_disabled_editor_cache_retains_nothing_and_invalid_input_not_cached(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ToneBackend().synthesize_scaled_batch([{'text':'九点'}],p,1)
            cache=StretchCache(0)
            for _ in range(2):self.assertFalse(cache.render(p/'part-0.wav',p/'out.wav',1.35)['stretch_cache_hit'])
            self.assertEqual(cache.bytes_used,0)
            cache=StretchCache(2);cache.render(p/'part-0.wav',p/'out.wav',1)
            for ratio in [True,float('nan'),0,2.1]:
                with self.assertRaises(ValueError):cache.render(p/'part-0.wav',p/'out.wav',ratio)
            cache=StretchCache(2);(p/'bad.wav').write_bytes(b'not a wave')
            with self.assertRaises((wave.Error,EOFError)):cache.render(p/'bad.wav',p/'out.wav',1.35)
            self.assertEqual(cache.bytes_used,0)
