import hashlib
import json
import tempfile
import unittest
import wave
from collections import Counter
from pathlib import Path

from experiments.final_tts_20261213.build_cases import build
from experiments.final_tts_20261213.listening import CONDITIONS,assignments,prepare
from experiments.final_tts_20261213.score import submitted,summarize


class FinalListeningTest(unittest.TestCase):
    def test_assignments_cover_all_conditions_without_repeating_a_case(self):
        cases=build('test');forms=assignments(cases)
        for form in forms:
            self.assertEqual(len({r['case_id'] for r in form}),24)
            self.assertEqual(set(Counter(r['condition'] for r in form).values()),{6})
        for case in cases:
            self.assertEqual({r['condition'] for f in forms for r in f if r['case_id']==case['id']},set(CONDITIONS))
        self.assertFalse({r['text'] for r in cases}&{r['text'] for r in build('development')})

    def packet(self,root):
        # Deliberately synthetic unit fixtures; never used as project audio/results.
        cases=build('test');source=root/'unit-fixture.wav'
        with wave.open(str(source),'wb') as f:
            f.setparams((1,2,22050,0,'NONE','not compressed'));f.writeframes(b'\x01\0'*100)
        sha=hashlib.sha256(source.read_bytes()).hexdigest()
        cp=root/'cases.jsonl';cp.write_text(''.join(json.dumps(c)+'\n' for c in cases),encoding='utf-8')
        rp=root/'results.json';rp.write_text(json.dumps({'runs':[{'case_id':c['id'],'condition':cond,'audio':source.name,'sha256':sha} for c in cases for cond in CONDITIONS]}),encoding='utf-8')
        out=root/'packet';prepare(cp,rp,out)
        key=json.loads((out/'private/answer-key.json').read_text(encoding='utf-8'))
        return out,key

    def test_public_pages_do_not_include_answers_and_blank_forms_score_null(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out,key=self.packet(root)
            for p in (out/'public').glob('form-*.html'):
                text=p.read_text(encoding='utf-8')
                self.assertNotIn('targets',text)
                self.assertNotIn('15973840123',text)
                self.assertIn('first_pass_submitted',text)
                self.assertIn('下载我的记录',text)
            rows=submitted([out/'public/form-1.jsonl'],key)
            result=summarize(rows,key)
            self.assertEqual(result['status'],'not_measured')
            self.assertEqual(result['participants'],0)
            self.assertTrue(all(r['clarity_mean'] is None and r['participant_macro_slot_recall'] is None for r in result['conditions'].values()))

    def test_real_record_schema_and_manual_coding_preserve_original_rating(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out,key=self.packet(root)
            r=json.loads((out/'public/form-1.jsonl').read_text(encoding='utf-8').splitlines()[0])
            r.update(participant_id='UNIT_FIXTURE',verbatim_response='unit test response only',clarity_1_to_5=2,
                     additional_plays=1,first_pass_submitted=True,first_listen_completed=True)
            path=root/'unit-response.jsonl';path.write_text(json.dumps(r)+'\n',encoding='utf-8')
            rows=submitted([path],key);unscored=summarize(rows,key)
            self.assertEqual(unscored['status'],'needs_manual_slot_coding')
            row=rows[0];case=next(c for c in key['cases'] if c['id']==row['case_id'])
            coding={'participant_id':row['participant_id'],'clip':row['clip_name'],'verbatim_response':row['verbatim_response'],
                    'slot_correct':[True]*len(case['targets']),'order_correct':True,'extra_items':0}
            scored=summarize(rows,key,[coding]);value=scored['conditions'][row['condition']]
            self.assertEqual(value['participant_macro_slot_recall'],1)
            self.assertEqual(value['clarity_mean'],2)
            with self.assertRaises(ValueError):summarize(rows,key,[{**coding,'verbatim_response':'modified answer'}])
            with self.assertRaises(ValueError):submitted([path,path],key)
            for bad in [{'audio_sha256':'bad'},{'clarity_1_to_5':True},{'clarity_1_to_5':6},{'first_listen_completed':False},{'trial':0},{'trial':2}]:
                path.write_text(json.dumps({**r,**bad})+'\n',encoding='utf-8')
                with self.assertRaises(ValueError):submitted([path],key)
