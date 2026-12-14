import hashlib
import json
import tempfile
import unittest
import wave
from collections import Counter
from pathlib import Path

from experiments.task_prosody.prepare_listening import CONDITIONS, assignments, prepare


class TaskListeningTest(unittest.TestCase):
    def cases(self):
        return [{'id': f'T{i:03}', 'question': '请复述物品。', 'targets': ['私有答案'],
                 'raw_text': '私有原文', 'text': '私有原文'} for i in range(30)]

    def test_forms_have_no_repeated_text_and_cover_each_condition_per_text(self):
        forms = assignments(self.cases())
        self.assertEqual(forms, assignments(self.cases()))
        for rows in forms:
            self.assertEqual(len({r['case_id'] for r in rows}), 30)
            self.assertLessEqual(max(Counter(r['condition'] for r in rows).values()), 8)
        for case in self.cases():
            self.assertEqual({r['condition'] for form in forms for r in form if r['case_id'] == case['id']}, set(CONDITIONS))

    def test_public_packet_has_only_blank_forms_and_verified_opaque_audio(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/'unit-fixture.wav'
            with wave.open(str(source), 'wb') as w:
                w.setparams((1, 2, 22050, 0, 'NONE', 'not compressed'))
                w.writeframes(b'\0\0'*100)
            cases_path = root/'cases.jsonl'
            cases_path.write_text(''.join(json.dumps(c)+'\n' for c in self.cases()), encoding='utf-8')
            runs = [{'case_id': c['id'], 'condition': cond, 'audio': source.name,
                     'sha256': hashlib.sha256(source.read_bytes()).hexdigest()} for c in self.cases() for cond in CONDITIONS]
            results = root/'results.json'
            results.write_text(json.dumps({'runs': runs}), encoding='utf-8')
            target = root/'packet'
            status = prepare(cases_path, results, target)
            self.assertEqual(status['participants_completed'], 0)
            self.assertIsNone(status['clarity_mean'])
            for form in (target/'public').glob('form-*.jsonl'):
                raw = form.read_text(encoding='utf-8')
                for hidden in [*CONDITIONS, '私有答案', '私有原文', 'targets', 'case_id']:
                    self.assertNotIn(hidden, raw)
                for r in map(json.loads, raw.splitlines()):
                    self.assertEqual(r['verbatim_response'], '')
                    self.assertIsNone(r['clarity_1_to_5'])
                    self.assertTrue((target/'public'/r['clip']).is_file())
            self.assertTrue((target/'private/answer-key.json').is_file())
            with self.assertRaises(ValueError):
                prepare(cases_path, results, target)
            runs[0]['sha256'] = 'wrong'
            results.write_text(json.dumps({'runs': runs}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                prepare(cases_path, results, root/'invalid')
