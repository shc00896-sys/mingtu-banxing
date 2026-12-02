import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from dialogue import DialogueEngine
from dialogue.__main__ import run

ROOT = Path(__file__).resolve().parents[1]


class DialogueCliTest(unittest.TestCase):
    def test_integration_fixture_through_real_module_entrypoint(self):
        process = subprocess.run(
            [sys.executable, "-B", "-m", "dialogue", "dialogue/integration_demo.jsonl"],
            cwd=ROOT, capture_output=True, encoding="utf-8", check=True,
        )
        turns = [json.loads(line) for line in process.stdout.splitlines()]
        self.assertEqual(len(turns), 18)
        self.assertEqual(len({turn["turn_id"] for turn in turns}), 18)
        self.assertEqual(turns[4]["checklist"], ["雨伞"])
        self.assertEqual(turns[5]["status"], "clarify")
        self.assertEqual(turns[6]["asr_status"], "timeout")
        self.assertEqual(turns[6]["checklist"], ["雨伞"])
        self.assertEqual(turns[8]["repeat_text"], "清单里有雨伞。")
        self.assertEqual(turns[8]["speech_rate"], "slow")
        self.assertIsNone(turns[9]["checklist"])
        self.assertEqual(turns[10]["faq"]["id"], "home-keys")
        self.assertEqual(turns[11]["reply_style"], "neutral")
        self.assertEqual(turns[12]["reply_style"], "gentle")
        self.assertEqual(turns[13]["repeat_text"], turns[12]["reply_text"])
        self.assertEqual(turns[13]["speech_rate"], "slow")
        self.assertEqual(turns[14]["speech_rate"], "normal")
        self.assertEqual(turns[15]["status"], "clarify")
        self.assertEqual(turns[16]["asr_status"], "no_speech")
        self.assertEqual(turns[17]["action"], "stop")
        self.assertTrue(all(turn["dialogue_ms"] >= 0 for turn in turns))

    def test_malformed_json_reports_line_and_stops_without_traceback(self):
        output, errors = io.StringIO(), io.StringIO()
        engine = DialogueEngine()
        with redirect_stdout(output), redirect_stderr(errors):
            code = run(engine, io.StringIO('\n{"session_id":"s","text":"创建清单"}\n[]\n'))
        self.assertEqual(code, 2)
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        self.assertIn("Line 3", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())
        self.assertEqual(engine.sessions["s"].checklist, [])


if __name__ == "__main__":
    unittest.main()
