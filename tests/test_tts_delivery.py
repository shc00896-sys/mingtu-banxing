import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tts import SpeechSynthesizer
from tts.evaluate import evaluate
from tts.prepare_listening import build_packet
from tts.score_listening import score
from tts.text import normalize
from test_tts import FakeBackend


class DeliveryTest(unittest.TestCase):
    def test_service_number_next_to_chinese_is_spoken_digit_by_digit(self):
        self.assertEqual(normalize("请通过铁路12306预约。"), "请通过铁路一 二 三 零 六预约。")
        for text in ("编号ID12306A", "版本3.12306", "编号ID13800138000A", "2026年"):
            self.assertEqual(normalize(text), text)

    def test_evaluation_cannot_overwrite_completed_or_empty_forms(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            form = target / "listening_responses.csv"
            form.write_text("participant_id,heard_items\nP01,帽子\n", encoding="utf-8")
            before = form.read_bytes()
            with self.assertRaisesRegex(ValueError, "new or empty"):
                evaluate(target)
            self.assertEqual(form.read_bytes(), before)

    def source(self, root):
        root.mkdir()
        result = SpeechSynthesizer(root / "audio", backend=FakeBackend()).synthesize("测试文本")
        result.update({"case_id": "test", "condition": "raw-normal"})
        result["audio"] = str(Path(result["audio"]).relative_to(root.resolve()))
        (root / "results.json").write_text(json.dumps({"runs": [result]}), encoding="utf-8")
        (root / "answer_key.csv").write_text("case_id,targets\ntest,帽子|车票\n", encoding="utf-8")
        return root / "results.json"

    def test_public_packet_contains_no_answers_and_unfilled_rows_are_not_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.source(root / "source")
            destination = root / "packet"
            manifest = build_packet(source, destination, forms=3)
            self.assertEqual(manifest["actual_participants"], 0)
            self.assertEqual(manifest["prepared_forms"], 3)
            with zipfile.ZipFile(destination / "public-listening.zip") as archive:
                names = archive.namelist()
                self.assertFalse(any("key" in x or "private" in x for x in names))
                form = archive.read("form-01.csv").decode("utf-8-sig")
                self.assertNotIn("condition", form)
                self.assertNotIn("case_id", form)
            result = score(destination / "public/form-01.csv", destination / "private/answer_key.csv",
                           blind_key=destination / "private/clip_key.csv")
            self.assertEqual(result["status"], "not_measured")
            self.assertEqual(result["participant_count"], 0)
            self.assertEqual(result["response_count"], 0)

    def test_completed_anonymous_form_uses_private_key_for_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.source(root / "source")
            destination = root / "packet"
            build_packet(source, destination, forms=1)
            form = destination / "public/form-01.csv"
            with form.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            rows[0].update(heard_items="帽子", clarity_1_to_5="3")
            with form.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            result = score(form, destination / "private/answer_key.csv",
                           blind_key=destination / "private/clip_key.csv", participant_id="unit-test-only")
            self.assertEqual(result["conditions"]["raw-normal"]["recall_accuracy"], 0.5)
            self.assertEqual(result["participant_count"], 1)

    def test_audio_hash_failure_stops_packet_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.source(root / "source")
            row = json.loads(source.read_text())["runs"][0]
            (source.parent / row["audio"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                build_packet(source, root / "packet")
            self.assertFalse((root / "packet").exists())

    def test_forms_from_a_different_audio_run_cannot_use_the_wrong_key(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = self.source(root / "first")
            second = self.source(root / "second")
            build_packet(first, root / "one")
            build_packet(second, root / "two")
            with self.assertRaisesRegex(ValueError, "study_id"):
                score(root / "one/public/form-01.csv",root / "two/private/answer_key.csv",
                      blind_key=root / "two/private/clip_key.csv")

    def test_legacy_anonymous_forms_and_keys_remain_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "answers.csv").write_text("case_id,targets\ntest,帽子\n",encoding="utf-8")
            (root / "key.csv").write_text("clip_id,case_id,condition\nC001,test,raw-normal\n",encoding="utf-8")
            (root / "form.csv").write_text("participant_id,clip_id,heard_items,clarity_1_to_5\nP01,C001,帽子,4\n",encoding="utf-8")
            row=score(root / "form.csv",root / "answers.csv",blind_key=root / "key.csv")
            self.assertEqual(row["status"],"scored")
            self.assertIsNone(row["study_id"])


if __name__ == "__main__":
    unittest.main()
