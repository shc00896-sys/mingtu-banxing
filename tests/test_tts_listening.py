import csv
import tempfile
import unittest
from pathlib import Path

from tts.score_listening import score


class ListeningTest(unittest.TestCase):
    def files(self, folder, rows):
        key, responses = Path(folder) / "key.csv", Path(folder) / "responses.csv"
        key.write_text("case_id,targets\nlist,钥匙|水杯\n", encoding="utf-8")
        with responses.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["participant_id", "case_id", "condition", "heard_items", "clarity_1_to_5"])
            writer.writerows(rows)
        return responses, key

    def test_empty_form_is_not_a_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            result = score(*self.files(folder, []))
            self.assertEqual(result["status"], "not_measured")
            self.assertEqual(result["participant_count"], 0)
            self.assertIsNone(result["conditions"]["raw-normal"]["recall_accuracy"])

    def test_scores_only_actual_exact_target_responses(self):
        with tempfile.TemporaryDirectory() as folder:
            result = score(*self.files(folder, [["test-only", "list", "raw-normal", "钥匙|雨伞", "3"]]))
            self.assertEqual(result["conditions"]["raw-normal"]["recall_accuracy"], 0.5)
            self.assertEqual(result["conditions"]["raw-normal"]["mean_clarity"], 3)
            self.assertIsNone(result["conditions"]["optimized-slow"]["mean_clarity"])

    def test_duplicate_responses_are_not_double_counted(self):
        row = ["test-only", "list", "raw-normal", "钥匙", "3"]
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            score(*self.files(folder, [row, row]))


if __name__ == "__main__":
    unittest.main()
