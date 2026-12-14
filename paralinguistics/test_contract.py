"""C -> D 接口契约：锁定字段、取值范围与共享阈值。

D 岗（dialogue/README.md「C 岗感知字段」）和 B 岗的联调都依赖这几个字段，
这里用仓库里真实推理得到的样例把它们固定下来，字段改动会直接让测试失败。
"""

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "data/paralinguistics/perception_cases.jsonl"

PERCEPTION_KEYS = {
    "emotion",
    "emotion_confidence",
    "speaker",
    "speaker_confidence",
    "model_emotion",
    "latency_ms",
}

# D 岗 README 里的默认阈值（文本联调暂定值，实机接入时两边一起改）
EXPECTED_EMOTION_THRESHOLD = 0.75
EXPECTED_SPEAKER_THRESHOLD = 0.85

# D 的温和分支认这些标签；C 目前输出 emotion2vec 的九类，焦虑会落到 sad
EMOTIONS_ALLOWED = {
    "neutral", "happy", "sad", "angry", "fearful", "fear", "anxious",
    "frustrated", "disgusted", "surprised", "other", "unknown",
}


class PerceptionFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE.is_file():
            raise unittest.SkipTest(f"缺少样例文件 {FIXTURE}")
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
        cls.header = rows[0]
        cls.cases = rows[1:]

    def test_fixture_records_thresholds(self):
        self.assertEqual(self.header["_thresholds"]["emotion"], EXPECTED_EMOTION_THRESHOLD)
        self.assertEqual(self.header["_thresholds"]["speaker"], EXPECTED_SPEAKER_THRESHOLD)

    def test_contract_fields_and_ranges(self):
        self.assertGreater(len(self.cases), 0, "样例为空")
        for row in self.cases:
            perception = row["perception"]
            self.assertEqual(set(perception), PERCEPTION_KEYS, f"{row['wav']} 字段不符")
            self.assertIn(perception["emotion"], EMOTIONS_ALLOWED, row["wav"])

            emotion_confidence = perception["emotion_confidence"]
            self.assertTrue(emotion_confidence is None or 0.0 <= emotion_confidence <= 1.0,
                            f"{row['wav']} emotion_confidence 越界")

            speaker_confidence = perception["speaker_confidence"]
            self.assertTrue(speaker_confidence is None or 0.0 <= speaker_confidence <= 1.0,
                            f"{row['wav']} speaker_confidence 越界")

            # unknown 的两种情况：低置信度回退，或未登记说话人
            if perception["emotion"] == "unknown":
                self.assertLess(emotion_confidence or 0.0, EXPECTED_EMOTION_THRESHOLD,
                                f"{row['wav']} unknown 但分数过高")
            if perception["speaker"] == "unknown":
                self.assertTrue(
                    speaker_confidence is None or speaker_confidence < EXPECTED_SPEAKER_THRESHOLD,
                    f"{row['wav']} unknown 但说话人分数过高",
                )
            self.assertGreater(perception["latency_ms"], 0.0)

    def test_registered_speakers_are_pseudonymous_ids(self):
        for row in self.cases:
            speaker = row["perception"]["speaker"]
            self.assertTrue(speaker == "unknown" or speaker.islower() or speaker.startswith("S"),
                            f"{row['wav']} 说话人应使用登记编号而不是真实姓名")

    def test_same_sentence_two_tones_are_covered(self):
        names = {row["wav"] for row in self.cases}
        self.assertIn("calm.wav", names)
        self.assertIn("anxious.wav", names)
        by_name = {row["wav"]: row["perception"] for row in self.cases}
        # 平静与焦急应该给出不同策略：一个中性/正常，一个温和/慢速
        self.assertNotEqual(by_name["calm.wav"]["emotion"], by_name["anxious.wav"]["emotion"])


if __name__ == "__main__":
    unittest.main()
