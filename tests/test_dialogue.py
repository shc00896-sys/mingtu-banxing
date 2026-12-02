import unittest

from dialogue import DialogueEngine


class DialogueTest(unittest.TestCase):
    def setUp(self):
        self.engine = DialogueEngine()

    def say(self, text, session_id="demo"):
        return self.engine.handle_turn(session_id, text)

    def test_checklist_from_creation_to_finish(self):
        self.assertEqual(self.say("帮我准备明天去图书馆的出门清单")["checklist"], [])
        added = self.say("把水杯也加上")
        self.assertEqual(added["checklist"], ["水杯"])
        self.assertEqual(self.say("添加水杯")["checklist"], ["水杯"])
        self.assertEqual(self.say("把水杯换成雨伞")["checklist"], ["雨伞"])
        self.assertEqual(added["checklist"], ["水杯"])
        self.assertEqual(self.say("清单里有什么")["reply_text"], "清单里有雨伞。")
        self.assertIsNone(self.say("结束清单")["checklist"])
        self.assertEqual(self.say("把水杯也加上")["status"], "clarify")
        self.assertEqual(self.say("有导盲犬陪我坐高铁，进站出示哪些证件")["route"], "faq")

    def test_invalid_edits_leave_checklist_intact(self):
        self.say("帮我建个出门清单")
        self.say("添加水杯")
        for request in ("创建出门清单", "把它换成雨伞", "把钥匙换成雨伞", "添加雨伞和纸巾"):
            with self.subTest(request=request):
                result = self.say(request)
                self.assertEqual(result["status"], "clarify")
                self.assertEqual(result["checklist"], ["水杯"])

    def test_repeat_preserves_last_effective_reply_and_rate(self):
        self.assertEqual(self.say("重读")["status"], "clarify")
        success = self.say("帮我建个出门清单")
        self.assertEqual(self.say("")["status"], "clarify")
        for request in ("慢一点再读一遍", "慢一点，再读一遍"):
            with self.subTest(request=request):
                repeat = self.say(request)
                self.assertEqual(repeat["action"], "repeat")
                self.assertEqual(repeat["repeat_text"], success["reply_text"])
                self.assertEqual(repeat["speech_rate"], "slow")
                self.assertIsNone(repeat["reply_text"])
        normal = self.say("恢复正常语速")
        self.assertEqual(normal["action"], "set_rate")
        self.assertEqual(normal["speech_rate"], "normal")
        self.assertEqual(self.say("停止播报")["action"], "stop")

    def test_spoken_playback_alternatives_preserve_the_previous_reply(self):
        self.say("创建出门清单")
        self.say("把水杯也加上")
        expected = self.say("清单里有什么")["reply_text"]
        for command in ("请用慢速再说一次", "请放慢语速再说一遍", "请用慢速重新播放"):
            with self.subTest(command=command):
                result = self.say(command)
                self.assertEqual(result["action"], "repeat")
                self.assertEqual(result["speech_rate"], "slow")
                self.assertEqual(result["repeat_text"], expected)
                self.assertEqual(result["checklist"], ["水杯"])
        self.say("恢复正常语速")
        self.assertEqual(self.say("请放慢语速")["action"], "set_rate")
        repeat = self.say("请再说一次")
        self.assertEqual(repeat["repeat_text"], expected)
        self.assertEqual(repeat["speech_rate"], "slow")

    def test_playback_questions_and_negations_do_not_trigger_controls(self):
        self.say("创建出门清单")
        for utterance in (
            "不要放慢语速重新播放", "怎么放慢语速重新播放",
            "我能放慢语速重新播放吗", "请不要放慢语速重新播放",
        ):
            with self.subTest(utterance=utterance):
                result = self.say(utterance)
                self.assertIsNone(result["action"])
                self.assertEqual(result["speech_rate"], "normal")
                self.assertEqual(result["checklist"], [])

    def test_sessions_have_independent_lists_replies_and_rates(self):
        self.say("建出门清单", "first")
        self.say("添加水杯", "first")
        self.say("慢一点", "first")
        result = self.say("再读一遍", "second")
        self.assertIsNone(result["checklist"])
        self.assertEqual(result["speech_rate"], "normal")
        self.assertEqual(result["status"], "clarify")
        result = self.say("清单里有什么", "first")
        self.assertEqual(result["checklist"], ["水杯"])
        self.assertEqual(result["speech_rate"], "slow")

    def test_perception_changes_reply_style_without_changing_task(self):
        engine = DialogueEngine(speaker_names={"demo-speaker": "小林"})
        engine.handle_turn("demo", "创建出门清单")
        result = engine.handle_turn("demo", "把水杯也加上", perception={
            "emotion": "anxious", "emotion_confidence": 0.94,
            "speaker": "demo-speaker", "speaker_confidence": 0.91,
        })
        self.assertEqual(result["checklist"], ["水杯"])
        self.assertEqual(result["reply_text"], "小林，我们慢慢来。已把水杯加到清单里。")
        self.assertEqual(result["reply_style"], "gentle")
        self.assertEqual(result["speaker_status"], "registered")
        self.assertEqual(result["speech_rate"], "slow")
        repeated = engine.handle_turn("demo", "慢一点，再说一遍")
        self.assertEqual(repeated["repeat_text"], result["reply_text"])
        self.assertEqual(repeated["reply_style"], "gentle")
        next_turn = engine.handle_turn("demo", "清单里有什么")
        self.assertEqual(next_turn["reply_style"], "neutral")
        self.assertEqual(next_turn["speech_rate"], "slow")
        self.assertEqual(next_turn["speaker_status"], "unknown")

    def test_low_confidence_unknown_speaker_and_timeout_use_neutral_reply(self):
        self.engine = DialogueEngine(speaker_names={"known": "小林"})
        first = self.say("创建出门清单")
        for perception in (
            None,
            {"emotion": "anxious", "emotion_confidence": 0.20, "speaker": "known", "speaker_confidence": 0.40},
            {"emotion": "unknown", "emotion_confidence": 1, "speaker": "unregistered", "speaker_confidence": 0.99},
            {"emotion": "sad", "emotion_confidence": True, "speaker": "known", "speaker_confidence": 1.4},
        ):
            with self.subTest(perception=perception):
                result = self.engine.handle_turn("demo", "清单里有什么", perception=perception)
                self.assertEqual(result["reply_style"], first["reply_style"])
                self.assertEqual(result["speaker_status"], "unknown")
                self.assertEqual(result["speech_rate"], "normal")
                self.assertEqual(result["checklist"], [])
                self.assertEqual(result["reply_text"], "清单现在是空的。")

    def test_top_faq_match_on_reworded_questions(self):
        questions = {
            "铁路出行需要引导，重点旅客服务在哪预约": "rail-assistance-book",
            "有导盲犬陪我坐高铁，进站出示哪些证件": "rail-guide-dog",
            "去高铁站时能借到轮椅吗": "rail-wheelchair",
            "北京地铁的爱心服务在哪里预约": "beijing-metro-assistance",
            "怎么知道北京公交哪辆有无障碍设施": "beijing-bus-accessibility",
            "苹果手机的旁白从哪里打开": "iphone-voiceover",
            "用 iPhone 放大器怎么让标签上的文字念出声": "iphone-magnifier-text",
            "iPhone 要用什么手势才能读出整个屏幕": "iphone-speak-screen",
            "苹果手机旁白的语速在哪儿调": "iphone-voiceover-rate",
            "我的安卓手机在哪里开启 TalkBack": "android-talkback",
        }
        for question, entry_id in questions.items():
            with self.subTest(question=question):
                result = self.say(question)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["faq"]["id"], entry_id)
                self.assertTrue(result["faq"]["source_url"].startswith("https://"))

    def test_faq_clarifies_ambiguous_and_out_of_scope_questions(self):
        for question in (
            "怎么预约", "北京地铁开到几点", "上海地铁怎样预约无障碍爱心服务",
            "北京公交线路怎么查", "iPhone 放大器怎么调亮", "火车票怎么改签",
            "我找不到钥匙了", "月球上有海吗",
            "铁路12306重点旅客预约要提交哪种诊断证明",
        ):
            with self.subTest(question=question):
                result = self.say(question)
                self.assertEqual(result["route"], "faq")
                self.assertEqual(result["status"], "clarify")
                self.assertIsNone(result["faq"])


if __name__ == "__main__":
    unittest.main()
