import unittest

from dialogue import DialogueEngine


class SelectiveConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.engine = DialogueEngine(confirmation_policy="selective")
        self.turn("创建出门清单")

    def turn(self, text, session="home", candidates=None):
        return self.engine.handle_turn(session, text, candidates=candidates)

    def test_equivalent_candidate_writes_once_and_query_with_punctuation_works(self):
        result = self.turn("添加水杯", candidates=[{"text": "把水杯加到清单里", "score": -0.1}])
        self.assertEqual(result["checklist"], ["水杯"])
        self.assertNotIn("confirmation", result)
        self.assertEqual(self.turn("清单里有什么？")["reply_text"], "清单里有水杯。")

    def test_competing_items_only_commit_the_selected_option(self):
        proposed = self.turn("添加水湖", candidates=["添加水壶"])
        self.assertEqual(proposed["confirmation"]["reason"], "candidate_conflict")
        self.assertEqual(proposed["checklist"], [])
        self.assertEqual(self.turn("第二项")["checklist"], ["水壶"])
        self.assertEqual(self.turn("第一项")["checklist"], ["水壶"])

    def test_candidate_only_recovery_can_be_confirmed_or_cancelled(self):
        proposal = self.turn("拔水杯也加上", candidates=["把水杯也加上"])
        self.assertEqual(proposal["confirmation"]["reason"], "alternative_only")
        self.assertEqual(self.turn("取消")["checklist"], [])
        self.turn("拔水杯也加上", candidates=["把水杯也加上"])
        self.assertEqual(self.turn("确认")["checklist"], ["水杯"])

    def test_high_impact_changes_are_confirmed_even_without_candidates(self):
        self.turn("添加水杯")
        proposed = self.turn("把水杯换成雨伞")
        self.assertEqual(proposed["confirmation"]["reason"], "high_impact")
        self.assertEqual(proposed["checklist"], ["水杯"])
        self.assertEqual(self.turn("确认")["checklist"], ["雨伞"])
        self.assertEqual(self.turn("结束清单")["checklist"], ["雨伞"])
        self.assertIsNone(self.turn("确认")["checklist"])

    def test_ambiguous_confirmation_never_commits(self):
        self.turn("结束清单")
        self.assertEqual(self.turn("确认", candidates=["取消"])["checklist"], [])
        self.assertEqual(self.turn("确认")["checklist"], [])

    def test_failed_asr_discards_pending_edit_and_ignores_residual_text(self):
        self.turn("结束清单")
        response = self.engine.handle_request({
            "session_id": "home", "turn_id": "broken", "text": "确认", "status": "timeout",
        })
        self.assertEqual(response["status"], "skipped")
        self.assertEqual(response["asr_status"], "timeout")
        self.assertEqual(response["turn_id"], "broken")
        self.assertIn("dialogue_ms", response)
        self.assertEqual(self.turn("确认")["checklist"], [])

    def test_other_session_and_new_intent_cannot_confirm_old_edits(self):
        self.turn("结束清单")
        self.assertIsNone(self.turn("确认", session="guest")["checklist"])
        self.assertEqual(self.turn("查询清单")["reply_text"], "清单现在是空的。")
        self.assertEqual(self.turn("确认")["checklist"], [])

    def test_retried_turn_does_not_confirm_a_different_pending_edit(self):
        self.turn("添加水杯")
        self.turn("把水杯换成雨伞")
        confirm = {"session_id": "home", "turn_id": "confirm-1", "text": "确认"}
        original = self.engine.handle_request(confirm)
        self.assertEqual(original["checklist"], ["雨伞"])
        original["checklist"].append("钥匙")
        self.turn("结束清单")
        retry = self.engine.handle_request(confirm)
        self.assertEqual(retry["checklist"], ["雨伞"])
        self.assertIsNotNone(self.engine.sessions["home"].pending_edit)
        self.assertEqual(self.turn("取消")["checklist"], ["雨伞"])

    def test_question_and_negation_never_become_writes_via_candidates(self):
        for phrase in ("不要添加水杯", "添加水杯吗", "添加水杯？", "添加水杯然后加上雨伞"):
            with self.subTest(phrase=phrase):
                result = self.turn(phrase, candidates=["添加水杯"])
                self.assertEqual(result["checklist"], [])
                self.assertNotIn("confirmation", result)

    def test_alternative_negation_and_many_competing_actions(self):
        risky = self.turn("添加水杯", candidates=["不要添加水杯"])
        self.assertEqual(risky["confirmation"]["reason"], "candidate_conflict")
        self.assertEqual(self.turn("取消")["checklist"], [])
        result = self.turn("添加水杯", candidates=["添加钥匙", "添加手机"])
        self.assertEqual(result["checklist"], [])
        self.assertNotIn("confirmation", result)


if __name__ == "__main__":
    unittest.main()
