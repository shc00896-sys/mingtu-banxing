import unittest

from dialogue import DialogueEngine


class RiskConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.engine = DialogueEngine(confirmation_policy="risk")
        self.turn("创建出门清单")

    def turn(self, text, candidates=None, session_id="risk"):
        return self.engine.handle_turn(session_id, text, candidates=candidates)

    def test_an_unfamiliar_single_item_can_be_corrected_with_just_its_name(self):
        result = self.turn("添加冒者")
        self.assertEqual(result["checklist"], [])
        self.assertEqual(result["confirmation"]["reason"], "unfamiliar_item")
        self.assertEqual(result["confirmation"]["mode"], "item")
        self.assertEqual(self.turn("帽子")["checklist"], ["帽子"])
        self.assertEqual(self.turn("确认")["checklist"], ["帽子"])

    def test_many_item_candidates_recover_without_listing_three_or_guessing(self):
        result = self.turn("添加帽子", ["添加帽包", "添加帽套"])
        self.assertEqual(result["checklist"], [])
        self.assertEqual(result["confirmation"]["reason"], "multiple_items")
        self.assertNotIn("第一项", result["reply_text"])
        self.assertEqual(self.turn("帽套")["checklist"], ["帽套"])

    def test_known_item_direct_and_legitimate_unfamiliar_item_confirmed(self):
        self.assertNotIn("confirmation", self.turn("添加水杯"))
        self.assertEqual(self.turn("添加保温毯")["checklist"], ["水杯"])
        self.assertEqual(self.turn("确认")["checklist"], ["水杯", "保温毯"])

    def test_disagreeing_repair_transcripts_and_timeout_leave_state_intact(self):
        self.turn("添加冒者")
        self.assertEqual(self.turn("帽子", ["毛毡"])["checklist"], [])
        self.turn("添加冒者")
        response = self.engine.handle_request({"session_id": "risk", "status": "timeout", "text": "帽子"})
        self.assertEqual(response["status"], "skipped")
        self.assertEqual(self.turn("帽子")["checklist"], [])

    def test_item_reply_requires_live_pending_and_cannot_touch_other_sessions(self):
        self.turn("添加冒者")
        self.assertIsNone(self.turn("帽子", session_id="another")["checklist"])
        self.assertEqual(self.turn("取消")["checklist"], [])
        self.assertEqual(self.turn("帽子")["checklist"], [])

    def test_question_in_a_repair_turn_is_not_treated_as_confirmation(self):
        self.turn("添加冒者")
        self.assertEqual(self.turn("帽子？")["checklist"], [])
        self.turn("添加冒者")
        self.assertEqual(self.turn("帽子", ["帽子？"])["checklist"], [])
        self.turn("结束清单")
        self.assertEqual(self.turn("确认？")["checklist"], [])

    def test_mixed_effects_do_not_offer_item_only_repair(self):
        self.turn("添加水杯")
        result = self.turn("添加钥匙", ["结束清单", "把水杯换成雨伞"])
        self.assertEqual(result["checklist"], ["水杯"])
        self.assertNotIn("confirmation", result)

    def test_ablation_keeps_risk_gate_but_uses_legacy_confirmation(self):
        self.engine = DialogueEngine(confirmation_policy="risk", slot_recovery=False)
        self.turn("建清单")
        result = self.turn("添加冒者")
        self.assertEqual(result["checklist"], [])
        self.assertEqual(result["confirmation"].get("mode"), None)
        self.assertEqual(self.turn("帽子")["checklist"], [])


if __name__ == "__main__":
    unittest.main()
