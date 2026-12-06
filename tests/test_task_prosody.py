import hashlib
import itertools
import math
import tempfile
import unittest
import wave
from pathlib import Path

from tts import SpeechSynthesizer
from tts.duration import DurationPredictor
from tts.task_plan import make_plan, task_units
from tts.task_render import ReplayIndex, TaskRenderer
from tts.text import normalize


class Predictor:
    def predict(self, text, scale=1):
        return len(text) * 0.2 * scale

    upper = predict

    def identity(self):
        return {"voice_model_sha256": "fixture", "voice_config_sha256": "fixture",
                "human_comprehension_model": False}


class ScaledWave:
    name = "scaled-wave-unit-fixture"

    def __init__(self, fail_scale=None):
        self.calls, self.fail_scale = [], fail_scale

    def synthesize_scaled_batch(self, segments, folder, scale):
        self.calls.append((scale, [r["text"] for r in segments]))
        if scale == self.fail_scale:
            raise RuntimeError("injected group failure")
        details = []
        for i, r in enumerate(segments):
            with wave.open(str(folder / f"part-{i}.wav"), "wb") as f:
                f.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                frames = max(10, round(len(r["text"]) * 100 * scale))
                f.writeframes(b"\x10\x01" * frames)
            details.append({"voice": "unit-test-only", "length_scale": scale})
        return details


class TaskPlanTest(unittest.TestCase):
    def test_phone_groups_preserve_every_digit_and_source_character(self):
        raw = "联系电话是13800138000。"
        text, task, units = task_units(raw)
        self.assertEqual(task, "phone")
        self.assertEqual([u["text"] for u in units if u["kind"] == "phone_group"], ["一三八", "零零一三", "八零零零。"])
        self.assertEqual("".join(u["text"] for u in units), normalize(raw))
        self.assertEqual(text, normalize(raw))

    def test_list_and_steps_create_addressable_units_without_rewriting(self):
        for raw, kind, count in [("清单里有钥匙、水杯、雨伞。", "checklist", 3),
                                 ("1. 打开设置；2. 找到辅助功能；3. 返回。", "steps", 3)]:
            text, _, units = task_units(raw, kind)
            selected = [x for x in units if x["critical"]]
            self.assertEqual(len(selected), count)
            self.assertEqual("".join(x["text"] for x in units), text)
            for u in units:
                self.assertEqual(text[u["start_char"]:u["end_char"]], u["text"])

    def test_change_confirmation_and_negation_keep_semantics(self):
        raw = "尚未把水杯换成雨伞。"
        text, _, units = task_units(raw, "confirmation")
        self.assertEqual([u["text"] for u in units], ["尚未把", "水杯", "换成", "雨伞。"])
        self.assertTrue(units[0]["critical"])
        self.assertEqual("".join(u["text"] for u in units), text)
        _, _, service = task_units("该服务不能现场办理。需要提前预约。", "service")
        self.assertTrue(all(u["critical"] for u in service))

    def test_bad_supplied_units_cannot_change_order_or_drop_words(self):
        for units in [[{"unit_id": "a", "text": "水杯", "critical": True}],
                      [{"unit_id": "a", "text": "雨伞水杯", "critical": True}],
                      [{"unit_id": "a", "text": "水杯"}, {"unit_id": "a", "text": "雨伞"}]]:
            with self.assertRaises(ValueError):
                task_units("水杯雨伞", "checklist", units)

    def test_knapsack_matches_independent_exhaustive_three_unit_search(self):
        predictor, budget = Predictor(), 3.4
        plan = make_plan("13800138000", task_type="phone", predictor=predictor, budget_s=budget)
        best = -1
        for choices in itertools.product([1, 1.35, 2], repeat=3):
            costs = [math.ceil((n * 0.2 * s + p) * 100) for n, s, p in zip([3, 4, 4], choices, [.18, .18, 0])]
            if sum(costs) <= math.floor(budget * 100):
                utility = sum(3 * {1: 0, 1.35: 1, 2: 1.12}[s] for s in choices)
                best = max(best, utility)
        self.assertTrue(plan["budget_feasible_on_prediction"])
        self.assertAlmostEqual(plan["proxy_utility"], best)

    def test_impossible_budget_keeps_all_text_and_marks_infeasible(self):
        plan = make_plan("联系电话是13800138000。", predictor=Predictor(), budget_s=.01)
        self.assertFalse(plan["budget_feasible_on_prediction"])
        self.assertEqual("".join(u["text"] for u in plan["units"]), plan["normalized_text"])

    def test_explicit_slow_preference_survives_tight_budget(self):
        plan = make_plan("清单里有钥匙、水杯。", predictor=Predictor(), budget_s=.1, base_rate="slow")
        self.assertFalse(plan["budget_feasible_on_prediction"])
        self.assertTrue(all(u["scale"] == 2 for u in plan["units"]))

    def test_invalid_budget_and_excessive_units_fail_before_audio(self):
        for value in [True, 0, -1, float("nan"), float("inf"), 121]:
            with self.assertRaises(ValueError):
                make_plan("钥匙", predictor=Predictor(), budget_s=value)
        with self.assertRaises(ValueError):
            task_units("水杯、" * 65, "checklist")


class TaskRenderTest(unittest.TestCase):
    def test_scaled_groups_cache_and_timeline_preserve_source(self):
        with tempfile.TemporaryDirectory() as d:
            backend = ScaledWave()
            renderer = TaskRenderer(d, backend, cache_size=16, gain=.75)
            plan = make_plan("13800138000", task_type="phone", predictor=Predictor(), budget_s=3.4)
            a = renderer.render(plan, session_id="s1", turn_id="a")
            self.assertEqual(a["status"], "ok")
            self.assertEqual(len(backend.calls), len({u["scale"] for u in plan["units"]}))
            first_calls = len(backend.calls)
            b = renderer.render(plan, session_id="s1", turn_id="b")
            self.assertEqual(len(backend.calls), first_calls)
            self.assertEqual(b["cache_misses"], 0)
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertNotEqual(a["audio"], b["audio"])
            self.assertEqual(a["units"][-1]["end_frame"], a["frames"])
            self.assertEqual("".join(u["text"] for u in a["units"]), plan["normalized_text"])
            self.assertEqual(hashlib.sha256(Path(a["audio"]).read_bytes()).hexdigest(), a["sha256"])

    def test_group_failure_never_returns_audio_or_indexes_a_partial_reply(self):
        with tempfile.TemporaryDirectory() as d:
            plan = make_plan("13800138000", task_type="phone", predictor=Predictor(), budget_s=3.4)
            scale = plan["units"][-1]["scale"]
            renderer = TaskRenderer(d, ScaledWave(fail_scale=scale), cache_size=16)
            result = renderer.render(plan, session_id="s", turn_id="failed")
            self.assertEqual(result["status"], "error")
            self.assertIsNone(result["audio"])
            self.assertFalse(renderer.index.contains("s", "failed"))
            self.assertEqual(list(Path(d).glob("*.wav")), [])

    def test_source_voice_mismatch_is_rejected_before_file_creation(self):
        with tempfile.TemporaryDirectory() as d:
            backend = ScaledWave()
            backend.model_sha256 = "different-voice"
            renderer = TaskRenderer(d, backend)
            plan = make_plan("钥匙", predictor=Predictor())
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                renderer.render(plan)
            self.assertEqual(backend.calls, [])

    def test_partial_replay_is_session_bound_preserves_rate_and_only_renders_selection(self):
        with tempfile.TemporaryDirectory() as d:
            renderer = TaskRenderer(d, ScaledWave(), cache_size=16)
            predictor = Predictor()
            plan = make_plan("清单里有钥匙、水杯、雨伞。", predictor=predictor)
            a = renderer.render(plan, session_id="owner", turn_id="first")
            self.assertEqual(a["status"], "ok")
            partial = renderer.replay_plan("owner", "first", ["item-2"], predictor)
            r = renderer.render(partial, session_id="owner", turn_id="second")
            self.assertEqual(r["text"], "水杯、")
            self.assertEqual(r["cache_misses"], 0)
            self.assertEqual(r["units"][0]["pause_ms"], 0)
            self.assertEqual(r["units"][0]["scale"], plan["units"][2]["scale"])
            self.assertLess(r["frames"], a["frames"])
            for sid, ids in [("visitor", ["item-2"]), ("owner", ["missing"]), ("owner", ["item-2", "item-1"]), ("owner", ["item-2", "item-2"])]:
                with self.assertRaises(ValueError):
                    renderer.replay_plan(sid, "first", ids, predictor)
            with self.assertRaises(ValueError):
                renderer.replay_plan("owner", "first", ["item-2"], predictor, requested_rate="slow")

    def test_replay_metadata_is_bounded_and_duplicate_turn_cannot_replace_source(self):
        index = ReplayIndex(max_entries=1, max_bytes=4096)
        plan = make_plan("钥匙", predictor=Predictor())
        self.assertTrue(index.add("s", "a", plan))
        self.assertTrue(index.add("s", "b", plan))
        self.assertFalse(index.contains("s", "a"))
        self.assertLessEqual(index.bytes_used, 4096)
        with tempfile.TemporaryDirectory() as d:
            renderer = TaskRenderer(d, ScaledWave())
            renderer.render(plan, session_id="s", turn_id="a")
            with self.assertRaises(ValueError):
                renderer.render(plan, session_id="s", turn_id="a")


class LearnedDurationTest(unittest.TestCase):
    def test_exported_model_is_positive_and_monotonic_without_torch(self):
        model = DurationPredictor()
        for text in ["钥匙", "清单里有手机和公交卡。", "一三八零零一三八零零零", "第一步，打开设置。"]:
            values = [model.predict(text, r) for r in [1, 1.35, 2]]
            self.assertTrue(0 < values[0] <= values[1] <= values[2])
        self.assertFalse(model.identity()["human_comprehension_model"])

    def test_api_keeps_controls_legacy_and_supports_task_replay_explicitly(self):
        with tempfile.TemporaryDirectory() as d:
            engine = SpeechSynthesizer(d, backend=ScaledWave(), cache_size=16)
            a = engine.handle_dialogue({"reply_text": "清单里有钥匙、水杯、雨伞。", "task_type": "checklist",
                "prosody_policy": "budget", "session_id": "test", "turn_id": "first"})
            self.assertEqual(a["status"], "ok")
            b = engine.handle_dialogue({"action": "repeat_units", "session_id": "test", "source_turn_id": "first",
                "unit_ids": ["item-2"], "turn_id": "repeat"})
            self.assertEqual(b["status"], "ok")
            self.assertEqual(b["text"], "水杯、")
            self.assertEqual(engine.handle_dialogue({"action": "stop"})["status"], "control")


if __name__ == "__main__":
    unittest.main()
