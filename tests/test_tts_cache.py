import hashlib
import tempfile
import unittest
from pathlib import Path

from tts import SpeechSynthesizer
from tts.cache import SegmentCache
from test_tts import FakeBackend


class CacheTest(unittest.TestCase):
    def test_repeat_survives_output_move_and_returns_new_turn_path_with_identical_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend()
            engine = SpeechSynthesizer(folder, backend=backend, cache_size=16, pcm_gain=0.75)
            first = engine.synthesize("钥匙、水杯。", turn_id="first")
            saved = Path(first["audio"]).with_name("moved.wav")
            Path(first["audio"]).replace(saved)
            second = engine.synthesize("钥匙、水杯。", turn_id="second")
            self.assertEqual(len(backend.calls), 2)
            self.assertEqual(second["turn_id"], "second")
            self.assertNotEqual(first["audio"], second["audio"])
            self.assertEqual(saved.read_bytes(), Path(second["audio"]).read_bytes())
            self.assertEqual(second["sha256"], hashlib.sha256(saved.read_bytes()).hexdigest())
            self.assertEqual((second["cache_hits"], second["cache_misses"]), (2, 0))

    def test_rate_is_separate_and_a_partial_batch_only_synthesizes_missing_segments(self):
        class Batch(FakeBackend):
            def synthesize_batch(self, segments, folder, rate):
                return [self.synthesize(x["text"], folder / f"part-{i}.wav", rate) for i, x in enumerate(segments)]
        with tempfile.TemporaryDirectory() as folder:
            backend = Batch()
            engine = SpeechSynthesizer(folder, backend=backend, cache_size=16)
            engine.synthesize("钥匙、水杯。")
            partial = engine.synthesize("雨伞、钥匙、水杯。")
            slow = engine.synthesize("钥匙、水杯。", "slow")
            self.assertEqual((partial["cache_hits"], partial["cache_misses"]), (2, 1))
            self.assertEqual((slow["cache_hits"], slow["cache_misses"]), (0, 2))
            self.assertEqual(len(backend.calls), 5)

    def test_cache_eviction_and_byte_budget_bound_retained_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend()
            engine = SpeechSynthesizer(folder, backend=backend, cache_size=1)
            for text in ("钥匙", "水杯", "钥匙"):
                self.assertEqual(engine.synthesize(text)["cache_misses"], 1)
            self.assertEqual(len(engine.backend.entries), 1)
            small = SegmentCache(backend, 16, max_bytes=10)
            row = SpeechSynthesizer(folder, backend=small, cache_size=16).synthesize("钥匙")
            self.assertEqual(row["cache_storage_bytes"], 0)

    def test_cached_provenance_never_reuses_old_execution_timings(self):
        class Timed(FakeBackend):
            def synthesize(self, text, path, rate):
                super().synthesize(text,path,rate)
                return {"voice":"test", "model_sha256":"fixed", "model_load_ms":123,
                        "batch_subprocess_ms":456, "resident_across_requests":False}
        with tempfile.TemporaryDirectory() as folder:
            engine = SpeechSynthesizer(folder,backend=Timed(),cache_size=16)
            engine.synthesize("你好")
            row = engine.synthesize("你好")
            self.assertEqual(row["segments"][0]["model_sha256"],"fixed")
            for key in ("model_load_ms","batch_subprocess_ms","resident_across_requests"):
                self.assertNotIn(key,row["segments"][0])

    def test_failed_synthesis_does_not_cache_partial_segments(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend(fail_at=2)
            engine = SpeechSynthesizer(folder,backend=backend,cache_size=16)
            row = engine.synthesize("钥匙、水杯。")
            self.assertEqual(row["status"],"error")
            self.assertEqual(engine.backend.entries,{})
            self.assertEqual(list(Path(folder).iterdir()),[])

    def test_duplicate_segments_in_one_request_share_one_synthesis(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend()
            engine = SpeechSynthesizer(folder,backend=backend,cache_size=16)
            first = engine.synthesize("水杯、水杯、水杯。")
            second = engine.synthesize("水杯、水杯、水杯。")
            self.assertEqual(len(backend.calls),2)
            self.assertEqual(first["sha256"],second["sha256"])
            self.assertEqual(first["cache_hits"],1)
            self.assertEqual(second["cache_hits"],3)

    def test_invalid_capacity_is_rejected_and_control_does_not_initialize_cache(self):
        for size in (True,None,-1,129,1.5):
            with self.assertRaises(ValueError):
                SpeechSynthesizer(cache_size=size)
        engine = SpeechSynthesizer(backend="not-installed",cache_size=16)
        self.assertEqual(engine.handle_dialogue({"action":"stop"})["status"],"control")
        self.assertEqual(engine.backend,"not-installed")


if __name__ == "__main__":
    unittest.main()
