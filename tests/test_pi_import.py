import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from tts import SpeechSynthesizer
from tts.import_pi_run import import_run
from tts.piper_backend import PiperBackend
from test_tts import FakeBackend


class PiImportTest(unittest.TestCase):
    def bundle(self, root, *, bad_hash=False, bad_metadata=False):
        engine = SpeechSynthesizer(root / "generated", backend=FakeBackend())
        row = engine.synthesize("测试输入", turn_id="test")
        row["audio"], audio = "audio/test.wav", Path(row["audio"]).read_bytes()
        if bad_hash:
            row["sha256"] = "0" * 64
        if bad_metadata:
            row["frames"] += 1
        archive = root / "test.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, data in [("output/check/report.json", json.dumps({"runs": [row]}).encode()),
                               ("output/check/audio/test.wav", audio)]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return archive

    def test_import_validates_wave_and_preserves_original_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = self.bundle(root)
            result = import_run(archive, root / "imported")
            self.assertEqual(result["verified_audio_count"], 1)
            self.assertEqual((root / "imported/source/original.tar.gz").read_bytes(), archive.read_bytes())

    def test_hash_or_frame_mismatch_never_produces_a_successful_audit(self):
        for kwargs in ({"bad_hash": True}, {"bad_metadata": True}):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                archive = self.bundle(root, **kwargs)
                with self.assertRaises(ValueError):
                    import_run(archive, root / "imported")
                self.assertFalse((root / "imported/audit.json").exists())

    def test_unsafe_paths_and_links_are_rejected_before_extraction(self):
        for name, link in [("../escape.txt", False), ("/absolute.txt", False),
                           ("C:/escape.txt", False), ("safe/link", True), ("safe/NUL.wav", False)]:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                archive = root / "bad.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    info = tarfile.TarInfo(name)
                    if link:
                        info.type = tarfile.SYMTYPE
                        info.linkname = "../../outside"
                    tar.addfile(info)
                with self.assertRaises(ValueError):
                    import_run(archive, root / "imported")
                self.assertFalse((root / "imported").exists())

    def test_completed_import_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = self.bundle(root)
            import_run(archive, root / "imported")
            with self.assertRaisesRegex(ValueError, "new or empty"):
                import_run(archive, root / "imported")

    def test_piper_missing_model_or_invalid_config_fails_without_auto_download(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "existing local"):
                PiperBackend(model_path=root / "missing.onnx")
            (root / "voice.onnx").write_bytes(b"test")
            (root / "voice.onnx.json").write_text('{"phoneme_type":"pinyin"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only accepts"):
                PiperBackend(model_path=root / "voice.onnx")


if __name__ == "__main__":
    unittest.main()
