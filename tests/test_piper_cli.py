import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tts import SpeechSynthesizer
from tts.download_piper_runtime import install
from tts.piper_cli import PiperCliBackend
from test_tts import FakeBackend


class NativePiperTest(unittest.TestCase):
    def fixture(self, root):
        executable = root / "runtime/piper"
        executable.parent.mkdir()
        executable.write_bytes(b"unit fixture; never execute")
        (executable.parent / "espeak-ng-data").mkdir()
        model = root / "test.onnx"
        model.write_bytes(b"test")
        Path(str(model) + ".json").write_text('{"phoneme_type":"espeak","inference":{"length_scale":1}}')
        return PiperCliBackend(executable=executable, model_path=model)

    def test_native_batch_uses_one_process_and_explicit_json_output_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            backend = self.fixture(root)
            def render(command, **kwargs):
                self.assertEqual(command[command.index("--length_scale") + 1], "2.0")
                self.assertIn("--json-input", command)
                rows = [json.loads(line) for line in kwargs["input"].decode("utf-8").splitlines()]
                self.assertEqual([row["text"] for row in rows], ["钥匙、", "水杯。"])
                for row in rows:
                    path = Path(row["output_file"])
                    self.assertTrue(path.is_absolute())
                    self.assertTrue(path.is_relative_to((root / "audio with spaces").resolve()))
                    FakeBackend().synthesize(row["text"], path, "slow")
                return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")
            with patch("tts.piper_cli.subprocess.run", side_effect=render) as process:
                row = SpeechSynthesizer(root / "audio with spaces", backend=backend).synthesize("钥匙、水杯。", "slow")
            self.assertEqual(row["status"], "ok")
            self.assertEqual(process.call_count, 1)
            self.assertFalse(row["segments"][0]["cpu_model_reused_within_request"])
            self.assertTrue(row["segments"][1]["cpu_model_reused_within_request"])

    def test_native_failure_or_timeout_does_not_return_partial_audio(self):
        for failure in (subprocess.CompletedProcess([], 1, b"", b"failed"),
                        subprocess.TimeoutExpired("test-runtime", 0.1)):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                backend = self.fixture(root)
                kwargs = {"side_effect": failure} if isinstance(failure, Exception) else {"return_value": failure}
                with patch("tts.piper_cli.subprocess.run", **kwargs):
                    row = SpeechSynthesizer(root / "audio", backend=backend).synthesize("你好")
                self.assertEqual(row["status"], "error")
                self.assertIsNone(row["audio"])
                self.assertEqual(list((root / "audio").iterdir()), [])

    def test_task_scale_is_explicit_and_invalid_values_never_launch_native(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            backend = self.fixture(root)
            def render(command, **kwargs):
                self.assertEqual(command[command.index("--length_scale") + 1], "1.35")
                rows = [json.loads(x) for x in kwargs['input'].decode('utf-8').splitlines()]
                for row in rows:
                    FakeBackend().synthesize(row['text'], Path(row['output_file']), 'normal')
                return subprocess.CompletedProcess(command, 0, stdout=b'', stderr=b'')
            with patch('tts.piper_cli.subprocess.run', side_effect=render) as process:
                details = backend.synthesize_scaled_batch([{'text': '水杯'}], root, 1.35)
                self.assertEqual(details[0]['length_scale'], 1.35)
                for value in [True, 0, -1, 2.1, float('nan'), float('inf'), '1.35']:
                    with self.assertRaises(ValueError):
                        backend.synthesize_scaled_batch([{'text': '水杯'}], root, value)
                self.assertEqual(process.call_count, 1)

    def test_missing_explicit_native_assets_is_a_structured_failure(self):
        row = SpeechSynthesizer(backend="piper-cli").synthesize("你好")
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["audio"])

    def test_runtime_wrong_hash_is_never_extracted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "bad.tar.gz"
            archive.write_bytes(b"not the pinned runtime")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                install(root / "runtime", "armv7l", archive)
            self.assertFalse((root / "runtime/piper").exists())


if __name__ == "__main__":
    unittest.main()
