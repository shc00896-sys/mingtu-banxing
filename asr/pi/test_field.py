"""Offline regression checks for exclusive field capture, result labels and resumable manifests."""

import json
import os
import subprocess
import unittest
import zipfile
from argparse import Namespace
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from asr.pi import deploy, field, leader, microphone


class FieldTests(unittest.TestCase):
    def test_closed_hardware_only(self):
        listing = subprocess.CompletedProcess(
            [], 0, stdout="card 2: Mic [Mic], device 1: USB [USB]"
        )
        with (
            TemporaryDirectory() as tmp,
            patch.object(field.subprocess, "run", return_value=listing),
        ):
            status = Path(tmp) / "status"
            with patch.object(Path, "glob", return_value=[status]):
                status.write_text("closed\n")
                self.assertEqual(field.capture_device(None), "plughw:2,1")
                with self.assertRaises(ValueError):
                    field.capture_device("default")
                status.write_text("state: RUNNING\n")
                with self.assertRaises(RuntimeError):
                    field.capture_device("plughw:2,1")
            with (
                patch.object(Path, "glob", return_value=[]),
                self.assertRaises(RuntimeError),
            ):
                field.capture_device("plughw:2,1")

    def test_outcomes_require_evidence(self):
        turn = dict(
            event="turn",
            status="empty",
            reason="no_speech_within_listen_wait",
            deliver_to_d=False,
        )
        self.assertEqual(
            field.verdict("call-silence", [{"event": "wake"}, turn], ""), "pass"
        )
        self.assertEqual(
            field.verdict(
                "call-silence", [{"event": "wake"}, dict(turn, status="timeout")], ""
            ),
            "unexpected_silence_result",
        )
        self.assertEqual(
            field.verdict("mention-no", [{"event": "no_wake"}], ""),
            "no_candidate_review_audio",
        )
        self.assertEqual(
            field.verdict("mention-no", [{"event": "wake"}], ""), "false_wake"
        )
        self.assertEqual(
            field.verdict(
                "create",
                [
                    {"event": "wake"},
                    dict(turn, status="ok", deliver_to_d=True, text="清单"),
                ],
                "创建出门清单",
            ),
            "transcript_differs",
        )

    def test_no_32bit_wheel_install(self):
        host = dict(
            os="Linux",
            machine="aarch64",
            bits=32,
            implementation="CPython",
            free_threaded=False,
            abi="cp313",
            libc="glibc",
            libc_version="2.41",
        )
        self.assertTrue(deploy.target_errors(host))
        self.assertFalse(deploy.target_errors(dict(host, bits=64)))

    def test_shared_capture_lock(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, MINGTU_MIC_LOCK=str(Path(tmp) / "mic.lock")),
        ):
            with microphone.mic_owner(), self.assertRaises(RuntimeError):
                with microphone.mic_owner():
                    self.fail("second owner acquired mic")

    def test_capture_prompts_and_resume(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(field, "capture_device", return_value="plughw:2,1"),
            patch.object(
                microphone,
                "capture",
                side_effect=lambda *a: nullcontext(iter([bytes([1, 0]) * 320])),
            ),
        ):
            root = Path(tmp)
            args = Namespace(
                fixtures=None,
                app=None,
                out=root,
                scene=None,
                capture_only=True,
                speaker="test",
            )
            with (
                patch("builtins.input", side_effect=["", "", "", ""]),
                patch("sys.stdout", new_callable=StringIO) as out,
            ):
                self.assertEqual(field.first(args, None), 0)
            self.assertTrue(
                all(
                    s in out.getvalue()
                    for s in [
                        "小途小途",
                        "请说小途小途",
                        "不用小途小途",
                        "创建出门清单",
                    ]
                )
            )
            self.assertEqual(
                json.loads((root / "first.json").read_text("utf8"))["device"],
                "plughw:2,1",
            )
            args.scene = "quiet"
            with (
                patch("builtins.input", side_effect=["", "", "q"]),
                patch("sys.stdout", new_callable=StringIO),
            ):
                self.assertEqual(field.commands(args, None), 2)
            progress = root / "commands/progress.json"
            accepted = json.loads(progress.read_text("utf8"))["rows"][0]
            with (
                patch("builtins.input", side_effect=["s"] * 29),
                patch("sys.stdout", new_callable=StringIO),
            ):
                self.assertEqual(field.commands(args, None), 0)
            self.assertEqual(
                json.loads(progress.read_text("utf8"))["rows"][0], accepted
            )
            frozen = json.loads((root / "commands/frozen.json").read_text("utf8"))
            self.assertEqual((frozen["planned"], frozen["recorded"]), (30, 1))
            self.assertNotIn(
                "text", json.loads((root / "commands/manifest.jsonl").read_text("utf8"))
            )
            (root / "commands/labels.jsonl").write_text("tampered")
            with self.assertRaises(ValueError):
                field.commands(args, None)

    def test_zip_is_scoped_to_one_result_directory(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = base / "run"
            run.mkdir()
            for name in (
                "device.json",
                "input.wav",
                "unfinished.part",
                "archive.tar",
                "checkpoint.pt",
            ):
                (run / name).write_text("test")
            (base / "unrelated.wav").write_text("outside")
            leader.private_zip(run, base / "return.zip")
            with zipfile.ZipFile(base / "return.zip") as z:
                self.assertEqual(sorted(z.namelist()), ["device.json", "input.wav"])


if __name__ == "__main__":
    unittest.main()
