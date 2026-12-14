"""File-only backends: never use the system's default audio device."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


class SapiBackend:
    name = "windows-sapi"

    def __init__(self, *, voice: str | None = None, timeout: float = 60):
        if os.name != "nt":
            raise RuntimeError("Windows SAPI requires Windows; use espeak-ng on Linux")
        self.voice = voice
        self.timeout = timeout

    def synthesize(self, text: str, path: Path, rate: str) -> dict:
        return self._render([{"text": text, "path": str(path.resolve())}], rate)[0]

    def synthesize_batch(self, segments: list[dict], folder: Path, rate: str) -> list[dict]:
        return self._render([{"text": segment["text"], "path": str((folder / f"part-{index}.wav").resolve())}
                             for index, segment in enumerate(segments)], rate)

    def _render(self, items: list[dict], rate: str) -> list[dict]:
        with tempfile.TemporaryDirectory(prefix="mingtu-sapi-") as folder:
            request = Path(folder) / "request.json"
            request.write_text(json.dumps({"items": items, "voice": self.voice,
                                          "rate": -2 if rate == "slow" else 0}), encoding="utf-8")
            process = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                 "-File", str(Path(__file__).with_name("sapi.ps1")),
                 "-RequestPath", str(request)],
                capture_output=True, timeout=self.timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if process.returncode:
                raise RuntimeError("Windows SAPI failed: " + process.stderr.decode("utf-8", errors="replace")[-1200:])
            details = json.loads(process.stdout.decode("utf-8"))
            if not isinstance(details, list) or len(details) != len(items):
                raise RuntimeError("SAPI returned an invalid segment manifest")
            return details


class EspeakBackend:
    name = "espeak-ng"

    def __init__(self, *, executable: str = "espeak-ng", voice: str = "cmn", timeout: float = 60):
        self.executable = shutil.which(executable)
        if not self.executable:
            raise RuntimeError("espeak-ng is not installed; on Raspberry Pi OS install the espeak-ng package")
        self.voice = voice
        self.timeout = timeout

    def synthesize(self, text: str, path: Path, rate: str) -> dict:
        speed = 125 if rate == "slow" else 175
        process = subprocess.run(
            [self.executable, "-v", self.voice, "-s", str(speed), "-b", "1", "-w", str(path), "--stdin"],
            input=text.encode("utf-8"), capture_output=True, timeout=self.timeout,
        )
        if process.returncode:
            raise RuntimeError("espeak-ng failed: " + process.stderr.decode("utf-8", errors="replace")[-1200:])
        return {"voice": self.voice, "rate_parameter": speed}
