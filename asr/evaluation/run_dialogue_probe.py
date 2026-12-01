"""Run seven B → D file-based turns using a Windows speech voice, with no playback."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from asr.dialogue_bridge import deliver
from asr.evaluation.run_baseline import edits
from asr.recognize import WenetRecognizer, matches_wake, normalize_spoken


RENDER_WAV = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $synth.SetOutputToNull()
    $synth.SelectVoice($env:MINGTU_PROBE_VOICE)
    $fmt = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $cases = Get-Content -LiteralPath (Join-Path $env:MINGTU_PROBE_DIR 'cases.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($case in $cases) {
        $wav = Join-Path $env:MINGTU_PROBE_DIR ($case.turn_id + '.wav')
        $synth.SetOutputToWaveFile($wav, $fmt)
        $synth.Speak($case.text)
        $synth.SetOutputToNull()
    }
} finally { $synth.Dispose() }
"""


def decision(event):
    return {key: event[key] for key in ("status", "route", "reply_text", "action", "speech_rate", "checklist")}


def run(dialogue_root, voice):
    sys.path.insert(0, str(dialogue_root))
    try:
        from dialogue import DialogueEngine
    finally:
        sys.path.remove(str(dialogue_root))
    demo = dialogue_root / "dialogue" / "demo.jsonl"
    by_id = {row["turn_id"]: row for row in map(json.loads, demo.read_text(encoding="utf-8").splitlines())}
    cases = [by_id[f"demo-{i}"] for i in range(1, 8)]
    wake_phrase = "语音助手"
    wake_cases = [{"turn_id": f"wake-{i}", "text": text, "expected": i == 0}
                  for i, text in enumerate((wake_phrase, "不用语音助手", "语音助手怎么用", "打开清单"))]
    torch.set_num_threads(2)
    asr = WenetRecognizer()
    reference_engine = DialogueEngine()
    audio_engines = {name: DialogueEngine() for name in ("attention", "ctc_greedy")}
    creation_control = DialogueEngine()
    turns = []
    wake_results = []
    with tempfile.TemporaryDirectory(prefix="mingtu-dialogue-probe-") as tmp:
        work = Path(tmp)
        (work / "cases.json").write_text(json.dumps(cases + wake_cases, ensure_ascii=False), encoding="utf-8")
        env = dict(os.environ, MINGTU_PROBE_DIR=tmp, MINGTU_PROBE_VOICE=voice)
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", RENDER_WAV],
                       env=env, check=True)
        for case in cases:
            key = case["turn_id"]
            wav = work / (key + ".wav")
            direct = decision(deliver(reference_engine, case))
            ref = normalize_spoken(case["text"])
            outputs = {}
            for name, engine in audio_engines.items():
                event = asr.recognize_wav(wav, key, decoder=name)
                if event["status"] == "error":
                    raise RuntimeError(event["error"])
                via_asr = decision(deliver(engine, {**event, "session_id": case["session_id"]}))
                outputs[name] = {"text": event["text"], "char_errors": edits(ref, normalize_spoken(event["text"])),
                                 "asr_status": event["status"], "asr_ms": event["asr_ms"],
                                 "decision": via_asr, "same_decision": direct == via_asr}
            # Isolate the effect of losing the checklist-creation turn. All other turns keep raw ASR.
            control = outputs["attention"]
            corrected_input = case if key == "demo-2" else {**case, "text": control["text"], "status": control["asr_status"]}
            control_result = decision(deliver(creation_control, corrected_input))
            turns.append({"turn_id": key, "reference": case["text"], "ref_chars": len(ref),
                          "audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                          "text_decision": direct, "decoders": outputs,
                          "creation_control_matches": control_result == direct})
        for case in wake_cases:
            event = asr.recognize_wav(work / (case["turn_id"] + ".wav"), case["turn_id"])
            if event["status"] == "error":
                raise RuntimeError(event["error"])
            wake_results.append({"input": case["text"], "expected": case["expected"], "text": event["text"],
                                 "wake_detected": matches_wake(event, wake_phrase)})
    relative_files = ("dialogue/__init__.py", "dialogue/engine.py", "dialogue/faq.py", "dialogue/demo.jsonl",
                      "data/faq/QA.csv", "data/faq/domain_terms.csv")
    summary = {name: {"char_errors": sum(t["decoders"][name]["char_errors"] for t in turns),
                      "matching_decisions": sum(t["decoders"][name]["same_decision"] for t in turns)}
               for name in ("attention", "ctc_greedy")}
    return {"source": "synthetic speech rendered directly to PCM WAV", "voice": voice,
            "d_files_sha256": {name: hashlib.sha256((dialogue_root / name).read_bytes()).hexdigest()
                               for name in relative_files},
            "reference_characters": sum(t["ref_chars"] for t in turns), "summary": summary,
            "wake_probe": {"test_phrase": wake_phrase, "cases": wake_results},
            "creation_control": "Only demo-2 uses the reference text. Other turns use raw attention output.",
            "turns": turns}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue-root", required=True, type=Path, help="checkout containing D's dialogue/ and data/faq/")
    parser.add_argument("--voice", default="Microsoft Huihui Desktop")
    args = parser.parse_args()
    report = run(args.dialogue_root.resolve(), args.voice)
    sys.stdout.buffer.write((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
