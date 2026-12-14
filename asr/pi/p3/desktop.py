"""Desktop reference worker, isolated from the parent's WeNet ONNX Runtime."""
import json
from pathlib import Path
import sys

import numpy as np
import sherpa_onnx

from asr.audio_contract import read_pcm


def main():
    if sherpa_onnx.__version__ != "1.12.40":
        raise ValueError("expected sherpa-onnx 1.12.40")
    root = Path(sys.argv[1])
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(root / "model.int8.onnx"), tokens=str(root / "tokens.txt"),
        language="zh", use_itn=False, num_threads=2, provider="cpu",
    )
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            audio = read_pcm(json.loads(line)).astype(np.float32) / 32768.0
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, audio)
            recognizer.decode_stream(stream)
            answer = {"text": stream.result.text}
        except Exception as exc:
            answer = {"error": type(exc).__name__}
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
