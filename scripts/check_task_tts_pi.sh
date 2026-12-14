#!/bin/sh
# File generation probe only; does not claim physical speaker/listener acceptance.
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_dir"
tts_python=${TTS_PYTHON:-python3}
piper_executable=${PIPER_EXECUTABLE:-output/piper-armhf/piper/piper}
piper_model=${PIPER_MODEL:-output/piper-model/zh_CN-huayan-medium.onnx}
tts_output=${1:-output/pi-task-aware-01}
if [ -e "$tts_output" ] || [ -e "$tts_output.tar.gz" ]; then
    echo "Choose a new output name; existing results are preserved." >&2
    exit 2
fi
if [ ! -x "$piper_executable" ] || [ ! -f "$piper_model" ]; then
    echo "Native Piper assets are required; see tts/README.md." >&2
    exit 2
fi
mkdir -p "$tts_output"
"$tts_python" -c 'import json,platform,struct; print(json.dumps({"platform":platform.platform(),"python":platform.python_version(),"python_pointer_bits":struct.calcsize("P")*8,"scope":"file generation only"}))' > "$tts_output/device.json"
tts_status=0
"$tts_python" -B -m tts.task_cli tts/data/task_demo.jsonl --output "$tts_output/run" --piper-executable "$piper_executable" --piper-model "$piper_model" --pcm-gain 0.75 --cache-size 16 > "$tts_output/run.log" 2>&1 || tts_status=$?
cat "$tts_output/run.log"
tar -czf "$tts_output.tar.gz" "$tts_output"
echo "Return $tts_output.tar.gz even if generation failed."
echo "Expected: four WAVs and one stop control; no physical playback is performed."
exit "$tts_status"
