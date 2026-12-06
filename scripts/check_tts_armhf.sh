#!/bin/sh
# File synthesis only. The speaker and main-controller checks remain on site.
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_dir"
tts_python=${TTS_PYTHON:-python3}
piper_executable=${PIPER_EXECUTABLE:-output/piper-armhf/piper/piper}
piper_model=${PIPER_MODEL:-output/piper-model/zh_CN-huayan-medium.onnx}
tts_output=${1:-output/pi-piper-armhf-01}
if [ -e "$tts_output" ] || [ -e "$tts_output.tar.gz" ]; then
    echo "Choose a new output name; existing results will be preserved." >&2
    exit 2
fi
if [ ! -x "$piper_executable" ] || [ ! -f "$piper_model" ]; then
    echo "Download the native runtime and local voice first; see tts/README.md." >&2
    exit 2
fi
mkdir -p "$tts_output"
"$tts_python" -c 'import json,platform,struct; print(json.dumps({"platform":platform.platform(),"python":platform.python_version(),"python_pointer_bits":struct.calcsize("P")*8}))' > "$tts_output/device.json"
tts_status=0
"$tts_python" -B -m tts.doctor --backend piper-cli --piper-executable "$piper_executable" --piper-model "$piper_model" --pcm-gain 0.75 --output "$tts_output/check" > "$tts_output/check.log" 2>&1 || tts_status=$?
cat "$tts_output/check.log"
if [ "$tts_status" -eq 0 ]; then
    "$tts_python" -B -m tts.evaluate --backend piper-cli --piper-executable "$piper_executable" --piper-model "$piper_model" --pcm-gain 0.75 --output "$tts_output/evaluation" > "$tts_output/evaluation.log" 2>&1 || tts_status=$?
    cat "$tts_output/evaluation.log"
fi
tar -czf "$tts_output.tar.gz" "$tts_output"
echo "Return $tts_output.tar.gz even if synthesis failed."
echo "If successful, play $tts_output/check/audio/normal.wav and $tts_output/check/audio/slow.wav and report the listening results."
exit "$tts_status"
