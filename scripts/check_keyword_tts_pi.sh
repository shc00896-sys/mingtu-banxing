#!/bin/sh
# New keyword editing + same-text cache probe; no speaker/microphone claims.
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_dir"
tts_python=${TTS_PYTHON:-python3}
piper_executable=${PIPER_EXECUTABLE:-output/piper-armhf/piper/piper}
piper_model=${PIPER_MODEL:-output/piper-model/zh_CN-huayan-medium.onnx}
tts_output=${1:-output/pi-keyword-01}
tts_trials=${TTS_TRIALS:-3}
if [ -e "$tts_output" ] || [ -e "$tts_output.tar.gz" ]; then
    echo "Choose a new output name; previous data are preserved." >&2
    exit 2
fi
mkdir -p "$tts_output"
tts_status=0
"$tts_python" -B -m tts.probe_keyword --output "$tts_output/run" --trials "$tts_trials" --piper-executable "$piper_executable" --piper-model "$piper_model" --pcm-gain 0.75 --cache-size 16 > "$tts_output/run.log" 2>&1 || tts_status=$?
cat "$tts_output/run.log"
tar -czf "$tts_output.tar.gz" "$tts_output"
echo "Return $tts_output.tar.gz; generation only, no automatic playback."
exit "$tts_status"
