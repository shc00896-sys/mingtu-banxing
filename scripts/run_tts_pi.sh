#!/bin/sh
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_dir"
tts_python=${TTS_PYTHON:-python3}
if ! command -v espeak-ng >/dev/null 2>&1; then
    echo "Install espeak-ng on Raspberry Pi OS first: sudo apt-get install espeak-ng" >&2
    exit 2
fi
exec "$tts_python" -B -m tts --backend espeak-ng "$@"
