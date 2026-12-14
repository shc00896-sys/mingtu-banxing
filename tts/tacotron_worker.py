"""Isolated one-segment course CPU inference worker, invoked by TacotronBackend."""
import contextlib
import faulthandler
import json
import sys
from pathlib import Path

from .tacotron import _TacotronCPU


def main():
    faulthandler.enable()
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    with contextlib.redirect_stdout(sys.stderr):
        backend = _TacotronCPU(**request["options"])
        details = backend.synthesize(request["text"], Path(request["path"]), request["rate"])
    sys.stdout.buffer.write((json.dumps(details, ensure_ascii=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
