"""Shared explicit options for optional local Piper backends."""
from pathlib import Path


def add_piper_options(parser):
    parser.add_argument("--piper-model", type=Path, help="existing local ONNX model; no automatic download")
    parser.add_argument("--piper-executable", type=Path, help="existing native CLI for --backend piper-cli")
    parser.add_argument("--pcm-gain", type=float, default=1.0, help="PCM output gain in (0,1], default 1")


def backend_options(parser, args):
    if not 0 < args.pcm_gain <= 1:
        parser.error("--pcm-gain must be greater than 0 and at most 1")
    options = {"pcm_gain": args.pcm_gain}
    if args.backend in {"piper", "piper-cli"}:
        if not args.piper_model:
            parser.error("--piper-model is required for the selected backend")
        options["model_path"] = args.piper_model
    if args.backend == "piper-cli":
        if not args.piper_executable:
            parser.error("--piper-executable is required for piper-cli")
        options["executable"] = args.piper_executable
    return options
