"""Run the existing four-case stream with the private ONNX backend in a 32-bit process."""

import argparse
import json
import os
import resource
import struct
import sys
import sysconfig
from pathlib import Path

from asr.pi.field import first
from asr.pi.onnx_backend import OnnxRecognizer
from asr.wake_stream import WakeAsrAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mic", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args()
    # The ELF loader already mapped this process' private dependencies. System arecord uses its own libraries.
    os.environ.pop("LD_LIBRARY_PATH", None)
    if (
        struct.calcsize("P") != 4
        or sysconfig.get_config_var("MULTIARCH") != "arm-linux-gnueabihf"
    ):
        raise RuntimeError("此交付入口须由包内 32 位 ARM hard-float 解释器运行")
    args.app = args.kit / "app"
    args.capture_only = False
    args.fixtures = None if args.mic else args.kit / "synthetic"

    def make_adapter(config, out, session):
        if (
            config.get("command_decoder") != "attention"
            or config.get("wake_match") != "trained"
        ):
            raise ValueError("此入口使用冻结训练配置和默认 attention")
        backend = OnnxRecognizer(args.kit / "model")
        return WakeAsrAdapter(config, out, session, backend, wake_head=backend)

    code = first(
        args,
        args.device,
        make_adapter=make_adapter,
        peak_mib=lambda: round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2
        ),
    )
    if "torch" in sys.modules:
        raise RuntimeError("推理进程意外载入 PyTorch")
    if not args.mic and code == 0:
        results = json.loads((args.out / "first.json").read_text("utf8"))[
            "trial_status"
        ]
        if len(results) != 4 or set(results.values()) != {"pass"}:
            print("固定回放与冻结预期不一致，请返回本次报告", flush=True)
            return 4
    return code


if __name__ == "__main__":
    raise SystemExit(main())
