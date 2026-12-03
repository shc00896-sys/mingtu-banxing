"""Stream the text evidence of one named fixed-replay run to the SSH client."""

import io
import re
import sys
import zipfile
from pathlib import Path


def export(run):
    if not re.fullmatch(r"bench-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", run):
        raise ValueError("请输入 bench 打印的完整目录名")
    root = Path.home() / "mingtu-b-results"
    folder = root / run
    if folder.is_symlink() or not (folder / "report.json").is_file():
        raise ValueError("此轮尚无 report.json，请核对目录名和执行进度")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
        for subdir in (".", "wake", "demo", "commands/quiet", "commands/noise"):
            for file in sorted((folder / subdir).glob("*")):
                if file.suffix not in {".json", ".jsonl", ".csv"} or not file.is_file():
                    continue
                if not file.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("报告路径超出此轮目录")
                out.write(file, file.relative_to(folder).as_posix())
    return buffer.getvalue()


if __name__ == "__main__":
    try:
        sys.stdout.buffer.write(export(sys.argv[1]))
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
