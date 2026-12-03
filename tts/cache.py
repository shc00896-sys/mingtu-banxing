"""Bounded instance-local cache of validated raw segments; no disk persistence."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import shutil


def reused_details(original: dict, origin: str) -> dict:
    item = deepcopy(original)
    for field in ("model_load_ms", "cpu_model_reused", "batch_subprocess_ms",
                  "cpu_model_reused_within_request", "resident_across_requests"):
        item.pop(field, None)
    item.update(cache_hit=True, cache_origin=origin)
    return item


class SegmentCache:
    def __init__(self, backend, capacity: int, *, max_bytes: int = 8 * 1024 * 1024):
        self.backend, self.name = backend, backend.name
        self.capacity, self.max_bytes = capacity, max_bytes
        self.entries = OrderedDict()
        self.bytes_used = 0

    def synthesize_batch(self, segments: list[dict], folder: Path, rate: str) -> list[dict]:
        from .engine import inspect_wav
        details = [None] * len(segments)
        missing = []
        first_missing = {}
        aliases = []
        for index, segment in enumerate(segments):
            key = (segment["text"], rate)
            entry = self.entries.get(key)
            if entry is None:
                if key in first_missing:
                    aliases.append((index, first_missing[key]))
                else:
                    first_missing[key] = index
                    missing.append((index, segment))
                continue
            self.entries.move_to_end(key)
            pcm, original = entry
            (folder / f"part-{index}.wav").write_bytes(pcm)
            # These fields describe a subprocess/model execution, which a hit
            # does not perform. Keep model/config/voice identity and parameters.
            details[index] = reused_details(original, "previous_request")
        if missing:
            work = folder / "uncached"
            work.mkdir()
            batch = getattr(self.backend, "synthesize_batch", None)
            if callable(batch):
                rendered = batch([segment for _, segment in missing], work, rate)
                if not isinstance(rendered, list) or len(rendered) != len(missing):
                    raise RuntimeError("cached backend returned an invalid segment manifest")
            else:
                rendered = [self.backend.synthesize(segment["text"], work / f"part-{number}.wav", rate)
                            for number, (_, segment) in enumerate(missing)]
            staged = []
            for number, (index, segment) in enumerate(missing):
                path = work / f"part-{number}.wav"
                inspect_wav(path)
                item = deepcopy(rendered[number] or {})
                item["cache_hit"] = False
                details[index] = item
                pcm = path.read_bytes() if path.stat().st_size <= self.max_bytes else None
                staged.append(((segment["text"], rate), pcm, deepcopy(item)))
                path.replace(folder / f"part-{index}.wav")
            # Do not retain successful fragments from a failed batch.
            for key, pcm, item in staged:
                if pcm is None:
                    continue
                if key in self.entries:
                    self.bytes_used -= len(self.entries.pop(key)[0])
                self.entries[key] = (pcm, item)
                self.bytes_used += len(pcm)
                while len(self.entries) > self.capacity or self.bytes_used > self.max_bytes:
                    self.bytes_used -= len(self.entries.popitem(last=False)[1][0])
        for index, first in aliases:
            shutil.copyfile(folder / f"part-{first}.wav", folder / f"part-{index}.wav")
            details[index] = reused_details(details[first], "same_request")
        return details
