"""Render per-unit rate groups and retain bounded, session-scoped replay indexes."""
import copy
import hashlib
import json
import math
import subprocess
import tempfile
import time
import uuid
import wave
from collections import OrderedDict
from pathlib import Path

from .cache import SegmentCache


class _ScaledAdapter:
    def __init__(self, backend):
        self.backend, self.name = backend, backend.name

    def synthesize_batch(self, segments, folder, scale):
        return self.backend.synthesize_scaled_batch(segments, folder, scale)


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(label + " must be a nonempty string of at most 128 characters")
    return value


class ReplayIndex:
    def __init__(self, *, max_entries=32, max_bytes=128 * 1024):
        self.entries = OrderedDict()
        self.bytes_used, self.max_entries, self.max_bytes = 0, max_entries, max_bytes

    def contains(self, session_id, turn_id):
        return (session_id, turn_id) in self.entries

    def add(self, session_id, turn_id, plan):
        fields = ["unit_id", "text", "kind", "critical", "scale", "pause_ms", "start_char", "end_char"]
        item = {"units": [{k: u[k] for k in fields} for u in plan["units"]],
                "source_plan_sha256": plan["plan_sha256"], "base_rate": plan["base_rate"], "task_type": plan["task_type"]}
        item['render_method'] = plan.get('render_method', 'native')
        size = len(json.dumps(item, ensure_ascii=False).encode())
        if size > self.max_bytes:
            return False
        key = session_id, turn_id
        if key in self.entries:
            self.bytes_used -= self.entries.pop(key)[1]
        self.entries[key] = item, size
        self.bytes_used += size
        while len(self.entries) > self.max_entries or self.bytes_used > self.max_bytes:
            self.bytes_used -= self.entries.popitem(last=False)[1][1]
        return True

    def select(self, session_id, source_turn_id, unit_ids):
        _identifier(session_id, "session_id")
        _identifier(source_turn_id, "source_turn_id")
        if not isinstance(unit_ids, list) or not 1 <= len(unit_ids) <= 64 or any(not isinstance(x, str) for x in unit_ids) or len(set(unit_ids)) != len(unit_ids):
            raise ValueError("unit_ids must contain 1 to 64 distinct unit IDs")
        key = session_id, source_turn_id
        if key not in self.entries:
            raise ValueError("source turn is absent or evicted in this session")
        source = self.entries[key][0]
        lookup = {u["unit_id"]: i for i, u in enumerate(source["units"])}
        if any(k not in lookup for k in unit_ids):
            raise ValueError("unknown replay unit ID")
        indexes = [lookup[k] for k in unit_ids]
        if indexes != sorted(indexes):
            raise ValueError("replay units must keep their source order")
        self.entries.move_to_end(key)
        return copy.deepcopy(source), [copy.deepcopy(source["units"][i]) for i in indexes]


class TaskRenderer:
    def __init__(self, output_dir, backend, *, gain=1.0, cache_size=0):
        if not callable(getattr(backend, "synthesize_scaled_batch", None)):
            raise ValueError("task synthesis requires an explicitly scale-capable backend (piper-cli)")
        self.output_dir, self.backend, self.gain = Path(output_dir).resolve(), backend, gain
        self.cache = SegmentCache(_ScaledAdapter(backend), cache_size)
        # Share the previous 8 MiB keyword budget between native and edited WAVs.
        self.keyword_cache = SegmentCache(_ScaledAdapter(backend), cache_size, max_bytes=4*1024*1024)
        from .stretch import StretchCache
        self.stretch_cache = StretchCache(cache_size)
        self.index = ReplayIndex()

    def render(self, plan, *, turn_id=None, session_id=None):
        from .engine import apply_pcm_gain, inspect_wav
        if turn_id is not None:
            _identifier(turn_id, "turn_id")
        if session_id is not None:
            _identifier(session_id, "session_id")
        if session_id is not None and turn_id is None:
            raise ValueError("indexed task synthesis requires turn_id")
        if session_id is not None and self.index.contains(session_id, turn_id):
            raise ValueError("turn_id already exists in this session")
        for attribute, field in [("model_sha256", "voice_model_sha256"), ("config_sha256", "voice_config_sha256")]:
            actual = getattr(self.backend, attribute, None)
            if actual is not None and actual != plan[field]:
                raise ValueError("duration predictor voice fingerprint does not match synthesis backend")
        started = time.perf_counter()
        result = {"status": "error", "audio": None, "turn_id": turn_id, "session_id": session_id,
                  "text": plan["source_text"], "speech_rate": plan["base_rate"], "backend": self.backend.name,
                  "pcm_gain": self.gain, "prosody_plan": copy.deepcopy(plan)}
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".task-", dir=self.output_dir) as d:
                folder = Path(d)
                groups = OrderedDict()
                keyword = plan.get('render_method') == 'wsola-v1'
                for i, u in enumerate(plan["units"]):
                    groups.setdefault(1.0 if keyword else u["scale"], []).append(i)
                details = [None] * len(plan["units"])
                group_results = []
                for group_number, (scale, indexes) in enumerate(groups.items()):
                    work = folder / f"group-{group_number}"
                    work.mkdir()
                    active_cache = self.keyword_cache if keyword else self.cache
                    batch = active_cache.synthesize_batch([plan["units"][i] for i in indexes], work, scale)
                    for local_index, index in enumerate(indexes):
                        source = work / f"part-{local_index}.wav"
                        target = folder / f"part-{index}.wav"
                        if keyword:
                            batch[local_index].update(self.stretch_cache.render(source, target, plan['units'][index]['scale']))
                        else:
                            source.replace(target)
                        details[index] = batch[local_index]
                    group_results.append({"scale": scale, "units": len(indexes),
                                          "cache_hits": sum(bool(x.get("cache_hit")) for x in batch),
                                          "cache_misses": sum(not x.get("cache_hit", False) for x in batch)})
                joined, timeline, offset, rate = folder / "joined.wav", [], 0, None
                with wave.open(str(joined), "wb") as sink:
                    sink.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                    for i, u in enumerate(plan["units"]):
                        path = folder / f"part-{i}.wav"
                        info = inspect_wav(path)
                        if rate is None:
                            rate = info["sample_rate"]
                            sink.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                        if info["sample_rate"] != rate:
                            raise ValueError("task unit sample rates differ")
                        with wave.open(str(path), "rb") as src:
                            sink.writeframes(src.readframes(src.getnframes()))
                        pause_frames = round(rate * u["pause_ms"] / 1000)
                        sink.writeframes(b"\0\0" * pause_frames)
                        end_content = offset + info["frames"]
                        timeline.append({**copy.deepcopy(u), **details[i], "start_frame": offset,
                                         "content_end_frame": end_content, "end_frame": end_content + pause_frames,
                                         "measured_unit_duration_s": info["duration_s"]})
                        offset = end_content + pause_frames
                        if offset > rate * 600:
                            raise ValueError("task audio exceeds ten minutes")
                apply_pcm_gain(joined, self.gain)
                info = inspect_wav(joined)
                assert info["frames"] == offset
                digest = hashlib.sha256(joined.read_bytes()).hexdigest()
                destination = self.output_dir / (uuid.uuid4().hex + ".wav")
                joined.replace(destination)
            indexed = self.index.add(session_id, turn_id, plan) if session_id is not None else False
            actual_duration = info["frames"] / info["sample_rate"]
            result.update(status="ok", audio=str(destination), **info, sha256=digest, units=timeline,
                          scale_groups=group_results, cache_hits=sum(x["cache_hits"] for x in group_results),
                          cache_misses=sum(x["cache_misses"] for x in group_results),
                          cache_storage_bytes=(self.keyword_cache if keyword else self.cache).bytes_used,
                          stretch_cache_hits=sum(bool(x.get('stretch_cache_hit')) for x in details),
                          stretch_cache_storage_bytes=self.stretch_cache.bytes_used,
                          native_groups_with_misses=sum(x["cache_misses"] > 0 for x in group_results),
                          actual_within_budget=actual_duration <= plan["budget_s"],
                          actual_budget_excess_s=max(0, actual_duration - plan["budget_s"]),
                          replay_indexed=indexed, replay_index_entries=len(self.index.entries),
                          replay_index_serialized_bytes=self.index.bytes_used)
        except (RuntimeError, ValueError, OSError, ImportError, wave.Error, TimeoutError, subprocess.TimeoutExpired) as error:
            result.update(status="error", audio=None, error=str(error))
        result["tts_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result

    def replay_plan(self, session_id, source_turn_id, unit_ids, predictor, *, requested_rate=None):
        source, units = self.index.select(session_id, source_turn_id, unit_ids)
        if requested_rate is not None and requested_rate != source["base_rate"]:
            raise ValueError("indexed replay preserves source rate; use a new task synthesis to change rate")
        units[-1]["pause_ms"] = 0
        text, offset = "".join(u["text"] for u in units), 0
        for u in units:
            u["start_char"], offset = offset, offset + len(u["text"])
            u["end_char"] = offset
            u["predicted_duration_s"] = predictor.predict(u["text"], u["scale"])
            u["conservative_duration_s"] = predictor.upper(u["text"], u["scale"])
            u["utility"] = 0
        budget = sum(u["conservative_duration_s"] + u["pause_ms"]/1000 for u in units)
        plan = {"schema": "task-speech-plan-v1", "policy": "indexed-replay", "task_type": source["task_type"],
                "source_text": text, "normalized_text": text, "base_rate": source["base_rate"], "units": units,
                "budget_s": budget, "budget_origin": "selected_units_preserving_source_scale",
                "budget_feasible_on_prediction": True,
                "predicted_total_s": sum(u["predicted_duration_s"] + u["pause_ms"]/1000 for u in units),
                "conservative_total_s": budget, "proxy_utility": 0, "utility_is_heuristic": True,
                "human_comprehension_validated": False, "replay_source_turn_id": source_turn_id,
                "replay_unit_ids": unit_ids, "replay_source_plan_sha256": source["source_plan_sha256"], **predictor.identity()}
        if source['render_method'] == 'wsola-v1':
            plan['render_method'] = 'wsola-v1'
            for u in units:
                u['predicted_duration_s'] = predictor.predict(u['text'],1)*u['scale']
                u['conservative_duration_s'] = predictor.upper(u['text'],1)*u['scale']
            plan['predicted_total_s'] = sum(u['predicted_duration_s']+u['pause_ms']/1000 for u in units)
            plan['budget_s'] = plan['conservative_total_s'] = sum(u['conservative_duration_s']+u['pause_ms']/1000 for u in units)
        plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return plan
