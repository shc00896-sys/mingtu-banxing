"""B 岗接入与唤醒适配层：A 的 16 kHz/单声道/PCM16 帧流 → 唤醒 → 听指令 → 断句 → WeNet → 交付。

状态机（每路音频流一个实例，模型常驻）：

    WAIT_WAKE ──唤醒词命中──▶ LISTEN ──断句得到片段──▶ TRANSCRIBE ──▶ DELIVER ──▶ WAIT_WAKE
        ▲                       │ 等待超时 / 过短 / 过长                              │
        └───────────────────────┴──────────────────────────────────────────────────┘

* 唤醒：exact 为整句匹配，trained 为同一 CTC 编码的冻结分类器加整句匹配。
* 断句：使用配置中的触发、预留和尾静音时长，在同一帧迭代器上分段调用 asr.endpoint.detect_utterance，
  并在外层记录全局采样偏移，用于核对首尾是否丢失。
* 转写：先把片段原样写成 16 kHz PCM16 WAV，再走 B 的正常入口 WenetRecognizer.recognize_wav，
  因此 A 收到的 audio 路径、C 读取的原声和 WeNet 识别的输入是同一个文件。

每轮交付给 A 的结构（DELIVER 事件）::

    {"event": "turn", "turn_id", "audio", "text", "status", "reason",
     "start_ms", "end_ms", "speech_ms", "asr_ms", "deliver_to_d", "d_status", ...}

status：ok / empty / too_short / timeout / no_speech / error。
规则：只有 status == "ok" 时 deliver_to_d=True，D 才以原始 text 执行；其余状态 text 为空，
A 播放提示，可按 d_status 交 D 取提示语（D 对非 ok 状态不改清单）。超时残句的识别结果
只放在 partial_text 供日志核对，绝不进入 text。
另有非轮次事件：wake（命中）、wake_reject（候选未命中）、no_wake（流结束仍未唤醒）。
"""

import json
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 320
FRAME_BYTES = 640
FOREVER_MS = 10 ** 9

D_STATUS = {"ok": "ok", "empty": "empty", "too_short": "no_speech", "no_speech": "no_speech",
            "timeout": "timeout", "error": "error"}


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wav_frames(path, frame_samples=FRAME_SAMPLES):
    """Yield 20 ms PCM16-LE frames from a 16 kHz mono WAV, as A's audio stream would."""
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError("需要 16 kHz、单声道、16 位 PCM WAV")
        while True:
            data = w.readframes(frame_samples)
            if not data:
                return
            yield data


def write_wav(path, pcm_bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm_bytes)
    return path


class FrameTap:
    """Iterator wrapper: counts consumed samples and records frames of the current call."""

    def __init__(self, frames):
        self._it = iter(frames)
        self.consumed = 0
        self.exhausted = False
        self.recorded = []

    def __iter__(self):
        return self

    def __next__(self):
        try:
            frame = next(self._it)
        except StopIteration:
            self.exhausted = True
            raise
        self.consumed += len(frame) // 2
        if self.recorded is not None:
            self.recorded.append(frame)
        return frame

    def mark(self, record):
        self.recorded = [] if record else None
        return self.consumed


def active_ms(pcm_bytes, threshold):
    """Span from first to last 20 ms frame whose RMS reaches the endpoint threshold."""
    x = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    n = len(x) // FRAME_SAMPLES
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(x[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES) ** 2, axis=1))
    loud = np.flatnonzero(rms >= threshold)
    if not len(loud):
        return 0.0
    return (loud[-1] - loud[0] + 1) * FRAME_SAMPLES / 16.0


class WakeAsrAdapter:
    def __init__(self, config, out_dir, session="s", recognizer=None, *, wake_head=None):
        self.base_config = dict(config)
        self.cfg = dict(config)
        from asr import endpoint, audio_contract
        self.endpoint, self.recognize = endpoint, audio_contract
        if recognizer is None:
            import torch
            from asr.recognize import WenetRecognizer
            torch.set_num_threads(int(config.get("threads", 2)))
            s1 = config.get("s1")
            recognizer = WenetRecognizer(s1) if s1 else WenetRecognizer()
        self.asr = recognizer
        self.out_dir = Path(out_dir)
        self.session = session
        self.turn_no = 0
        self.wake_no = 0
        self.threshold = 32768 * 10 ** (config["threshold_dbfs"] / 20)
        phrases = list(config["wake_phrases"]) + list(config.get("wake_aliases", []))
        self.wake_set = [p for p in phrases if self.recognize.normalize_spoken(p)]
        if not self.wake_set:
            raise ValueError("至少配置一个非空唤醒词")
        self.wake_head = None
        mode = config.get("wake_match", "exact")
        if mode == "trained":
            if set(self.wake_set) != {"小途小途", "小图小图"} or config.get("wake_decoder") != "ctc_greedy":
                raise ValueError("冻结分类器仅适用于小途小途及小图小图，解码须为 ctc_greedy")
            if wake_head is None:
                from asr.wake_head import WakeHead
                wake_head = WakeHead(self.asr)
            self.wake_head = wake_head
        elif mode != "exact":
            raise ValueError(f"未知唤醒模式 {mode}")

    # ------------------------------------------------------------------ helpers
    def _detect(self, tap, wait_ms, max_ms, *, record=False):
        base = tap.mark(record)
        seg = self.endpoint.detect_utterance(
            tap, threshold_dbfs=self.cfg["threshold_dbfs"], wait_ms=wait_ms, max_speech_ms=max_ms,
            trigger_ms=self.cfg.get("trigger_ms", self.endpoint.DEFAULT_TRIGGER_MS),
            pre_roll_ms=self.cfg.get("pre_roll_ms", self.endpoint.DEFAULT_PRE_ROLL_MS),
            end_silence_ms=self.cfg.get("end_silence_ms", self.endpoint.DEFAULT_END_SILENCE_MS),
        )
        return seg, base

    def _ms(self, samples):
        return round(samples / 16.0, 1)

    def _wake_check(self, seg, base):
        """Return (matched, info) for one candidate segment produced in WAIT_WAKE."""
        start = base + seg.start_sample
        info = {"start_ms": self._ms(start), "end_ms": self._ms(start + len(seg.pcm) // 2),
                "speech_ms": active_ms(seg.pcm, self.threshold)}
        if not (self.cfg["wake_min_ms"] <= info["speech_ms"] <= self.cfg["wake_max_ms"]):
            info.update(reason="duration_out_of_range", text="")
            return False, info
        self.wake_no += 1
        path = write_wav(self.out_dir / "wake" / f"{self.session}-w{self.wake_no:03d}.wav", seg.pcm)
        if self.wake_head is not None:
            import time
            started = time.perf_counter()
            pcm = np.frombuffer(seg.pcm, dtype="<i2")
            try:
                text, probability = self.wake_head.predict(pcm)
            except (RuntimeError, ValueError) as exc:
                return False, dict(info, audio=path.as_posix(), text="", reason="wake_inference_error", error=str(exc))
            exact = self.recognize.normalize_spoken(text) in self.wake_set
            accepted = exact or probability >= self.wake_head.threshold
            reason = "matched" if exact else ("trained_wake_rescue" if accepted else "text_mismatch")
            info.update(audio=path.as_posix(), text=text, head_probability=probability, reason=reason,
                        asr_ms=round((time.perf_counter() - started) * 1000, 2))
            return accepted, info
        ev = self.asr.recognize_wav(path, f"{self.session}-w{self.wake_no:03d}",
                                    decoder=self.cfg.get("wake_decoder", "ctc_greedy"))
        info.update(audio=path.as_posix(), text=ev.get("text", ""), asr_ms=ev.get("asr_ms"))
        matched = any(self.recognize.matches_wake(ev, p) for p in self.wake_set)
        info["reason"] = "matched" if matched else "text_mismatch"
        return matched, info

    def _turn(self, tap, base, seg):
        self.turn_no += 1
        turn_id = self.cfg.get("turn_id_format", "{session}-t{n:03d}").format(session=self.session, n=self.turn_no)
        ev = {"event": "turn", "turn_id": turn_id, "audio": None, "text": "", "status": None, "reason": seg.reason}
        if seg.status == "ok":
            start = base + seg.start_sample
            pcm = seg.pcm
        else:
            start = base
            pcm = b"".join(tap.recorded)
        end = start + len(pcm) // 2
        ev.update(start_ms=self._ms(start), end_ms=self._ms(end), start_sample=start, end_sample=end)
        if pcm:
            path = write_wav(self.out_dir / "turns" / f"{turn_id}.wav", pcm)
            ev["audio"] = path.as_posix()
        speech = active_ms(pcm, self.threshold) if pcm else 0.0
        ev["speech_ms"] = speech

        if seg.status == "ok":
            if speech < self.cfg["min_speech_ms"]:
                ev.update(status="too_short", reason=f"speech_ms<{self.cfg['min_speech_ms']}")
            else:
                asr = self.asr.recognize_wav(ev["audio"], turn_id, decoder=self.cfg.get("command_decoder", "attention"))
                ev.update(text=asr.get("text", ""), status=asr["status"], asr_ms=asr.get("asr_ms"),
                          decoder=asr.get("decoder"))
                if asr["status"] != "ok":
                    ev["reason"] = asr.get("reason") or asr.get("error")
        elif seg.status == "timeout" and seg.reason == "speech_too_long":
            ev.update(status="timeout", reason="speech_too_long")
            # 残句只转写进 partial_text 供日志核对，绝不放进 text、不交 D 执行。
            if ev["audio"]:
                asr = self.asr.recognize_wav(ev["audio"], turn_id + "-partial",
                                             decoder=self.cfg.get("command_decoder", "attention"))
                ev["partial_text"] = asr.get("text", "")
        elif seg.status == "timeout":           # waiting_for_speech：唤醒后一直没开口
            ev.update(status="empty", reason="no_speech_within_listen_wait")
        else:                                    # 流在听指令时结束
            ev.update(status="empty", reason=f"{seg.status}:{seg.reason}")
        ev["deliver_to_d"] = ev["status"] == "ok"
        ev["d_status"] = D_STATUS.get(ev["status"], "error")
        return ev

    # ------------------------------------------------------------------ main loop
    def _calibrate(self, frames):
        """可选：用流开头 calib_ms 估计底噪，阈值取 max(配置阈值, 底噪中位数 + margin_db)。

        只在开机/开流时做一次，校准帧原样放回流中，不丢采样。默认关闭（与 B 基线一致）。
        """
        ad = self.cfg.get("adaptive_threshold") or {}
        if not ad.get("enabled"):
            return frames
        it = iter(frames)
        head = []
        for frame in it:
            head.append(frame)
            if len(head) * 20 >= ad.get("calib_ms", 400):
                break
        if head:
            x = np.frombuffer(b"".join(head), dtype="<i2").astype(np.float32)
            n = len(x) // FRAME_SAMPLES
            if n:
                rms = np.sqrt(np.mean(x[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES) ** 2, axis=1))
                floor = 20 * np.log10(max(float(np.median(rms)), 1.0) / 32768)
                thr = min(max(self.cfg["threshold_dbfs"], floor + ad.get("margin_db", 10)), ad.get("max_dbfs", -15))
                self.calibration = {"noise_floor_dbfs": round(floor, 1), "threshold_dbfs": round(thr, 1)}
                self.cfg = {**self.cfg, "threshold_dbfs": thr}
                self.threshold = 32768 * 10 ** (thr / 20)

        def chain():
            yield from head
            yield from it
        return chain()

    def run(self, frames):
        """Consume A's frame iterator; yield wake / turn / no_wake events in stream order."""
        self.cfg = dict(self.base_config)
        self.threshold = 32768 * 10 ** (self.cfg['threshold_dbfs'] / 20)
        self.calibration = None
        tap = FrameTap(self._calibrate(frames))
        if self.calibration:
            yield {"event": "calibration", **self.calibration}
        state = "WAIT_WAKE"
        woke_since_turn = False
        rejects = 0
        first_turn_no = self.turn_no
        while not tap.exhausted or woke_since_turn:
            if state == "WAIT_WAKE":
                seg, base = self._detect(tap, FOREVER_MS, self.cfg["wake_max_ms"] + 1000)
                if seg.status != "ok":
                    if seg.status == "timeout" and seg.reason == "speech_too_long":
                        rejects += 1
                        yield {"event": "wake_reject", "reason": "segment_too_long",
                               "end_ms": self._ms(tap.consumed)}
                    continue
                matched, info = self._wake_check(seg, base)
                if matched:
                    yield {"event": "wake", **info}
                    state = "LISTEN"
                    woke_since_turn = True
                else:
                    rejects += 1
                    yield {"event": "wake_reject", **info}
            else:
                seg, base = self._detect(tap, self.cfg["listen_wait_ms"], self.cfg["max_speech_ms"], record=True)
                ev = self._turn(tap, base, seg)
                yield ev
                woke_since_turn = False
                if self.cfg.get("rewake_each_turn", True) or ev["status"] != "ok":
                    state = "WAIT_WAKE"
        if state == "WAIT_WAKE" and not woke_since_turn and self.turn_no == first_turn_no:
            yield {"event": "no_wake", "status": "no_wake", "rejected_candidates": rejects,
                   "stream_ms": self._ms(tap.consumed)}
