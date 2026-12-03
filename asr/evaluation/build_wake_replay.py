"""生成回放测试集：系统 TTS 直接写 WAV（静音，不经扬声器），再数字拼接静音、合成噪声、提示音。

来源登记：全部为“电脑合成样音 / 文件回放”（Microsoft Huihui Desktop，16 kHz 单声道 PCM16），
噪声为固定种子的数字白噪声或低频“嗡嗡”合成声，SNR 相对源语音有效段均方根计算。
输出到指定目录的 clips/、streams/ 和 manifest.json。
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 16_000
SEED = 20261201
VOICE = "Microsoft Huihui Desktop"

PHRASES = {
    "wake": "小途小途",
    "neg_nihao": "你好小途",
    "neg_tudou": "小土豆",
    "neg_tutu": "小兔小兔",
    "neg_buyong": "不用叫小途小途",
    "neg_xiaotu": "小途",
    "cmd_faq": "想带导盲犬坐火车需要什么证件",
    "cmd_create": "帮我创建出门清单",
    "cmd_add": "把水杯也加上",
    "cmd_list": "清单里有什么",
    "cmd_long": "帮我把水杯雨伞钥匙手机充电宝公交卡眼镜和导盲犬的牵引绳还有降压药口罩纸巾钱包身份证全部加到明天去图书馆的出门清单里面然后再读一遍给我听听看对不对",
}

RENDER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
  $s.SetOutputToNull(); $s.SelectVoice($env:RV_VOICE)
  $fmt = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,
     [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
  $items = Get-Content -LiteralPath $env:RV_LIST -Raw -Encoding UTF8 | ConvertFrom-Json
  foreach ($p in $items.PSObject.Properties) {
    $s.SetOutputToWaveFile((Join-Path $env:RV_OUT ($p.Name + '.wav')), $fmt); $s.Speak($p.Value); $s.SetOutputToNull()
  }
} finally { $s.Dispose() }
"""


def read(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SR)
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int16)


def write(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.asarray(x, dtype="<i2").tobytes())


def trim(x, amp=64):
    """Cut TTS lead/trail digital silence; keep 20 ms margin. Returns clip whose active span is known."""
    idx = np.flatnonzero(np.abs(x.astype(np.int32)) > amp)
    a, b = max(idx[0] - 320, 0), min(idx[-1] + 321, len(x))
    return x[a:b]


def active_bounds(x, amp=64):
    idx = np.flatnonzero(np.abs(x.astype(np.int32)) > amp)
    return int(idx[0]), int(idx[-1]) + 1


def sil(ms):
    return np.zeros(int(SR * ms / 1000), dtype=np.int16)


def beep(ms, freq=1000, dbfs=-20):
    t = np.arange(int(SR * ms / 1000)) / SR
    return (32767 * 10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t)).astype(np.int16)


class Stream:
    def __init__(self):
        self.parts, self.n, self.marks = [], 0, []

    def add(self, x, label=None, kind=None, text=None, clip=None):
        if label:
            a, b = active_bounds(x)
            self.marks.append({"label": label, "kind": kind, "text": text, "clip": clip,
                               "clip_start": self.n, "clip_end": self.n + len(x),
                               "active_start": self.n + a, "active_end": self.n + b})
        self.parts.append(x.astype(np.int16)); self.n += len(x)
        return self

    def pcm(self):
        return np.concatenate(self.parts) if self.parts else np.zeros(0, np.int16)


def add_noise(x, marks, snr_db, kind, rng):
    speech = np.concatenate([x[m["active_start"]:m["active_end"]].astype(np.float64)
                             for m in marks if m["kind"] in ("wake", "command")])
    p_s = np.mean(speech ** 2)
    if kind == "white":
        n = rng.standard_normal(len(x))
    else:  # hum: 100 Hz + 200 Hz 低频嗡声 + 少量白噪，模拟家电底噪
        t = np.arange(len(x)) / SR
        n = np.sin(2 * np.pi * 100 * t) + 0.5 * np.sin(2 * np.pi * 200 * t) + 0.3 * rng.standard_normal(len(x))
    n *= np.sqrt(p_s / (np.mean(n ** 2) * 10 ** (snr_db / 10)))
    return np.clip(x.astype(np.float64) + n, -32768, 32767).astype(np.int16), round(10 * np.log10(p_s / np.mean(n ** 2)), 2)


def noise_only(ms, dbfs, rng):
    n = rng.standard_normal(int(SR * ms / 1000))
    n *= 32768 * 10 ** (dbfs / 20) / np.sqrt(np.mean(n ** 2))
    return n.astype(np.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="生成的 WAV 和清单目录")
    data = parser.parse_args().out
    clips_dir = data / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="b-wake-tts-") as tmp:
        lst = Path(tmp) / "list.json"
        lst.write_text(json.dumps(PHRASES, ensure_ascii=False), encoding="utf-8")
        env = dict(os.environ, RV_VOICE=VOICE, RV_LIST=str(lst), RV_OUT=tmp)
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", RENDER], env=env, check=True)
        clips = {}
        for k in PHRASES:
            x = trim(read(Path(tmp) / f"{k}.wav"))
            write(clips_dir / f"{k}.wav", x)
            clips[k] = x

    def S(*items):
        s = Stream()
        for it in items:
            if isinstance(it, (int, float)):
                s.add(sil(it))
            elif isinstance(it, tuple):           # ("beep", ms)
                s.add(beep(it[1]), label="beep", kind="command", text="", clip=f"beep_{it[1]}ms")
            else:
                kind = "wake" if it == "wake" else ("negative" if it.startswith("neg") else "command")
                s.add(clips[it], label=it, kind=kind, text=PHRASES[it], clip=f"clips/{it}.wav")
        return s

    rng = np.random.default_rng(SEED)
    cases = []

    def case(cid, group, stream, expect, note, noise=None, snr=None):
        x = stream.pcm()
        info = {}
        if noise:
            x, real = add_noise(x, stream.marks, snr, noise, rng)
            info = {"noise": noise, "snr_db_target": snr, "snr_db_actual": real}
        path = data / "streams" / f"{cid}.wav"
        write(path, x)
        cases.append({"case_id": cid, "group": group, "stream": f"streams/{cid}.wav",
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "duration_ms": round(len(x) / 16, 1), "marks": stream.marks,
                      "expect": expect, "note": note, "source": "电脑合成样音/文件回放", **info})

    ok = lambda text: {"wakes": 1, "turns": [{"status": "ok", "ref": text, "to_d": True}]}
    neg = {"wakes": 0, "turns": []}
    case("n01_wake_faq", "正常唤醒+指令", S(800, "wake", 1000, "cmd_faq", 1500), ok(PHRASES["cmd_faq"]), "唤醒后 1 s 说 FAQ 指令")
    case("n02_wake_add", "正常唤醒+指令", S(500, "wake", 700, "cmd_add", 1200), ok(PHRASES["cmd_add"]), "间隔 0.7 s（>0.5 s 断句静音）")
    case("n03_wake_list_tightgap", "正常唤醒+指令", S(500, "wake", 600, "cmd_list", 1200), ok(PHRASES["cmd_list"]), "间隔 0.6 s，贴近断句阈值")
    for k in ("neg_nihao", "neg_tudou", "neg_tutu", "neg_buyong", "neg_xiaotu"):
        case(f"f_{k}", "相似负例", S(800, k, 1000, "cmd_add", 1500), neg, f"近音/包含唤醒词：{PHRASES[k]}，随后说指令不应被执行")
    case("b01_white_snr20", "背景声/底噪", S(800, "wake", 1000, "cmd_faq", 1500), ok(PHRASES["cmd_faq"]), "全程白噪 SNR 20 dB", "white", 20)
    case("b02_white_snr10", "背景声/底噪", S(800, "wake", 1000, "cmd_faq", 1500), ok(PHRASES["cmd_faq"]), "全程白噪 SNR 10 dB", "white", 10)
    case("b03_hum_snr15", "背景声/底噪", S(800, "wake", 1000, "cmd_add", 1500), ok(PHRASES["cmd_add"]), "低频嗡声 SNR 15 dB", "hum", 15)
    s = Stream().add(noise_only(8000, -50, rng))
    case("b04_noise_only_-50dBFS", "背景声/底噪", s, neg, "只有 -50 dBFS 白噪底噪（低于 -40 阈值）")
    s = Stream().add(noise_only(8000, -30, rng))
    case("b05_noise_only_-30dBFS", "背景声/底噪", s, neg, "只有 -30 dBFS 白噪（高于阈值，持续触发能量检测）")
    case("e01_wake_then_silence", "空输入", S(500, "wake", 7000), {"wakes": 1, "turns": [{"status": "empty", "to_d": False}]}, "唤醒后 7 s 不说话（听指令等待 5 s）")
    case("e02_all_silence", "空输入", S(6000), neg, "6 s 数字静音，无唤醒")
    case("e03_zero_length", "空输入", Stream(), neg, "零帧流")
    case("s01_wake_beep160", "过短", S(500, "wake", 1000, ("beep", 160), 1500), {"wakes": 1, "turns": [{"status": "too_short", "to_d": False}]}, "唤醒后仅 160 ms 提示音/咳嗽样短声")
    case("t01_wake_long_command", "超时", S(500, "wake", 1000, "cmd_long", 1500), {"wakes": 1, "turns": [{"status": "timeout", "to_d": False}]}, "指令超过 8 s 最长录音，残句不得交 D 执行")
    case("c01_two_turns_create_add", "连续两轮", S(500, "wake", 1000, "cmd_create", 1500, "wake", 1000, "cmd_add", 1500),
         {"wakes": 2, "turns": [{"status": "ok", "ref": PHRASES["cmd_create"], "to_d": True},
                                {"status": "ok", "ref": PHRASES["cmd_add"], "to_d": True}]}, "同一会话：建清单 → 加水杯，查 D 状态")
    case("c02_two_turns_faq_list", "连续两轮", S(500, "wake", 1000, "cmd_faq", 1500, "wake", 1000, "cmd_list", 1500),
         {"wakes": 2, "turns": [{"status": "ok", "ref": PHRASES["cmd_faq"], "to_d": True},
                                {"status": "ok", "ref": PHRASES["cmd_list"], "to_d": True}]}, "FAQ → 查清单（未建清单，D 应澄清）")
    manifest = {"voice": VOICE, "seed": SEED, "sample_rate": SR, "phrases": PHRASES,
                "clips_sha256": {k: hashlib.sha256((clips_dir / f"{k}.wav").read_bytes()).hexdigest() for k in PHRASES},
                "boundary_rule": "active_start/active_end = 源片段中 |x|>64 的首末采样（流内绝对采样号）",
                "cases": cases}
    (data / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(cases)} cases written to {data}")


if __name__ == "__main__":
    main()
