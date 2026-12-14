# 明途·伴行 B 岗树莓派操作手册

当前 Pi 4 用户空间已确认是 armhf，Python 3.13.5、32 位。组长请从[当前 32 位操作说明](ARMHF.md)开始。下文保留 ARM64 发布包和通用主控接口。

电脑端基线为 `22e4e481e88ab07a2fd4ea25e0ba272309700d3a`，随包的清单任务取自正式 D 的 `a650dd30f5447d862228feaa97ad4293b2ac133b`。使用冻结唤醒头（阈值 0.9162448110116052）和默认 attention。训练、Windows 合成器、桌面和联网拉取模型均不属于板端运行依赖。设备的型号、麦克风、真声表现和时延须在板上另行记录。

## 组长与 APP 的操作入口

实体设备由组长统一操作。组长使用私发的离线 ZIP，按[组长上板操作](LEADER.md)执行一行命令。脚本自动检查实际 Python 和用户空间、验证软件包、安装 B 专属环境，先做固定合成回放，再提示四段实录，最后生成可私发的结果 ZIP。安静和真实室内噪声下的各 30 条指令另行启动。B 成员可在电脑端查收证据。

## 扩展回放与 A 的接口联调

如需诊断全套基线，组长 APP 可进入首测安装目录下的 app，在同一份 B 环境内执行：

```sh
../venv/bin/python -B -m asr.pi.bench --phase all --out ~/mingtu-b-results
```

该回放用文件验证 20 个唤醒场景、合成安静／数字白噪声各 30 条领域指令与正式 D 的七轮任务。报告保留 CER、关键词、指令和直接文本的一致性、逐轮清单状态、唤醒与解码时延、冷加载及进程峰值内存。细分阶段为 runtime、wake、commands、demo。完整七轮另有 `asr.pi.record demo`。当前给组长的首轮只需四次短录，D 的既有五条无需重采。

B 的离线环境在当前用户的 `~/.local/share/mingtu-b/releases/`。WeNet 检查点 58,473,184 字节、冻结头 986 字节，CPython 3.11–3.14、ARM64、glibc ≥ 2.28。CPU 版 torch 和 torchaudio 同为 2.11.0。安装后验证两库并真实计算 fbank。额外构建材料见[模块说明](../README.md)；transfer.py 保留给已有自管远程环境的维护者。

## A 岗接入

由 A 持有实际输入流，给 B 一次初始化的适配器。A 的采音线程必须能在同步推理期间继续收帧；使用有界缓冲，丢帧、读设备异常后关闭本次流并记录原因，重新开流时留出底噪校准段。每帧为 16 kHz、单声道、PCM16 小端的原始 bytes，320 个采样／640 字节／20 ms，WAV 文件末帧可短。设备给出其他格式时，在 A 的采集边界显式变换为上述格式。片段输出目录由 A 指定并拥有写权限。

```python
from pathlib import Path
from asr.wake_stream import WakeAsrAdapter, load_config

adapter = WakeAsrAdapter(
    load_config("asr/wake_config_trained.json"),
    Path.home() / "mingtu-b-results" / "session-001",
    session="session-001",
)
for event in adapter.run(pcm_frames):
    if event["event"] == "turn" and event["deliver_to_d"]:
        # 此处调用已有 C 与 D。相同业务会话沿用同一个 session_id。
        on_recognized(event["turn_id"], event["audio"], event["text"])
```

`pcm_frames` 和 `on_recognized` 由 A 提供。一个会话一个适配器，避免逐轮加载；新业务会话使用新会话编号和独立目录，避免重名覆盖。适配器读的是迭代器，不额外开麦。A 自己开麦时可用 `asr.pi.microphone.mic_owner()` 将打开至关闭整个区间包住。双方须在同一用户和同一锁路径下运行，或预先约定一个双方有权限的 `MINGTU_MIC_LOCK`。不同进程若不遵守此锁，仍需人工协调设备归属。A 在持有麦克风时使用文件回放检验 B；启动 B 独立真麦前由 A 正常释放设备，结束后按原接法交还。

非轮次事件有 calibration、wake、wake_reject、no_wake。turn 的 turn_id 关联 WAV、C 和 D；audio 在已有切片时指向 WAV，可能为空；start_ms/end_ms 是流内位置，speech_ms 是语音时长，asr_ms 是计算耗时。status 取 ok、empty、too_short、no_speech、timeout、error。只有 ok 且 deliver_to_d 为真时，将 audio 交 C，将原始 text 和可用 perception 交正式 D 的 handle_turn；C 缺失用无感知默认回复。其余情况记录 reason、d_status，提示用户重说并跳过任务执行。timeout 的 partial_text 仅供诊断。若推理器初始化抛错、设备提前退出或记录报告为 failed，应保留报错并退出这一轮。A 的播放、清单和系统服务均由 A 原流程管理。

在板端已解开的 app 目录中，`../venv/bin/python -B -m asr.pi.live --wav fixtures/wake/streams/n01_wake_faq.wav` 可复现相同 B 事件，无需开启 A 的主控。
