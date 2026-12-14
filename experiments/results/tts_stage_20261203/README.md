# E 岗阶段交付（2026-12-03）

本阶段交付离线合成模块、已有树莓派证据、桌面文件联调和实验分析。正式真人复述/清晰度实验后置到下一阶段，已有材料原样保留，当前不要求补填表，也不将它作为 A 接入 E 的前置条件。

**后续回传已核对：** A 的 11 轮设备播放/停止日志和板端缓存观察已收到；虚拟采集通过，真实麦克风仍待测，手机文件中的两条转写错误未能建立清单。见 [设备联调记录](../tts_pi_integration_20261203/README.md)。本目录 `stage-status.json` 和桌面数据保留为交付时快照，最新状态以该设备记录为准。

## 已完成的范围

| 工作 | 当前证据 |
| --- | --- |
| 真实树莓派原生 Piper 合成 | 2 条诊断 + 15 条对照 WAV 的格式、帧数和哈希通过；模型/程序指纹匹配 |
| 两档语速与设备试听 | 5 组优化慢速均更长；两条诊断现场反馈自然、慢速合适，无杂音或截断 |
| 文本前端与接口 | 电话逐位、步骤和清单分段/停顿，normal/slow，WAV 实际采样率、耗时、turn_id |
| 重复播报缓存 | 默认关闭；同实例可启用，容量/字节预算/语速隔离有测试，当前增加 D→E 实际复用核验 |
| D→E 文件联调 | D 原负责人提交 `8ebd4f3bf1e19e0a84a21c300fafe36df2f05997`，11 轮真实对话、9 个 WAV、2 个控制结果 |
| 机器回识别 | 15 段真实 Pi 音频分别通过 WeNet 和 Whisper，原始转写、模型指纹、统一 CER 和重算脚本已归档 |
| 回归验证 | Windows Python 3.10.4 与 Ubuntu Python 3.10.12 各通过同一 40 项测试，日志在本目录 |

树莓派 15 次合成处理耗时约 2.36–12.77 秒，中位数 4.46 秒，平均 5.51 秒；不是整机时延。原始包缺少板端 Git 提交号，继续保留为未记录。历史结果不补写本阶段提交号。

## 本次新增的实际联调

`dialogue-cache-linux/` 是 Ubuntu x86_64 本机的原生 Piper 文件结果，使用已固定的 huayan 模型、gain=0.75、cache_size=16，与最新 D 代码一起运行。流程为创建清单、追加、替换、查询、正常重读、慢速重读、慢速重复、恢复正常、正常重复、停止、结束清单。

12 个检查全部通过：替换后状态为雨伞；重读取 D 的 `repeat_text`；正常两次与恢复正常后的重读哈希一致；慢速重复哈希一致且时长更长；三次重复请求没有新增合成分段；各轮音频路径/turn_id 不同；`set_rate` 与 `stop` 只返回控制结果；所有成功音频均为 22,050 Hz mono PCM16。

这里验证的是 D 文本到 E 文件及控制消息，尚未连接 A 的播放器和麦克风。缓存数据来自电脑，不写成树莓派缓存性能。模块输出 `stop` 也不等于扬声器已被停止。

使用独立检出的 D 目录和当前平台可运行的本地 Piper 后，可复跑：

```sh
python3 -B experiments/verify_tts_integration.py \
  --dialogue-root /path/to/d-checkout \
  --dialogue-commit 8ebd4f3bf1e19e0a84a21c300fafe36df2f05997 \
  --piper-executable /path/to/piper/piper \
  --piper-model /path/to/zh_CN-huayan-medium.onnx \
  --output output/e-integration-new
```

输出目录必须是新目录，已有结果不会覆盖。`--dialogue-commit` 应填写实际检出版本；脚本同时记录实际 D 文件和 E 源码哈希，不能仅凭提交字符串判断版本。当前 D 目录来自该提交的 Git archive。

Windows 本次首次在受限系统临时目录运行时，文件移动被环境拒绝；将该次进程的 TEMP/TMP 设为项目 `tmp/` 后 40 项全部通过，未因此改写合成代码。最终通过日志为 `unit-tests-windows.txt`。Linux 同批验证为 `unit-tests-linux.txt`。

## 给 A 的接入要点

使用已经板测的本地 Piper 和 huayan 路径，不需要重装已通过的基线：

```python
from tts import SpeechSynthesizer

engine = SpeechSynthesizer("output/tts", backend="piper-cli",
    executable="output/piper-armhf/piper/piper",
    model_path="output/piper-model/zh_CN-huayan-medium.onnx",
    pcm_gain=0.75)  # 可选 cache_size=16；需同一串行工作实例
result = engine.handle_dialogue({**d_event, "turn_id": current_turn_id})
```

- `ok`：按本轮 `audio` 和实际 `sample_rate` 播放并记录 `tts_ms`；不套用 ASR 的 16 kHz。
- `control`：由 A 执行 `stop/set_rate`，没有需要播放的新 WAV。
- `error`：不播放旧路径，记录失败并回到可重试状态。
- 合成是阻塞调用，首次长句仍需约 9–13 秒；A 应放在串行工作线程/进程，避免阻塞控制与界面。停止或新任务取消旧轮后，A 丢弃旧 `turn_id` 的迟到结果。E 没有抢占取消正在运行的推理。
- 缓存只减少已见文本同档的重复合成，不代表跨请求模型常驻。后续已收到三次 Pi 缓存命中的单次运行日志，数值见设备记录；这里的桌面计时不改写成 Pi 数据。

## 当前仍依赖外部的事项

1. **A 的真实麦克风验证**：设备播放、停止和同轮日志已回传；采集暂停/恢复仅由 ALSA null 虚拟输入验证，仍需接真实麦克风检查。A 主控源码/运行提交号及新 WAV 字节未包含在本轮包内，原日志按其实际范围归档，不代替组长合并。
2. **B/D 的文件识别与任务链**：三段手机录音回复均播完，但前两条转写有误，清单未建立。保留失败案例供 B/D 排查，不把文件链路播放完成写成任务成功。
3. **下一阶段真人听测**：已准备的批次 `tts-6e8e8a474d4faa08` 保持 0 位参与者、0 条正式响应、复述正确率/清晰度 null。安排后再使用已有真实 Pi 音频和空表，当前无需重新采集。

已有三人单句聚合初测、两条 Pi 诊断反馈、15 段机器转写分别报告。机器统计见 [记录及重算方法](../tts_machine_20261203/README.md)，设备原始记录见 [Piper 实测](../tts_pi_piper_20261203/README.md)。E 的独立工作已整理到可接入、可复核的阶段，整机效果仍以 A 返回的实际日志为准。
