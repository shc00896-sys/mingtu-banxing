# 五岗研究状态

最新核对 **2026-12-06**。公开仓 `main@a77a0c7` 保留历史材料；各岗位实现分布在独立分支。表中「分支头」指核对日远端版本，「已验证」只覆盖注明环境和输入。各岗下一步优先由本人登记。B 的本地实验只公开可复核汇总。

| 岗位 · 更新时间 | 版本与当前方案 | 已实现／验证及证据 | 瓶颈、下一步与协作 |
|---|---|---|---|
| [A 主控](modules/A-system.md) · 12-06 | 主控运行分支及 SHA 待 A 补充。主控编排 B–E，`main@a77a0c7` 提供规划 | E 分支 `17335c6` 收录 A/E 设备核验。文本驱动 11 轮中 8 次播完、1 次中止、2 次仅控制；虚拟采集暂停/恢复已走通。[设备汇总](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/experiments/results/tts_pi_integration_20261203/README.md) | 真麦收音、同轮首播延迟待核。建议 A/B/E 对齐设备所有权、采样与播放时钟；已确认计划待 A 填写 |
| [B 唤醒与 ASR](modules/B-asr.md) · 12-06 | `feat/asr@c146b27`；实机 `322fd7d`。课程 WeNet Conformer/CTC/Attention，七维逻辑回归加别名放行。轻量头本地 `research/b-wake-20261206@5edf8a9` | 自适应端点、唤醒头、可选 prefix 重排与状态机；Pi 4/armhf 四条固定合成流回放，事件在桌面转正式 D。本地 M0 至 M4 的训练、历史回归与桌面 ONNX 已跑通。[板端](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/evaluation/results/pi4_armhf_20261203/README.md) · [本地成果汇总](modules/B-asr.md) | 相似称呼误触、端点拆段、跨音色阈值漂移，缺真人独立评测和新头上板。B 提议先组内自愿采集，需 A 核对真麦、D 讨论澄清 |
| [C 感知](modules/C-perception.md) · 12-06 | `feat/paralinguistics@e60a422`。emotion2vec+ base、MFCC 或 WeSpeaker ResNet34 ONNX 声纹后端 | 同轮 WAV 推理、阈值回退；桌面小样本登记/访客对照与 C→D 字段测试。[实现与记录](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/README.md) | 小样本阈值、真实噪声及板上资源待核。建议 B/A 对齐音频，D 对齐未知回退；研究选择待 C 确认 |
| [D 对话](modules/D-dialogue.md) · 12-06 | 正式 `feat/dialogue@8ebd4f3`；补充 `codex/dialogue@b1ec863` 单列。TF-IDF、领域词典、清单状态与播报控制 | 文本挑战集加词典前后 Top-1 为 13/16 与 16/16；有澄清、感知回退及慢速重读。[正式评测](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/README.md) · [补充贡献](https://github.com/shc00896-sys/mingtu-banxing/pull/3) | 错转写导致的错误动作与交互代价待量化。可与 B/A 讨论请求、会话及澄清条件；采纳范围待 D 确认 |
| [E 合成](modules/E-tts.md) · 12-06 | `codex/tts@17335c6`；Pi 原生 Piper huayan，另有 eSpeak NG、桌面 SAPI 等后端 | 分段、语速、缓存及停止联调；原生 Piper 17 段在设备生成并核验。[合成记录](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/experiments/results/tts_pi_piper_20261203/README.md) · [设备播放](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/experiments/results/tts_pi_integration_20261203/README.md) | 正式真人复述与可懂度、真麦整机时延待测。可与 D 固定回复内容，与 A 对齐首播事件；研究路线待 E 确认 |

## 版本或证据变化时

请负责人更新本行和模块页，写明「公开提交｜受测提交或模型指纹｜实际运行条件｜复跑入口｜尚待复核」。只确认过代码的标为「已实现」；能指向运行与样本条件的才标为「已验证」。从提案转入「计划中」时补充岗位、日期和已确认范围。文档里的版本快照保留，以便回查两次实验是否使用了同一基线。
