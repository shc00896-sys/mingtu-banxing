# E · 合成与听觉友好播报

2026-12-06 核对，供 E 审阅。当前公开分支 `codex/tts@17335c6`。代码支持 Piper、桌面 SAPI、eSpeak NG 等路径，也有课程 Tacotron 入口。实际后端随平台和配置指定。已有板端神经合成证据对应原生 Piper CLI 与中文 huayan 音色；设备模型有指纹，主控设备运行 SHA 待补。[后端说明](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/tts/README.md) · [合成入口](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/tts/engine.py)

| 状态 | 已核对内容 |
|---|---|
| 已实现 | 文本规范化、分段、正常/慢速、重读及有限缓存；E 生成音频或返回控制结果，A 管理实际播放器。 |
| 已验证 · 实体板 | 原生 Piper 17 段含 15 条评估和 2 条诊断，完成文件核验。另有 A/E 文本驱动的设备播放/停止与缓存记录。文件、播放事件和人耳理解任务各用独立分母。[合成记录](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/experiments/results/tts_pi_piper_20261203/README.md) · [播放联调](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/experiments/results/tts_pi_integration_20261203/README.md) |
| 瓶颈 | 需要区分合成结束与用户实际听到首音。正式真人复述、可懂度与真麦整机往返尚待相应证据；音色再分发条件依模型卡另行核对。 |
| 待讨论 | E 可决定是否研究停顿、语速或缓存。若采用同文对照，请 D 提供相同回复语义，A 提供实际首播和中止事件。 |

**负责人补充栏**　选定的后端、版本和适用环境：待填。确认的下一项工作、听测设计和需要配合的事项：待填。
