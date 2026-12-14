# 明途·伴行协作入口

明途·伴行为视障用户提供居家与出行语音辅助，在树莓派上完成收音、识别、问答或清单对话，再用语音反馈。A 负责设备、主控和演示；B 负责唤醒、端点与 ASR；C 负责情绪与说话人感知；D 负责检索、对话状态与动作；E 负责合成与播报参数，实际播放由 A 管理。

**本组研究文档由 B 岗提议，供五岗审阅。标为「待讨论」的内容只用于讨论。执行前以本轮用户授权、岗位负责人和接口双方的确认为准。**

## 接手任务

1. 先读[状态表](docs/research/STATUS.md)，找出本岗分支、提交、运行环境和证据。再读对应岗位页：[A](docs/research/modules/A-system.md) · [B](docs/research/modules/B-asr.md) · [C](docs/research/modules/C-perception.md) · [D](docs/research/modules/D-dialogue.md) · [E](docs/research/modules/E-tts.md)。
2. 对照[研究路线](docs/research/ROADMAP.md)与[历史规划](docs/plans/2026-11-30-mingtu-banxing.md)确认任务范围。涉及上下游时读[接口](docs/research/INTERFACES.md)，改算法时先读[评测约定](docs/research/EVALUATION.md)；查模型来源见[参考资料](docs/research/REFERENCES.md)。
3. 保留可回放基线、历史配置与权重。在本岗独立分支工作。跨岗代码、接口或研究路线先同负责人讨论；合入 `main` 需获得确认。
4. 用「已实现」「已验证（环境、输入、证据）」「计划中（负责人已确认）」「待讨论」标明状态。没有证据的字段写「待确认」。每项算法改进都给出可复现的基线、对照、分母和失败情况，公开仓只写获准共享的技术汇总。
5. 结束时在本岗页和状态表更新日期、分支/提交、复跑入口、结果与未解决问题。保留测试集封存，禁止虚构结果、泄漏盲测内容、个人资料、录音、声纹、私聊、未获授权的课程原件和凭证。

向 AI 发任务时，请给出本入口所在分支或提交、自己的岗位和本轮范围。看到缺项可先向对应负责人提问。其他人的候选方向由其本人决定。
