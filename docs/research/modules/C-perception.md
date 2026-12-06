# C · 副语言感知

2026-12-06 核对，供 C 审阅。当前公开分支 `feat/paralinguistics@e60a422`。C 用 B 同轮命令 WAV 判断情绪和说话人，向主控返回标签、分数及未知回退。声纹登记为可选项。[感知实现](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/perceive.py) · [声纹后端](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/speaker.py)

| 状态 | 已核对内容 |
|---|---|
| 已实现 | 情绪使用 emotion2vec+ base 的 ONNX 导出。说话人已有 MFCC 统计基线与 WeSpeaker ResNet34 ONNX 嵌入后端。有效性检查、阈值和登记状态影响是否回退为 unknown。 |
| 已验证 · 电脑 | 同句不同语气样例跑过 C→D 字段和回复分支。报告另记录少量真人录音的两种声纹方案对照，已登记测试 2 条、访客 1 条；两方案都命中登记者，访客误认分别 1 次和 0 次。样本量不足以估计一般人群错误率。[实验口径与运行说明](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/README.md) |
| 瓶颈 | 情绪 softmax 尚待目标场景校准；声纹访客分母小。本次未核实两个后端在目标 ARM32 与整机共驻的资源记录。 |
| 待讨论 | 由 C 决定是否对照后端、校准阈值或增加环境变化；请 A/B 确认可读的同轮 WAV 与时长，D 确认未知回退。模板留在参与者授权的私有设备。 |

**负责人补充栏**　正式板端受测版本及证据：待填。已确认的下一项工作、可公开的汇总指标和需要协作的事项：待填。
