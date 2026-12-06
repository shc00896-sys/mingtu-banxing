# B · 唤醒、端点与语音识别

2026-12-06 核对。公开交付 `feat/asr@c146b27`；二报实体板运行代码 `322fd7d`。第一轮轻量头另在 B 本地 `research/b-wake-20261206@5edf8a9`，父提交为 `c146b27`。下表探索性数字来自本地冻结产物，本页提供汇总；公开分支仍以既有 ASR 交付为准。[公开交付](https://github.com/shc00896-sys/mingtu-banxing/pull/5) · [板端记录](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/evaluation/results/pi4_armhf_20261203/README.md)

## 已实现的模型与端点

- 16 kHz 单声道 PCM16 → 80 维 fbank → 4 层学生 Conformer（宽 256、4 个注意力头、前馈 1024）。末层 `[B,T,256]` 经 CTC 线性投影到 4233 维词表并取 log-softmax。唤醒用候选段整段的 CTC greedy；指令默认 Attention 解码。文件级另有 CTC prefix 和可选重排。[识别实现](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/recognize.py) · [课程模型配置](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/speech/语音识别/wenet_expri/examples/s1/pkd/train.yaml)
- M1-old 是冻结的七维 CTC 逻辑回归。输入为目标 CTC 分数、与 greedy 序列的分差、两组目标字在前后半段的四个峰值、greedy 文本长度与目标的差。标准化后输出概率；发布策略接受精确别名或概率达到阈值（约 0.916245）。[特征与判决](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/wake_head.py) · [原头配置](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/models/xiaotu_wake.json)
- 能量端点以 20 ms 帧运行，先用开流 400 ms 估底噪，阈值为底噪加 10 dB，受 −40 至 −15 dBFS 限制。连续触发 60 ms、前滚 200 ms、尾静音 500 ms，唤醒有效声长 300–2500 ms。候选结束后执行编码；音频分帧接入与逐帧增量神经推理应分别测量。[训练头运行配置](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/wake_config_trained.json) · [端点实现](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/endpoint.py)

## 已验证的公开基线

历史 20 个合成场景中，精确整句匹配加自适应端点通过 18/20，加入冻结头后通过 20/20；预期唤醒事件命中分别为 11/13 和 13/13。实体 Pi 4（aarch64 内核、armhf 32 位用户态）用 ONNX Runtime CPU 跑四条固定合成 WAV，各跑一次，含一条可解码命令。冷加载 1261 ms，B 子进程峰值 RSS 122.54 MiB，四条合计回放 RTF 0.0563。此记录未测真麦长时间误触或用户说完到扬声器回复的时延。[同输入对照](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/evaluation/DELIVERY.md) · [设备与条件](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/evaluation/results/pi4_armhf_20261203/README.md)

## 已验证 · 本地桌面第一轮探索

问题是：同一冻结编码器与端点下，换判别头是否能兼顾漏唤醒和误触？每个候选只执行一次编码，取末层有效帧和同次 CTC；候选确认可用才参加训练。所有配置保留相同原音源划分，训练和验证同为 Huihui 合成音色。179 个干净合成音源派生出含增强及背景的 857 条流。训练 362 流，确定候选 43 正、257 负；验证 108 流；已观察的跨音色 Yaoyao 回归 387 流。原编码器设为 eval 并冻结，提取前后参数摘要一致。神经头固定种子 20261206、32 轮、批量 32、AdamW、带类权重 BCE。阈值用验证负流校准，回归前锁定。

下表报**整条流**的「命中 / 误触」计数。验证分母 16 正、92 负，Yaoyao 分母 30 正、357 负。M0 用精确匹配，其他行仅用分类头；另测的精确别名 OR 在这两组上未改变流级混淆计数。

| 模型 | 对照中改变的部分 | 头参数 | 验证命中 / 误触 | 历史回归命中 / 误触 |
|---|---|---:|---:|---:|
| M0 | 原整句精确匹配（含原别名） | 0 | 5 / 0 | 3 / 0 |
| M1-old | 已发布七维 CTC 逻辑回归 | 8 | 6 / 0 | 9 / 1 |
| M1-new | 同一训练候选上重拟合七维逻辑回归 | 8 | 6 / 0 | 9 / 1 |
| M2 | 末层有效帧均值 → 32 维 MLP | 8,257 | 10 / 0 | 13 / 5 |
| M3 | 256→32 投影、两层核宽 3 的时序卷积、掩码均值及最大池化 | 14,497 | 10 / 0 | 27 / 12 |
| M4 | M3 的 64 维结果拼接标准化七维 CTC | 14,504 | 11 / 0 | 29 / 18 |

验证中 M4 多出的一次唤醒只覆盖参考有声区间约 35%。要求首次唤醒覆盖至少 85% 时，M2–M4 均为 10/16。跨音色时，M4 的误触集中在两类相似称呼。历史回归显示工作点会漂移，仍缺独立真人盲测。候选级、流级以及端点漏检的分母必须分开。本地四个新头完成桌面 ONNX 导出，复用已有 encoder；94 个验证候选中 M4 有 1 个在阈值边界发生浮点判决翻转。新头仍待 ARM32 验证。[已有 encoder 后端](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/pi/onnx_backend.py)

**组内复核定位。** 在本地研究归档 `output/B岗_模型研究第一阶段_20261206/` 下对照 `results/lock.json`、`results/model_sizes.csv`、`results/{validation,historical_yaoyao}/metrics.csv`、`审计/data_audit.json`、`onnx/desktop_checks.json`。这些相对路径供持有授权资料的成员复核。本 PR 仅收录聚合结果。公开历史版本的运行入口与本地轻量头归档分开。[公开复跑说明](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/evaluation/DELIVERY.md)

## 待讨论的下一轮

先邀请组内自愿者，从安静和真实背景下的直接呼叫、句中提及、相似发音、普通语句开始；人数按自愿参与与可用条件登记。15 人是工具容量及可选扩展目标，启动研究不设这一人数门槛。按说话人分组，有真实连续背景时再评误触/小时；连说唤醒词与指令单列。待 A 确认真麦与播放条件、D 确认安全澄清行为，再讨论后端阈值、错误动作代价与板端延时。上线模型尚待决定。

## 第五轮 · 场景关键语义置信度（2026-12-06）

**已实现。** B 岗独立研究模式输出原始转写、意图、有序物品/领域实体、否定、播报要求、风险分数及接受/澄清建议。研究使用冻结 WeNet，在同一编码结果上提取 CTC 后验与 Attention 候选分差，另计原始/传统增强文本分歧的第二路成本。独立程序不执行清单操作。第四轮声学增强保持研究状态。

**已验证。** 第四轮 224 个已观察开发输入的事后逐句 Oracle，双 WeNet 路径、再加 SenseVoice、再加两个神经增强头分别为 1,422、218、215 / 3,269 个字符编辑。第五轮按表达家族、音色、源 PCM 和家电录制源分开训练、校准和评测。在单一新合成音色、83 个原句 × 3 个条件上，WeNet 的有限语义评测器标出 223/249 个关键错误，SenseVoice 原始路径为 87/249。Sherpa 1.12.40 的 SenseVoice 结果可取 token/时间戳，1,033 次场景调用的逐 token 对数概率字段均为空。固定 ONNX 图另用四个输入验证到帧 logits，贪心 token 与原 API 相同。

**未通过启用门槛。** S3 在校准集按“接受项错误率 ≤10%”选出的不宜直通风险阈值，在新音色上接受 19/249 条，错收 7/19。6 条为正确转写但当前清单不支持的替换表达，1 条遗漏慢速要求。同一 19 条在 D 的只读版本内存回放中有 10 条实现预期动作。结果适用于本次有限规则与合成评测，不能支持自动执行。

**待实机验证。** 默认电脑输入设备可枚举，两场各 20 条的本人录音工具已完成授权、封存和固定 WAV 自检。当前新增真人场次为零。实体树莓派上的冷启动、常驻延迟和长时稳定性仍待测。第四轮预留 20 人、40 条音频继续封存。以上是 B 岗技术进度，跨岗接口和全组路线仍由负责人讨论。

本地复核版本为 research/b-semantic-confidence-20261206 的 f689a8c，起点为 38f3aec。实验原始声音、训练资产及逐例数据均未随本文发布。
