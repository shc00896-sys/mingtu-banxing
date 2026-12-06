# 音频、转写与对话的交接

以下按[状态表](STATUS.md)列出的各岗提交核对。主控负责把独立模块按轮组合。本页的函数调用和已测路径均注明来源，设备上各模块共同运行的范围另行记录。

## 当前可调用的接口

| 交接 | 输入、输出与处理条件 | 依据 |
|---|---|---|
| A → B | A 管理设备和会话，向常驻 `WakeAsrAdapter.run(frames)` 传 16 kHz、单声道、PCM16 小端字节帧，每帧 320 个采样（20 ms），末帧可短。播放期间的采音暂停/恢复由 A 协调。文件发生器可作为可重复输入。 | [B 接入说明](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/pi/LEADER.md) · [状态机](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/wake_stream.py) |
| B → A | `calibration`、`wake_reject`、`wake`、`no_wake` 是状态事件。`turn` 的字段包括 `turn_id/audio/text/status/reason`、采样点及毫秒边界、`speech_ms/deliver_to_d`；执行识别时另有 `asr_ms/decoder`。`audio` 可为空；超时残句可出现在 `partial_text`。用 `turn_id` 对齐单轮，用 A 提供的 `session_id` 保持对话状态。 | [事件构造 WakeAsrAdapter._turn](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/wake_stream.py) |
| B 经 A → C | 对有效指令段使用 `event["audio"]` 指向的同一条 WAV；`Emotion2VecPerception.predict(wav)` 支持本机路径或完整 WAV 字节，产出 `emotion/emotion_confidence/speaker/speaker_confidence` 等。无有效语音可传 `perception=None`，身份未知使用 `unknown`。路径需要对消费方可读，公开日志只留汇总。 | [感知实现](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/perceive.py) · [B 的音频约定](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/audio_contract.py) |
| B 经 A → D | 仅当 `event=="turn"`、`status=="ok"` 且 `deliver_to_d` 为真时执行。正式 D 入口为 `DialogueEngine.handle_turn(session_id, text, perception=...)`。B 的 `deliver(engine, request)` 兼容带 `handle_request` 的引擎；正式 D 路径对非 ok 请求可返回 skipped。空轮、过短、超时及其残句均不触发任务动作。 | [B 桥接](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/dialogue_bridge.py) · [正式 D](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/engine.py) |
| D 经 A → E → A | D 返回 `route/status/action/reply_text/repeat_text/speech_rate/checklist` 等。A 补 `turn_id`，E 的 `handle_dialogue` 区分合成、重读和纯控制；A 根据结果启动或停止播放器，记录实际播放事件。E 的输出采样率独立于 B 的 16 kHz 输入。 | [D 字段](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/README.md) · [E 入口](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/tts/engine.py) |

**已验证的范围。** 旧 B 在板上通过四条固定 WAV 回放；板上产生的事件随后交给电脑上的正式 D，三个无有效指令的场景跳过，建单场景调用 D 一次。另一份 A/E 设备记录验证了实际播放和停止，暂停/恢复使用虚拟采集。两批结果涉及不同输入与链路。[B→D 复核](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/evaluation/results/pi4_armhf_20261203/README.md) · [A/E 设备汇总](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/experiments/results/tts_pi_integration_20261203/README.md)

## 可选扩展 · 待 A/B/D 讨论

| 问题 | 现有能力 | 建议讨论的变更与验证 |
|---|---|---|
| ASR 首选之外的候选 | 文件级 `recognize_wav` 选 CTC prefix 时可返回带 `text/score` 的 `candidates` 和 `raw_text`；默认指令为 attention，`turn` 仅取所需字段 | 可选传首选、N-best、解码器及声学分数来源。旧消费方可忽略新增字段；先比较错字、误执行和开销 |
| 哪一种置信度 | 唤醒头概率、CTC 序列对数分数、情绪 softmax 和 FAQ 检索相似度来自不同任务。当前没有统一的整句 ASR 校准置信度 | 若增加置信度，约定对象、量纲、缺失值、校准数据和后端；先在验证集检查可靠性 |
| 领域/会话上下文纠错 | B 已有可选 `rerank`，在提供 probe 时检查候选、声学分差和词汇证据；默认流级和 ARM32 路径的能力另核 | B/D 可先在会话快照上无副作用试判，保留原词、选择理由和拒绝修改情况，仅向正式 D 提交一次 |
| 何时向用户澄清 | D 已能返回 `status=clarify` 和可播回复；识别分歧触发的跨岗澄清策略尚待约定 | 建议比较保留首选、候选重排和先澄清三种策略，记录任务完成、误执行与额外回合数，再由接口双方决定 |

文件级扩展的实现依据见 [WeNet 包装器](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/recognize.py)和[候选重排](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/rerank.py)。以上提案不改变现行消息字段、默认解码或业务接口。
