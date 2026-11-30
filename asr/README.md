# B 岗语音识别与端点检测

杨垚（@YaoYang-123456）负责 B 岗。当前入口使用仓库内的 WeNet 模型在 CPU 上识别已有 WAV。主控可以常驻模型、传入音频帧做断句，并把同一段原声交给 C。岗位登记见 [Issue #4](https://github.com/shc00896-sys/mingtu-banxing/issues/4)。

## 复跑一条录音

从仓库根目录运行。输入约定为 16 kHz、单声道、16 位 PCM WAV。Windows x64 的实测环境是 Python 3.12.14、PyTorch 2.11.0+cpu、torchaudio 2.11.0+cpu。新环境先安装匹配的 CPU 版本，Git LFS 只需取下这一个检查点。

```sh
git lfs pull --include="speech/语音识别/wenet_expri/examples/s1/pkd/avg_20.pt"
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r asr/requirements.txt
python -B -m asr.recognize "speech/语音识别/wenet_expri/examples/s1/data/BAC009S0724W0121.wav" --turn-id course-001
```

样例应输出“广州市房地产中介协会分析”。开发集独立参考在 `speech/语音识别/wenet_school/examples/s1/fbank/dev/text`，语句编号为 `BAC009S0724W0121`。默认使用课程的 attention 解码，搜索宽度为 10，输入整句话。同一权重可用 `--decoder ctc_greedy` 对照。解释器由启动命令决定，`--s1` 可指定另一处完整的 `wenet_expri/examples/s1`。

## 与主控、感知和对话交接

```python
from asr.recognize import WenetRecognizer

recognizer = WenetRecognizer()  # 启动时加载一次
event = recognizer.recognize_wav("turn-001.wav", turn_id="turn-001")
```

每轮返回 `turn_id`、`audio`（原 WAV 路径）、`text`（原始转写）、`status`、`decoder` 和 `asr_ms`。C 读取这份 WAV，主控补上 `session_id` 后可把事件交给 D。成功状态为 `ok`。零帧的有效 WAV 返回 `empty`，纯静音、过短片段或解码无文字返回 `no_speech`，原因另记在 `reason`。文件格式、读取或推理失败返回 `error`，文字为空。CLI 在错误时退出码为 2。`asr_ms` 从开始读 WAV 计至得到文字，模型加载时间另记为 `model_load_ms`。

`asr.endpoint.detect_utterance(frames)` 接收每帧 320 个 PCM16-LE 采样（20 ms），也接受较短的最后一帧。默认以 −40 dBFS 为能量阈值，连续 60 ms 超过阈值后触发，保留触发窗口前 200 ms，低于阈值 500 ms 后结束。返回的 `Segment.pcm` 是输入帧原始字节，`start_sample` 是这段在本轮输入中的起点。等待 4 秒未触发、发声达 10 秒均返回 `timeout`，不向 D 交付残缺指令。这些时限按已收到的音频计算，设备读阻塞由 A 处理。持续环境噪声也可能触发能量检测，默认值仍待现场验证。

短口令后备方案使用 `matches_wake(event, phrase)`，只在整段的识别结果与指定短语匹配时触发，比较时忽略空白和标点。可用 `--wake-phrase "语音助手"` 在 CLI 查看 `wake_detected`。这里的“语音助手”是测试用词，正式唤醒词由组内确定。

## 已测结果

| Windows CPU 文件测试 | 结果 |
| --- | --- |
| 4.281 秒课程原始录音，对照开发集 12 字参考 | attention 错 0 字 |
| 在同一条录音上加入相同种子的白噪声，信噪比为 20、10、0 dB | 分别错 2、6、12 字。0 dB 时解码为空 |
| 在原录音两端各加 1 秒数字静音后，以 20 ms 帧回放给端点检测 | 保留输入的 1.28–5.00 秒，逐采样与原片段一致，识别仍为 0 错字 |
| 单一合成声音的独立短口令检查 | “语音助手”触发。“不用语音助手”“语音助手怎么用”“打开清单”均未触发 |

```sh
python -B -m asr.evaluation.run_baseline
```

上述加噪实验只有一条源录音。信噪比相对于整段录音的均方根计算，种子为 20261130。逐条原始转写、时延、输入和模型哈希、异常状态见[基线实测记录](evaluation/baseline_20261130.json)。

### 六轮 B → D 文件联调

在 Windows 上把 D 岗演示稿前六轮用同一系统声音直接写入 WAV。比较两条独立会话，一条给 D 原稿文字，一条给 D 未经人工改字的 ASR 结果。对照字段包括回复、路由、处理状态、动作、语速和清单。每种解码方式使用独立会话，输入 WAV 完全相同。

- 55 个参考字中，attention 错 8 字，CTC 贪心错 7 字。两种解码都只有第 3–5 轮逐字正确，与原稿产生相同下游结果的轮数均为 0/6。
- 建单句被识别为“当我准备明天去图收管的出门清单”。D 返回澄清，之后即使听对“把水杯也加上”，仍没有已打开的清单。
- 单独的诊断对照只把第 2 轮换回原稿，其余轮次继续输入 attention 原始转写。此时第 2–5 轮均恢复到原稿会话的结果。该对照用于定位问题，未改写正常入口的输出。

联调使用 [D 岗 PR #3 的固定版本](https://github.com/shc00896-sys/mingtu-banxing/tree/58deb80c2de5cd03f04cee718855a7f3a252bdcc)。在 Windows 安装对应中文系统声音后，将 `--dialogue-root` 指向含该版本 `dialogue/` 和 `data/faq/` 的检出目录。脚本直接将合成语音写入临时 WAV，全程静音。逐轮输入、输出和 D 岗文件哈希见[联调实测记录](evaluation/dialogue_20261130.json)。

```sh
python -B -m asr.evaluation.run_dialogue_probe --dialogue-root "<D 岗版本的检出目录>"
```

[30 条领域指令](evaluation/commands.txt)是后续真人采样的朗读清单。当前证据覆盖电脑端文件推理、音频帧回放和一个合成声音的联调。树莓派直接拾音、真人唤醒漏检与误触发、现场噪声下的字错率、整机播报时延尚待实测。
