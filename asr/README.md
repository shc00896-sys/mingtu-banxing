# B 岗语音识别与端点检测

B 岗入口使用仓库内的 WeNet 模型在 CPU 上识别已有 WAV。主控可以常驻模型、传入音频帧做断句，并把同一段原声交给 C。岗位登记见 [Issue #4](https://github.com/shc00896-sys/mingtu-banxing/issues/4)。

## 12 月 14 日 · R2 清单纠错与配对验证

[模型对照及去清单消融](evaluation/r2/README.md) · [B → D 候选、示例和回退](correction/README.md) · [P0 / P3 文件回放与依赖](pi/p3/README.md)

同一批电脑合成命令的冻结转写重放中，换用 SenseVoice 后三轮清单从 5/24 提高到 23/24。加入词典、拼音和已有清单没有再增加完成数。新增代码是独立可选入口，不切换现有主控或设备。六麦阵列已有收音反馈，实际整机链路仍需联调。后文按原日期保留历史记录。

仅核算公开实验无需模型或联网。在仓库根目录用 Python 3.10+ 执行以下命令。

~~~sh
python -I -B -S -X utf8 asr/evaluation/r2/audit.py
python -I -B -S -X utf8 asr/evaluation/r2/replay.py
~~~

## 树莓派部署与实机测试

12 月 3 日，Pi 4 在现有 32 位 CPython 3.13.5 上完成四项固定合成回放。B 模型冷加载 1.26 秒，进程峰值 122.54 MiB，第 4 轮建单命令解码 504.56 ms。现有组内私包可继续使用；组长接入录音设备后直接做真麦测试。[实机报告表](evaluation/results/pi4_armhf_20261203/README.md) · [32 位麦克风步骤](pi/ARMHF.md) · [手机真人录音的电脑端对照](evaluation/results/field_20261202/README.md) · [备用 ARM64 手册](pi/LEADER.md)。

12 月 2 日用同一离线包对照 Windows x64 和本机 QEMU ARM64。20 个合成场景两端均通过，预期唤醒 13/13，近音负例 0/5 误唤醒。30 条领域指令的默认 attention 在安静合成音上错 27/297 字，在 10 dB 数字白噪声下错 198/297 字。两端六种方案逐句转写与评分一致。每轮先唤醒再讲话的正式七轮中，第 2–5 轮顺序完成建单、加水杯、换雨伞和查询；第 1、6、7 轮失败。实机验收须另测现场收音、真实室内噪声、常驻内存和响应时间。

需要重建上板包时，在 Windows 仓库根目录使用 B 的 Python 环境。准备正式 D 的固定工作树和交付时封存的 Huihui 合成输入。`$wake` 指向含 20 个场景的 `manifest.json` 所在目录，`$commands` 指向包含 `quiet`、`noise` 的 `synthetic-huihui` 目录，`$d` 指向正式 D 提交 `a650dd3`。生成这两批合成输入的命令见[电脑端交付说明](evaluation/DELIVERY.md)。构建机会核对唤醒清单、各 WAV 哈希、D 的版本及两份模型的 SHA-256。

```powershell
$cache = Join-Path $env:TEMP 'mingtu-b-pi-build'
python -m asr.pi.wheelhouse --out "$cache/wheelhouse" cp311 cp312 cp313 cp314
python -m pip download --no-deps --only-binary=:all: --dest "$cache/bootstrap" pip==26.3
python -B -m asr.pi.pack --dialogue "$d" --wake "$wake" --commands "$commands" --pip-wheel "$cache/bootstrap/pip-26.3-py3-none-any.whl" --wheelhouse "$cache/wheelhouse" --out "$cache/kit/mingtu-b-pi.tar.gz"
python -B -m asr.pi.leader_kit --release "$cache/kit" --abi cp313 --out "$cache/mingtu-b-leader-kit.zip"
```

构建机需要 Git、带 `packaging` 的 Python 3.11 或更新版本。已有核验过的中间交付目录可直接执行最后一行。默认针对 E 岗记录的 Python 3.13，只随包携带一份 ARM64 依赖；APP、模型、课程资源和回传音频均走组内私传。`release.json` 给出归档大小和哈希。

## 12 月 1 日正式交付

本轮接入冻结的“小途小途”判别器，联调基于 D 负责人 [PR #1 的固定提交](https://github.com/shc00896-sys/mingtu-banxing/tree/a650dd30f5447d862228feaa97ad4293b2ac133b)。主控对照时使用 `wake_config_adaptive.json`，试用训练方案时显式加载 `wake_config_trained.json`。两种配置共用 `WakeAsrAdapter.run(frames)`，均按唤醒、听指令、交付转写的顺序运行。

[交付记录和复跑命令](evaluation/DELIVERY.md)包含真人冻结复验、历史流、正式七轮任务、六种识别方案对照、真人录音入口和树莓派预检。[逐轮证据](evaluation/results/delivery_20261201/)保留原始候选、采用文本、处理前后状态和失败归因。下方 11 月 30 日及 PR #3 的记录保留作历史基线。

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

## 连续音频接入与断句复跑

主控用 `asr.wake_stream.load_config` 读取 [默认配置](wake_config.json) 或 [自适应配置](wake_config_adaptive.json)。用 `WakeAsrAdapter(config, out_dir, session=会话编号)` 创建适配器，把 16 kHz 单声道 PCM16 小端帧送入 `adapter.run(frames)`。每帧 20 ms，末帧可以更短。事件流先给出唤醒结果，随后用 `turn` 提供音频、转写、状态和是否可以执行指令。

两份配置都用 `trigger_ms=60` 判断连续有声是否达到触发时长，用 `pre_roll_ms=200` 保留起点之前的音频，用 `end_silence_ms=500` 判断何时结束。能量判定在帧末进行。自适应配置额外用前 400 ms 估计底噪并调整能量阈值。默认命令解码采用 attention，待唤醒使用 CTC 贪心解码及整句匹配。候选重排另由 `asr.evaluation.run_manifest --mode rerank` 显式启用。

| 同一组合成音文件回放 | 默认 | 自适应 |
|---|---:|---:|
| 唤醒次数和指令轮状态符合预期的场景 | 17/20 | 18/20 |
| 正例唤醒 | 10/13 | 11/13 |
| 近音负例误触发 | 0/5 | 0/5 |
| 纯噪声流误触发 | 0/2 | 0/2 |

默认配置漏掉两条白噪声流（20、10 dB）和一条低频嗡声流（15 dB）；自适应配置救回了嗡声流。以上为电脑文件回放，真人与树莓派麦克风效果待现场测量。

在仓库根目录使用已配置好的 Python 环境。下面的 PowerShell 示例把回放文件写入临时目录。`$dialogue` 指向含 `dialogue/` 和 `data/faq/` 的 [D 岗固定版本](https://github.com/shc00896-sys/mingtu-banxing/tree/58deb80c2de5cd03f04cee718855a7f3a252bdcc) 检出目录。生成音频需要 Windows 和 Microsoft Huihui Desktop 中文声音；已有该清单及配套 WAV 时可直接运行回放。

```powershell
$work = Join-Path $env:TEMP 'mingtu-wake-replay'
$dialogue = 'D:\path\to\dialogue-checkout'
python -B -m asr.evaluation.check_endpoint_config
python -B -m asr.evaluation.build_wake_replay --out "$work/input"
foreach ($name in 'wake_config', 'wake_config_adaptive') {
    python -B -m asr.evaluation.run_wake_replay --config "asr/$name.json" --manifest "$work/input/manifest.json" --dialogue-root $dialogue --out "$work/$name"
}
```

每套配置单独输出 `summary.json`、`cases.jsonl`、`turns.csv`、`wake.csv` 和切出的音频。回放程序逐条核验 WAV 的 SHA-256。此次 20 条流的输入清单 SHA-256 为 `e0760bc436acd2cdb6b8dcc9bfe75908d7877e1af75b6390e3c2f03f920dbe9c`。
