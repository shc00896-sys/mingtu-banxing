# E 岗：语音合成与听觉友好播报

兰书恒（@lanshuheng9-oss）认领 E，见 [Issue #6](https://github.com/shc00896-sys/mingtu-banxing/issues/6)。D 的已有交付归原负责人；本分支不继续修改 D 的模块。

最新进展：2026-12-03 已核验原生 Piper 的 17 段树莓派合成结果，并收到 A 主控的设备联调日志：11 轮中 8 轮播完、1 轮按指令中止、2 轮仅为控制；停止请求到播放器退出约 102 ms。板端三次缓存重复约 67–126 ms。虚拟输入的采集暂停/恢复通过，**真实麦克风仍待测；手机录音文件链路中两条转写错误导致任务未完成**。详见 [本轮联调核对](../experiments/results/tts_pi_integration_20261203/README.md)。正式真人复述/清晰度继续留到下一阶段；机器回识别及桌面验证见 [阶段记录](../experiments/results/tts_stage_20261203/README.md)，17 段原音频见 [独立合成记录](../experiments/results/tts_pi_piper_20261203/README.md)。

## 先运行桌面轻量后备

Python 3.10+，Windows 安装有启用的简体中文系统语音即可，无需第三方 Python 包。从仓库根目录运行：

```sh
python -B -m tts tts/data/demo.jsonl --backend sapi --output-dir output/tts
python -B -m unittest discover -s tests -v
```

程序只写 WAV 文件，不自动播放、不调用网络语音服务。输入和输出均为 UTF-8 JSONL；也可不指定文件，从 stdin 逐行输入。一次输入错误会返回该行错误并继续处理后面的行，存在任何失败时退出码为 2。系统语音不可用时返回错误，不把其他语言的声音当作中文后备。自动后端在 Windows 选 SAPI，在 Linux 选 eSpeak NG，具体后端会在结果里标注。

当前电脑中 SAPI 已实测，中文音色为 Microsoft Huihui Desktop；运行于受限环境且无法访问系统语音时，应在具有系统语音访问权限的普通桌面终端执行。不会为此修改系统语音、注册表或音频设备。

## 给 A/D 的接口

```python
from tts import SpeechSynthesizer

engine = SpeechSynthesizer("output/tts", backend="auto")
result = engine.synthesize("清单里有钥匙、水杯和雨伞。", "slow", turn_id="turn-001")
# A 收到 status=ok 后读取 result["audio"]，负责实际播放。

# 也可直接交付 D 的输出字典，A 先补上 turn_id。
result = engine.handle_dialogue({
    "turn_id": "turn-002", "reply_text": None, "action": "repeat",
    "repeat_text": "清单里有雨伞。", "speech_rate": "slow",
})
```

`synthesize()` 接收文本、`normal/slow`、可选 `turn_id`、`optimized`，默认启用文本优化。返回：

| 字段 | 含义 |
| --- | --- |
| `status` | `ok` 合成完成；`error` 合成失败；`control` 交由 A 执行控制 |
| `audio` | 成功时为本机 WAV 绝对路径，失败或控制时为 `null` |
| `sample_rate/channels/sample_width` | 从成品 WAV 读取的实际格式；单声道、PCM16。不要把合成采样率默认当成 ASR 的 16 kHz |
| `duration_s/frames/peak/rms/sha256` | 文件级核验，不能替代听测 |
| `backend/speech_rate/optimized` | 实际使用的后端、语速和前端优化开关 |
| `text/segments` | 原文本、处理后分段、插入的停顿及逐段耗时，便于追溯 |
| `tts_ms` | 本次完整请求处理耗时，含子进程启动、首段模型加载、合成和文件写入；不含 A 播放或端到端语音时延 |

`handle_dialogue()` 在 `action=repeat` 时合成 D 提供的 `repeat_text`；不擅自维护另一份对话历史。`stop` 和 `set_rate` 不生成音频，A 执行停止或保存语速参数。后续每次请求仍需传入有效语速。D 的澄清提示只要有 `reply_text` 同样可以合成。

A 必须在后台串行调用 E，并自行安排播放期间暂停收音。Linux 设备端绝对路径不能直接给另一台笔记本使用，需要 A 提供文件访问接口或在设备播放。E 不负责浏览器播放、停止扬声器或麦克风管理。中途失败不返回半段成品，也不把旧文件当新结果；不会静默切换后端。

## 文本优化

- 对手机号码、常见客服电话和带电话/热线提示的短号码使用逐位中文读法；不把任意年份、价格或小数统一按号码读。
- 数字列表序号转为“第一步”等，保护 `3.14` 这类小数。
- 清单按顿号分段，句末或步骤之间补真实静音；长段尽量在逗号处分开，每段最多 48 字。
- `#` 读为“井号”，不把它作为停顿控制符；课程模型的符号表会过滤 `#`。
- SAPI 正常/慢速参数为 0/-2；eSpeak NG 为 175/125；课程模型慢速使用时间拉伸，后端之间的语速参数不可直接当作相同比例。

支持的是有限格式，复杂电话号码、日期、多音字和混合英文仍须人工核对。文本最多 4000 字、128 段，音频最多 10 分钟。

## 树莓派轻量后备

在 Raspberry Pi OS 安装并试跑：

```sh
sudo apt-get update
sudo apt-get install espeak-ng
python3 -B -m tts tts/data/demo.jsonl --backend espeak-ng --output-dir output/tts
```

适配器按 UTF-8 stdin 调用 `espeak-ng -v cmn`，由程序输出 WAV，逐段设 60 秒超时。先前的 Ubuntu x86_64 WSL2 验证见 [Linux 记录](../experiments/results/tts_linux_20261201/README.md)。2026-12-02 已收到 Raspberry Pi 4 的真实结果包：eSpeak NG 1.52.0，17 段文件的格式和哈希均通过，15 条对照合成耗时 71–753 ms。组长确认两档能播放，同时有轻微杂音和粗糙感，见 [树莓派实测记录](../experiments/results/tts_pi_20261202/README.md)。12 月 3 日收到 3 位组员的同句评分，Piper 正常/慢速各为 5 分、eSpeak 各为 4 分，降低电平后杂音有所减轻；这是单句初测，详见 [回传结果与 ARM32 适配](../experiments/results/tts_feedback_20261203/README.md)。正式 15 条复述实验和整机验收仍待完成。

上板后先执行只写文件的诊断，再接主控：

```sh
sh scripts/run_tts_pi.sh --check --output output/pi-check-01
```

也可用 `python3 -B -m tts.doctor --backend espeak-ng --output output/pi-check-01`。诊断记录实际架构、Python、引擎版本、音频格式、正常/慢速耗时，并检查慢速音频是否更长。它不会测试麦克风、扬声器、可听性或端到端时延。输出须为新建或空目录。

返回设备压缩包后，可安全导入并重新核验；工具不运行包内代码，拒绝路径越界、链接、哈希或帧数不符：

```sh
python -B -m tts.import_pi_run experiments/results/tts_pi_20261202/source/pi-tts-01.tar.gz --output output/pi-import-new
python -B -m tts.prepare_listening output/pi-import-new/files/output/pi-evaluation-01/results.json --output output/pi-listening-new --forms 3
```

## 可选 Piper 神经语音候选

为继续比较“粗糙、生硬”的听感，提供显式启用的 Piper ONNX CPU 后端。在本机 Windows、Python 3.10.4、2 线程上已生成 15 条对照和 D→E 的 6 条音频。这批电脑音频已收到组内同句播放评分，尚未在树莓派推理。默认 `auto` 仍选择原后端。此前的 [5 条试听包](../experiments/results/tts_pi_20261202/playback-probe.zip) 与本次新原生后端的输出分开记录。

在独立环境中安装可选依赖并显式下载模型；合成过程只读取本地文件：

```sh
python -m venv .venv-piper
# Linux：. .venv-piper/bin/activate
# Windows PowerShell：.venv-piper/Scripts/Activate.ps1
python -m pip install -r tts/requirements-piper.txt
python -B -m tts.download_piper_voice --output output/piper-model
python -B -m tts tts/data/demo.jsonl --backend piper --piper-model output/piper-model/zh_CN-huayan-medium.onnx --output-dir output/piper-demo
python -B -m tts.evaluate --backend piper --piper-model output/piper-model/zh_CN-huayan-medium.onnx --output output/piper-evaluation-new
```

Python 接口为 `SpeechSynthesizer("output/piper", backend="piper", model_path="output/piper-model/zh_CN-huayan-medium.onnx")`；可配置 `threads`、`volume`、`slow_scale`。同一串行工作实例复用模型；首段记录加载耗时，后续记录 `cpu_model_reused`。默认正常和慢速长度参数分别为模型默认值的 1 倍和 2 倍，实测音频时长并非精确两倍。本次 5 组慢速比正常长约 31%–62%。依赖或模型不可用时明确失败。

下载器固定模型版本与三个文件的 SHA-256，不将权重放入 Git 或试听包。[原模型卡](https://huggingface.co/rhasspy/piper-voices/blob/670c4b326e8dfbdbbe6c14a9c5f56d4bb93dcd05/zh/zh_CN/huayan/medium/MODEL_CARD) 把训练数据许可标为 Unknown；当前仅作本地候选评估，未将其确认为可再分发的最终音色。Piper 软件本身的许可见 [官方仓库](https://github.com/OHF-Voice/piper1-gpl)，接口依据其 [Python 文档](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md)。

12 月 3 日回传确认：实际用户空间为 armhf，Python 3.13.5 指针位数为 **32**，与 aarch64 内核不同。上面的现代 Python Piper 安装路线未在该设备验证；该设备先使用下面的显式原生后端，不要求重装系统或安装 Python ONNX 包。

复建同句排查包（原树莓派正常/慢速、电脑候选正常/慢速、原音乘 0.75）：

```sh
python -B -m tts.prepare_playback_probe --pi-report output/pi-import-new/files/output/pi-check-01/report.json --piper-model output/piper-model/zh_CN-huayan-medium.onnx --output output/pi-probe-new
```

降低电平只提供播放链路的排查对照，不作为降噪或自然度改善结论。正式复述实验仍使用匿名的 `public-listening.zip`，两种表单不可混用。

## 32 位 armhf 设备的原生候选

`piper-cli` 调用本地原生程序，Python 只负责输入、分段、文件检查和电平处理。使用 [官方固定发布版](https://github.com/rhasspy/piper/releases/tag/2023.11.14-2) 的 ARMv7 运行包；其 [原始说明](https://github.com/rhasspy/piper/blob/38917ff/README.md#installation) 列出了 32 位 Raspberry Pi 的原生程序。它属于旧归档项目，不是前面 Python Piper 1.8.0 的同一版本。

在更新后的 E 岗代码目录执行（无需 sudo/pip）：

```sh
python3 -B -m tts.download_piper_runtime --arch armv7l --output output/piper-armhf
python3 -B -m tts.download_piper_voice --output output/piper-model
sh scripts/check_tts_armhf.sh output/pi-piper-armhf-01
```

下载器固定运行包 SHA-256，核验后才解压；不运行下载包内的安装脚本，保留其相对库链接和随包资料。只写指定的项目目录，不安装系统库。已有非空运行包输出会拒绝覆盖；模型已有且哈希正确时可复用。再次测试换用 `output/pi-piper-armhf-02` 等新结果名。

设备脚本记录环境，生成 2 条诊断与 15 条对照，保存日志并打包成 `output/pi-piper-armhf-01.tar.gz`；失败也保留可回传的结果。2026-12-03 这条路线已在该树莓派实际生成 17 段有效文件，并返回正常/慢速的现场试听反馈；见 [原生板端记录](../experiments/results/tts_pi_piper_20261203/README.md)。先前 Linux x86_64 与 QEMU 结果继续单独保留，模拟耗时不作板端性能。

```python
engine = SpeechSynthesizer("output/native", backend="piper-cli",
    executable="output/piper-armhf/piper/piper",
    model_path="output/piper-model/zh_CN-huayan-medium.onnx", pcm_gain=0.75)
```

同一请求的分段通过一次 JSONL 子进程完成，共享一次模型载入；不同请求重新开启进程，不宣称跨请求常驻。`batch_subprocess_ms` 只在首段记录共享进程耗时，其他段为 0；总请求看 `tts_ms`。默认子进程超时 120 秒，不可用时明确失败，不隐式换回 eSpeak。原生程序与 Python 1.8.0 的波形、音素前端和响度可能不同，先前的 5 分不直接套用到这批新音频。

## PCM 电平设置

回传反馈称原音乘 0.75 后杂音减轻。现在统一接口支持 `pcm_gain=0.75` 或 `--pcm-gain 0.75`；默认 1.0。此处理仅缩放 PCM16 采样值，不重采样、不归一化、不滤噪，保持帧数和真实静音，并对最终文件重算幅值与 SHA-256。允许大于 0 且不超过 1 的有限值。

```sh
sh scripts/run_tts_pi.sh --check --pcm-gain 0.75 --output output/pi-espeak-gain075-01
```

新实现对原 Pi 文件的处理与之前试听的 05 文件逐字节一致。这支持按回传意见提供该配置，不证明已定位或消除杂音，也不把新处理耗时套入旧板端结果。

## 可选分段缓存

板端 Piper 已可用，但长句首次请求约需 9–13 秒。`cache_size=16` 或 `--cache-size 16` 可在同一固定后端实例内复用已经合成的相同文字、相同语速的原始分段；默认 0 关闭。保留原来的串行调用方式，正常/慢速分开缓存，每次仍返回新的音频路径、turn_id 和本次 `tts_ms`。新文本、另一档语速或已淘汰的段仍需合成。

```python
engine = SpeechSynthesizer("output/native", backend="piper-cli",
    executable="output/piper-armhf/piper/piper",
    model_path="output/piper-model/zh_CN-huayan-medium.onnx",
    pcm_gain=0.75, cache_size=16)
```

缓存只保留校验通过的 WAV 字节，条目数可设为 0–128，音频字节总量最多 8 MiB，另有少量元数据；内存随实例释放，不依赖 A 是否移动返回的 WAV。音频在缓存后才按本次分段加入静音并处理电平。同一请求内重复段共享一次生成，混合命中时只把缺失段交给后端。成功结果记录 `cache_hits/cache_misses/cache_storage_bytes` 和段级 `cache_origin`；命中不沿用旧的模型加载/子进程耗时。

桌面 Linux 原生程序的 5 次实际文件请求验证了重复正常/慢速音频哈希一致、三次重复均命中。随后 A 的真实 Pi 联调日志记录同句正常首次 2279.023 ms、重复 66.590/126.111 ms，慢速首次 2773.624 ms、重复 98.008 ms；这是一次设备运行的缓存观察，没有新 WAV 字节和独立重复对照，不推广为稳定加速倍数。缓存不加速首次长句，也不代表模型跨请求常驻。新场景可按需检查：

```sh
python3 -B -m tts.probe_cache --backend piper-cli --piper-executable output/piper-armhf/piper/piper --piper-model output/piper-model/zh_CN-huayan-medium.onnx --pcm-gain 0.75 --cache-size 16 --output output/pi-piper-cache-01
```

## 课程 Tacotron 2 CPU 兼容基线

保留原 `speech/语音合成/tacotron2/`、权重和许可证，未修改课程源文件。可选后端在隔离子进程中使用原模型、75 符号表与权重；先用拼音前端，再按原参数重建波形。旧 librosa 的位置参数/STFT 接口与现代版本不兼容，波形部分使用现代 librosa 的 mel 伪逆和 Griffin–Lim，因此这是“兼容 CPU 基线”，不是未经改动的原脚本结果。

安装适合目标 CPU 和 Python 版本的 PyTorch，再安装可选依赖：

```sh
python -m pip install -r tts/requirements-tacotron.txt
python -B -m tts tts/data/demo.jsonl --backend tacotron2 --output-dir output/tacotron
```

可用 `--tacotron-python <解释器路径>` 选独立环境。Python API 还可指定 `checkpoint`、`threads`、`timeout`、`max_decoder_steps`。当前默认每段开启新进程、CPU 2 线程、最多 300 个解码步骤、45 秒子进程上限，超过上限明确失败。此模式隔离了旧模块导入和模型异常，耗时包含重复加载，不能作为常驻模型性能。未对树莓派安装 PyTorch 作成功保证。

## 对照音频与听测

以下是下一阶段可直接使用的材料和操作说明。本阶段保留空表及 `not_measured`，继续代码接入、文件验证和报告整理；机器转写结果单独归档，不写入真人表单。

```sh
python -B -m tts.evaluate --backend sapi --output experiments/results/tts_run/sapi
python -B -m tts.score_listening experiments/results/tts_run/sapi/listening_responses.csv --answer-key experiments/results/tts_run/sapi/answer_key.csv
```

5 条相同原文分别生成原始正常、优化正常、优化慢速三个条件，包含波形核验和处理耗时；不是模型训练实验。听测表初始只有表头，未填写就输出 `not_measured`、参与人数 0、指标 `null`，不生成虚构的正确率。

评估输出必须使用新的空目录，避免重跑时覆盖已填写的听测表或改变其对应音频。若目录已有文件，程序明确拒绝写入。

正式听测请征得组员同意，用相同设备和音量，隐藏条件名、交错播放顺序，听完再复述；不要提前给被试看答案。`heard_items` 用竖线分隔，例如 `钥匙|水杯`，电话写完整阿拉伯数字；清晰度为 1–5。评分按目标项精确匹配，不做模糊补全。报告需要写清参与者人数、群体、试次和偏差，组内听测不能泛化为真实视障用户效果。

可以把已有合成结果打成匿名音频包：

```sh
python -B -m tts.prepare_listening experiments/results/tts_20261201/sapi/results.json --output output/listening-new --forms 3
python -B -m tts.score_listening output/listening-new/public/form-01.csv --answer-key output/listening-new/private/answer_key.csv --blind-key output/listening-new/private/clip_key.csv --participant-id P01
```

只分享 `public-listening.zip`；`private/` 的条件映射和答案由测试者保留。音频使用 C001 等匿名文件名，三份表单的播放顺序不同；表单份数不是实际参与人数。未填写行不会被计为答错或被计入人数，部分填写且缺少清晰度的行会报错。未听出目标项时可留空 `heard_items`，但仍填写清晰度。语速本身可察觉，同文重复也有学习效应，因此不能把匿名文件名当作严格双盲或无偏研究。

新材料的表单与私有映射自动带 `study_id`，取自源结果文件哈希。评分会拒绝混用不同批次的表；旧版无此字段的表和对应旧映射仍可一起评分。当前正式 Piper 材料由最新真实树莓派 15 条音频生成，材料编号为 `tts-6e8e8a474d4faa08`，仍是空表。此前 eSpeak 和同句试听作为独立阶段保留。

初始记录见 [实验与交接说明](../experiments/results/tts_20261201/README.md)，最新结果见 [Piper 树莓派实测](../experiments/results/tts_pi_piper_20261203/README.md)。

固定提示可复跑 `python -B -m tts.build_prompts --backend sapi --output output/prompts`；树莓派可运行 `sh scripts/run_tts_pi.sh tts/data/demo.jsonl`。SAPI 在一次请求内复用语音对象处理各段，逐段 `synthesis_ms` 不包含共享进程的启动时间，完整请求耗时见 `tts_ms`。

接口参考：[Microsoft WAV 输出文档](https://learn.microsoft.com/en-us/dotnet/api/system.speech.synthesis.speechsynthesizer.setoutputtowavefile?view=netframework-4.8.1)、[eSpeak NG 官方项目](https://github.com/espeak-ng/espeak-ng)、[pypinyin 官方实现](https://github.com/mozillazg/python-pinyin/blob/master/pypinyin/core.py)。

## 任务感知播报与自训练时长模型（2026-12-06）

新增显式选择的任务播报接口，针对电话号码、物品清单、操作步骤、替换确认和服务条件分块。
合成波形仍来自固定的中文 Piper；本项目自行训练的是 **586参数的时长残差网络**，并实现了
时间预算下的分段语速规划、按段索引重读。未重新训练 Piper 声学模型，也未用真人清晰度作为标签。
训练与独立验证见 [实验说明](../experiments/task_prosody/README.md)。

```python
engine = SpeechSynthesizer("output/task-aware", backend="piper-cli",
    executable="output/piper-armhf/piper/piper",
    model_path="output/piper-model/zh_CN-huayan-medium.onnx",
    pcm_gain=0.75, cache_size=16)
whole = engine.synthesize_task("清单里有钥匙、水杯、雨伞。",
    task_type="checklist", policy="budget", session_id="S01", turn_id="T01")
piece = engine.repeat_units(session_id="S01", source_turn_id="T01",
    unit_ids=["item-2"], turn_id="T02")
```

`budget` 对关键单元在1.0、1.35、2.0三个 length scale 中选择，其他单元保持1.0；
`semantic` 只分块、加任务停顿，全部1.0；`uniform-normal/uniform-slow` 用于分块内部对照。
显式 `speech_rate="slow"` 优先保留用户要求，全部使用2.0。
默认预算是预测正常播报时长（含停顿）的1.4倍，可用 `budget_s` 指定0至120秒之间的预算。
模型先预测每个单元时长，加验证集欠估分位裕量，再用多选择背包规划。
“关键程度”与放慢效用是可检查的人工设计权重，尚未从用户听测中学习；放慢未必改善理解。

返回 `prosody_plan`、字符偏移、真实帧索引、分组缓存命中、模型指纹、预测预算和实测超时量。
预算是预测约束，不能当作实际截止时间保证。不可行时仍保留全部文字并标记不可行。
规则切分必须逐字覆盖规范化文本；D岗也可传入 `units` 明确指定语义边界，禁止删除或重排内容。
未知或过长单元会报错，不会擅自改写业务答案。

`repeat_units` 要求同一个串行引擎实例、同一会话、原 turn_id 与正确 unit_ids。
手机号组为 `number-1/2/3`，清单为 `item-1...`，步骤为 `step-1...`，替换为 `old-value/new-value`；
真实ID以源结果的 `prosody_plan.units` 为准。“重读第二项”等自然语言识别仍由D岗完成。
重读保持原片段语速、原顺序，省去最后停顿；不会跨会话检索历史。
索引最多32轮、128KiB序列化元数据；本接口单独持有最多8MiB原始音频缓存。
与旧接口混用时两套缓存分别受限，合计上限16MiB原始音频；默认缓存关闭。
源单元淘汰后只重新合成所选单元；源轮索引淘汰后明确失败。

本接口目前只适用于有显式分段scale能力的原生 `piper-cli`。
同档位单元共享一次原生进程，不同档位会多次加载模型，因此首次合成可能更慢。
`tts_ms` 是渲染阶段，`planning_ms` 是规划阶段，`total_task_ms` 包含整个新接口调用。
推理只用Python标准库，树莓派无需为此安装PyTorch；仍需在实际设备验证新的预算与耗时。

JSONL示例与板端文件探针：

```sh
sh scripts/check_task_tts_pi.sh output/pi-task-aware-01
```

或使用 `python3 -B -m tts.task_cli tts/data/task_demo.jsonl --output output/task-demo-new
--piper-executable output/piper-armhf/piper/piper --piper-model output/piper-model/zh_CN-huayan-medium.onnx
--pcm-gain 0.75 --cache-size 16`（写成一行运行）。
预期四个WAV、一个停止控制事件，脚本保留失败日志并打包；它不会播放扬声器或完成真人听测。
旧 `synthesize()`、默认CLI和未带 `prosody_policy` 的对话继续使用原基线；未修改A/B/C/D模块。

## 最终阶段关键词时长编辑（2026-12-13）

新增 `policy="keyword"`：任务关键单元保持源文本，在单个原生Piper进程中批量生成正常语音，
再用标准库简化WSOLA将关键部分延长至1.35倍，其余保持原时长。
`keyword-no-stretch` 是配对消融入口，保留相同分块和停顿但不改变时长。
新增 `task_type="time"` 与合法HH:MM读法，时刻单元可通过 `time-1` 等ID重读。
步骤策略将序号与动作分开，保留 `step-1` 等动作ID；实际ID始终以返回计划为准。
新方法不修改声学模型，未训练关键词识别模型或复现论文的英语音素算法。

关键词缓存与原生预算缓存独立，各最多8MiB；与旧接口缓存混用时原音总上限24MiB，另有处理工作区。
2026-12-13收到Pi回传后，关键词缓存改为原始片段4MiB、编辑后片段4MiB，总额仍为8MiB。
编辑后缓存按源WAV哈希、变速比例和编辑版本匹配，热请求/局部重读命中后直接复用相同PCM，
返回独立的 `stretch_cache_hits`、`stretch_cache_storage_bytes`；`cache_hits`仍只表示原生片段缓存。
编辑缓存命中时本次 `stretch_ms=0`，复制耗时另记，不冒充新合成。
显式慢速要求继续保留。预算仍为预测，不能保证实际截止时间。
175068f版已有34份Pi生成记录和8份实际播放记录，声调/自然度仍有反馈问题；
新增编辑缓存只在本地双平台验证，未收到该修复的Pi计时。详见[本轮核验与排查](../experiments/pi_prosody_20261213/README.md)。
此前22559eb预算版已收到真实Pi回传，见 [原始回传核验](../experiments/results/tts_pi_return_20261212/README.md)。

```sh
sh scripts/check_keyword_tts_pi.sh output/pi-keyword-01
```

默认34份WAV，包含每类3次同文冷/热与局部重读。`TTS_TRIALS=1` 可运行14份快速检查。
文件生成之外的播放、麦克风与停止控制由A的串行工作线程/有效轮次管理配合，停止不要排在合成任务之后。
完整对照、原始数据、听测工具和人工核对流程见 [最终阶段说明](../experiments/final_tts_20261213/README.md)。
