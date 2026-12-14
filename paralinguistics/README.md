# C 岗 · 副语言感知

负责人为 `onlysonder`。C 从 B 的同一段录音同时给出情绪和说话人身份，A 把结果作为 `perception` 交给 D；未登记或置信度不足时回退 `unknown`，D 用中性措辞和通用称呼。[项目规划](../docs/plans/2026-11-30-mingtu-banxing.md)

| 计划节点 | 要求 | 状态 |
|---|---|---|
| 12/4 | 推理接口 + 带标签样例，确认采样率/时长 | ✅ `perceive.predict()`；样例见 `data/paralinguistics/` 与 `scripts/fetch_demo_samples.py` |
| 12/8 | 情绪交 D、两种回复策略、低置信度返回未知 | ✅ 阈值 0.75、`unknown` 回退；与 D 已联调（见 12/1 表） |
| 12/12 | 声纹登记 + 访客回退，报告两模型耗时 | ⚠️ 登记/回退已完成并实测；板端已在 Pi 4B 32 位测过（**单条 10.7–13.3 s，不可用**），待换 64 位 + 4 线程复测（见 `docs/pi-deploy.md`） |
| 交付 | `paralinguistics/`、模型与配置说明、评估结果 | ✅ 本文 + `docs/pi-deploy.md` + 12/2、12/12 实测表 |

## 安装与复跑

在仓库根目录使用 Python 3.12 或更新版本。示例把虚拟环境和权重放在仓库外，模型下载一次后即可离线推理。

```bash
runtime_dir=../mingtu-c-model
mkdir -p "$runtime_dir"
python3 -m venv "$runtime_dir/venv"
source "$runtime_dir/venv/bin/activate"
python -m pip install -r paralinguistics/requirements.txt

> **解释器别弄错**：下面所有 `python -B -m paralinguistics...` 命令都要在上面激活的 venv
> 里执行；如果看到 `ModuleNotFoundError: No module named 'onnxruntime'`，就是用了系统 Python。
> 机器上已经建好环境时可以显式指定解释器，例如 `./.venv/bin/python -B -m paralinguistics.perceive ...`。
> **粘贴命令注意**：下面带 `#` 注释的命令块，zsh 交互式默认不把 `#` 当注释，整块粘贴
> 会报 `command not found: #`。先 `setopt interactive_comments`，或者只复制不以 `#` 开头的行。

revision=6e03d5fdfc7ff62274da9cd51f32e5d88d48a42c
for file in emotion2vec_plus_base.onnx labels.txt SHA256SUMS; do
  curl -fL "https://huggingface.co/PenxPen/emotion2vec-plus-base-onnx/resolve/$revision/$file" \
    -o "$runtime_dir/$file"
done
(cd "$runtime_dir" && shasum -a 256 -c SHA256SUMS)

# 声纹模型（25 MB）：WeSpeaker 中文 ResNet34
curl -fL "https://huggingface.co/Wespeaker/wespeaker-cnceleb-resnet34-LM/resolve/main/cnceleb_resnet34_LM.onnx" \
  -o "$runtime_dir/wespeaker_zh_cnceleb_resnet34.onnx"
# 校验值（报告里写死这行，换模型时一起更新）
#   emotion2vec_plus_base.onnx           218bb55eae31380df218724a27d78c94f8a91bc2bce0d530d3a6afc173f1f9ee
#   wespeaker_zh_cnceleb_resnet34.onnx   e7584940aeac8d5512d875e58ce6c09ba4ddad65d8128e1dac0d93aadd087ebb

sample_dir="$runtime_dir/demo"
mkdir -p "$sample_dir"
for emotion in neutral sad angry happy; do
  curl -fL "https://fun-audio-llm.github.io/audios/ser/zh_$emotion.wav" \
    -o "$sample_dir/source-$emotion.wav"
  afconvert -f WAVE -d LEI16@16000 -c 1 \
    "$sample_dir/source-$emotion.wav" "$sample_dir/$emotion.wav"
done
python -B -m paralinguistics.perceive --model-dir "$runtime_dir" \
  "$sample_dir/neutral.wav" "$sample_dir/sad.wav" "$sample_dir/angry.wav" "$sample_dir/happy.wav"
```

样音来自公开演示中同一句中文的不同语气。上面的转换命令使用 macOS 自带的 `afconvert`。组内 WAV 已符合 16 kHz 单声道 16 位 PCM 时可直接输入。情绪模型为 emotion2vec+ base 的 FP32 ONNX 导出，模型 SHA-256 为 `218bb55eae31380df218724a27d78c94f8a91bc2bce0d530d3a6afc173f1f9ee`。[模型](https://huggingface.co/PenxPen/emotion2vec-plus-base-onnx/tree/6e03d5fdfc7ff62274da9cd51f32e5d88d48a42c) · [公开样音](https://fun-audio-llm.github.io/#SenseVoice-emotion)

## 和 A、B、D 的接口

```python
from paralinguistics.perceive import Emotion2VecPerception

detector = Emotion2VecPerception(model_dir)  # 主控启动时加载一次
perception = detector.predict(asr_event["audio"]) if asr_event["status"] == "ok" else None
reply = dialogue.handle_request({
    **asr_event,
    "session_id": session_id,
    "perception": perception,
})
```

- `predict(wav)` 接收本机路径或完整 WAV 字节。每次返回一份结果，可直接放进 D 的 `perception`。
- `emotion` 使用英文标签，如 `neutral`、`sad`、`angry`、`fearful`。低于暂定阈值 0.75 或模型输出 `other`、`<unk>` 时，向 D 返回 `unknown`。阈值可用 `--emotion-threshold` 调整，联调时和 D 保持一致。
- `emotion_confidence` 是模型最高类别的原始 softmax 分数，尚未在组内数据上校准。`model_emotion` 保留阈值处理前的类别供排查。空录音、数字静音、恒定音频或不足 200 ms 的录音直接返回 `unknown`，分数为 `null`。格式不符或文件损坏会报错。
- `speaker` 与 `speaker_confidence`：未传入 `--speaker-registry` 时固定返回 `"unknown"` 与 `null`；传入本地声纹库后，`Emotion2VecPerception` 会同步做说话人比对（默认阈值 `0.85`，与 D 岗 `speaker_threshold` 对齐），低于阈值时回退为 `"unknown"`。`latency_ms` 包含读取 WAV 和执行推理，模型加载另计。[D 岗接口版本](https://github.com/shc00896-sys/mingtu-banxing/blob/58deb80c2de5cd03f04cee718855a7f3a252bdcc/dialogue/README.md#c-岗感知字段)

- 和 B 的交接：B 的每轮事件里有 `turn_id`、`audio`（原 WAV 路径）、`text`、`status`，C 直接读同一个 `audio`；只在 `status == "ok"` 时调用，其余状态传 `perception=None` 给 D。音频约定与 B 一致：16 kHz、单声道、16 位 PCM，其它格式会报错而不是静默重采样。
- 固定返回值联调：`data/paralinguistics/perception_cases.jsonl` 是 13 条真实推理结果（含 calm/anxious 两种语气、两位登记用户与访客），A 在板端模型没跑通前可以直接用它串主控和演示页，D 也能离线回放。
- 与 D 的标签对齐：D 的温和分支认 `anxious` / `fear` / `fearful` / `sad` / `angry` / `frustrated`，
  其余按中性处理。C 现在输出 emotion2vec 的九类，**焦急语气会落到 `sad`**（12 月 2 日实测），
  已能触发温和回复；如果以后要单独上报 `anxious`，需要和 D 再对一次标签表。
- 阈值 0.75 / 0.85 是两边暂定的文本联调值，实机接入后按
  「12 月 12 日 → 一条命令重跑声纹评估」重新定值，并同步更新 D 的 README。

## 声纹登记、批量评估与单元测试

新增 `paralinguistics/speaker.py`（纯 `numpy` 40 维 MFCC 均值+标准差声纹基线，无额外权重依赖），声纹模板仅保存在本地 JSON 文件中：

```bash
# 1. 登记两位组员（支持传入多条 WAV 计算均值模板）
python -B -m paralinguistics.speaker enroll --registry ../mingtu-c-model/speakers.json --speaker S01 s01_enroll1.wav s01_enroll2.wav
python -B -m paralinguistics.speaker enroll --registry ../mingtu-c-model/speakers.json --speaker S02 s02_enroll1.wav

# 2. 单独测试说话人识别与访客回退
python -B -m paralinguistics.speaker identify --registry ../mingtu-c-model/speakers.json --threshold 0.85 test_guest.wav

# 3. 情绪 + 声纹联合推理
python -B -m paralinguistics.perceive --model-dir "$runtime_dir" \
  --speaker-registry ../mingtu-c-model/speakers.json --speaker-threshold 0.85 test.wav

# 4. 批量评估（CSV/JSONL 含 wav, expected_emotion, expected_speaker）
python -B -m paralinguistics.evaluate --manifest manifest.csv \
  --model-dir "$runtime_dir" --speaker-registry ../mingtu-c-model/speakers.json

# 4b. 加阈值扫描与 markdown 报告（EER、漏识/误认曲线、当前阈值操作点）
python -B -m paralinguistics.evaluate --manifest manifest.csv \
  --model-dir "$runtime_dir" --speaker-registry ../mingtu-c-model/speakers.json \
  --sweep --report-md eval-report.md --details

# 5. 运行离线单元测试
python -B -m unittest paralinguistics.test_perceive paralinguistics.test_frontend paralinguistics.test_contract -v
```

如果本地已下载 WeSpeaker 中文声纹模型 `wespeaker_zh_cnceleb_resnet34.onnx`（25.3 MB），在 `enroll`、`perceive` 和 `evaluate` 命令中加上 `--speaker-model "$runtime_dir/wespeaker_zh_cnceleb_resnet34.onnx"` 即可启用 ONNX 声纹嵌入。

## 12 月 12 日：声纹前端对齐、阈值扫描与板端部署

### 声纹前端对齐（会影响已登记的模板）

WeSpeaker 的 ONNX 声纹模型吃的是 80 维 Kaldi fbank。以官方 `wespeaker/bin/infer_onnx.py`
的 `compute_fbank` 为准：波形乘 32768，`kaldi.fbank(num_mel_bins=80, frame_length=25,
frame_shift=10, dither=0, window_type="hamming", use_energy=False)`——也就是
**Hamming 窗、20 Hz–Nyquist、snip_edges=true、去直流、FLT_EPSILON 对数下限**——
最后按维减均值（CMN，不做 CVN）。

此前 `speaker.py` 里的手写版本用 HTK Mel 刻度、`high_freq=7600` 和 `1e-6` 下限，
低频/近静音帧的数值与训练前端不一致，**在干净语音上把异人分数抬高了一倍多**。
现在 `paralinguistics/frontend.py` 与之对齐，并与 `torchaudio.compliance.kaldi.fbank`
同参数对拍（最大误差 1.8e-4，见 `test_frontend.py`）。三组数据的对照（余弦相似度）：

| 前端 | 课程语料：同人 28 对 / 异人 8 对 | 真机 9 条：同人 6 对 / 异人 15 对 |
|---|---|---|
| 旧手写（Hamming / HTK Mel / 7600 / 1e-6） | 同人 0.835（最低 0.761），异人 **0.231**（最高 0.272） | 同人 0.826（最低 0.767），异人 0.496（最高 0.581） |
| **官方（Hamming / Kaldi Mel / Nyquist / eps）** | 同人 0.821（最低 0.728），异人 **0.073**（最高 0.116） | 同人 0.828（最低 0.779），异人 0.463（最高 **0.636**） |
| 中途试过的 Povey / snip=false / 7600 | 同人 0.843（最低 0.770），异人 0.102（最高 0.136） | 同人 0.808（最低 0.739），异人 0.467（最高 0.639） |

三点结论：

1. 干净语音上，官方前端的异人分数从 0.23 降到 0.07，这是最主要的收益；
2. 真机数据上同人分数基本持平（0.828 vs 0.826）、异人均值下降（0.463 vs 0.496），
   但**最高的异人对（`s01_enroll1 ↔ guest_test` = 0.636）反而略高**——这位访客与 S01
   音色本来就接近，属于数据本身的难点，不是前端问题；
3. 用登记模板识别时访客最高 0.6415，仍远低于阈值 0.85，2 位登记用户都能被正确叫出名字。

> 注册表记录的 `frontend` 指纹由 `speaker.FBANK_PARAMS`（窗型、采样率、边沿处理等）派生，
> 参数一改指纹就变，旧 `speakers.json` 会明确报 `Registry feature frontend mismatch`，
> `scripts/refresh_speaker_eval.py` 会自动把旧文件备份成 `.bak` 并重新登记。
> 下面 12 月 2 日那张表已补上官方前端的复测行。

### 阈值扫描与评估报告

`evaluate --sweep` 扫声纹阈值给出 EER、当前阈值的漏识/误认操作点，以及
“目标误认率 ≤ 0/1%/5% 时的建议阈值”；`--report-md` 直接产出可贴进组报告的 markdown。
情绪侧给的是“覆盖率–准确率”曲线，用来判断 0.75 这个阈值是否合理。
样本少于 5 条时报告会标注“只能作参考”。

### 12/12 复测：确认改动没动到情绪链路

同一组公开样音（`fun-audio-llm` 演示，转 16 kHz 单声道）用当前代码重跑，与 12 月 1 日记录一致：

| 样音 | 模型原始标签 | 交给 D 的标签 | 置信度 | 耗时 (ms) | 12/1 记录 |
|---|---|---|---:|---:|---|
| zh_neutral | neutral | `neutral` | 1.000 | 230 | 一致 |
| zh_sad | sad | `sad` | 1.000 | 254 | 一致 |
| zh_angry | angry | `angry` | 1.000 | 197 | 一致 |
| zh_happy | neutral | `unknown` | 0.474 | 217 | 一致（低于 0.75 回退） |

情绪 3/4、中位 224 ms。说明本次改动（声纹前端、评估、部署脚本）没有改变情绪侧行为。

同一批真机录音里的两条语气样本用当前代码重跑，也与 12 月 2 日记录一致：
`calm.wav` → `neutral`（0.99999）、`anxious.wav` → `sad`（0.99984）。

### 一条命令重跑声纹评估（换前端 / 换模型 / 补录音后都用它）

先把录音按命名约定放进一个目录：

| 文件名 | 含义 |
|---|---|
| `<说话人>_enroll_<n>.wav` | 登记录音，每人 3 条以上、与测试分开录 |
| `<说话人>_test_<n>.wav` | 测试录音，期望说话人 = `<说话人>` |
| `guest_<n>.wav` | 未登记访客（文件名含 `guest` 即可） |

```bash
python -B -m paralinguistics.scripts.refresh_speaker_eval \
  --recordings 录音 \
  --speaker-model ../mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
  --registry ../mingtu-c-model/speakers.json \
  --model-dir ../mingtu-c-model \
  --out-dir ../mingtu-c-model/eval
```

它会重新登记（覆盖同名说话人）、做情绪+声纹联合推理、扫阈值，并把 `manifest.csv`、
`report.md`、`results.json` 写到 `--out-dir`，最后打印可直接贴进报告的 markdown。

阈值怎么取：

- 登记、访客各 ≥5 条：用 EER 扫描里「目标误认率 ≤1%」的阈值；
- 样本更少：用**分数间隔中点**（登记最低分与访客最高分的中点），宁可多判 `unknown`，
  D 侧用通用称呼兜底；
- 定完把同一个值同步给 D 岗的 `speaker_threshold`（两个 README 保持一致）。

### 树莓派部署

结论与步骤见 [`docs/pi-deploy.md`](docs/pi-deploy.md)：64 位系统 + Python 3.11/3.12 可行
（onnxruntime 1.32.0 有 aarch64 wheel），32 位 armhf 没有可用 wheel。
耗时与峰值内存：在板子上跑 `scripts/pi_report.py` 一条命令即可（环境、模型校验、1/4 线程耗时、
峰值内存、端到端连通性一起出结果，输出 JSON 回传给 C）。单次测量用 `scripts/bench_latency.py`：

```bash
python -B -m paralinguistics.scripts.bench_latency \
  --model-dir ~/mingtu-c-model --speaker-registry ~/mingtu-c-model/speakers.json \
  --speaker-model ~/mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx --repeat 5 录音/*.wav
```

Mac（Apple Silicon，1 线程）参考值：加载 203 ms、3–4 秒语音预热后中位 287 ms、峰值内存 605 MB。

12 月 14 日树莓派 4B（32 位 armhf、onnxruntime 1.21）实测：加载 3.9 s、单条 10.7–13.3 s、峰值 481 MB——**不可用**，结论与 64 位复测步骤见 [`docs/pi-deploy.md`](docs/pi-deploy.md)「3.1」。

## 12 月 2 日组内真机录音实测与声纹改进对比

使用组长采集的 9 条手机内置麦克风真机录音（16 kHz、单声道、16-bit PCM WAV，3.14–4.16 s）在 Mac（arm64）CPU 单线程下完成实测：

1. **情绪识别（`emotion2vec+ base` FP32，阈值 `0.75`）**：
   - `calm.wav`（E01，平静「我找不到钥匙了。」）：`neutral`（置信度 `0.99999`，耗时 `332.19 ms`），D 岗触发**普通、正常语速**。
   - `anxious.wav`（E01，明显焦急「我找不到钥匙了。」）：`sad`（置信度 `0.99984`，耗时 `315.92 ms`）。由于模型 9 类标签不含 `anxious`，焦急语气稳定映射到 `sad`，而 D 岗对 `sad`/`anxious` 均触发**温和措辞 + 慢速播报**，已满足实际交互区分需求。
2. **声纹识别与访客回退（`S01`、`S02` 各用 2 条登记、1 条独立测试；`S03` 为未登记访客；阈值 `0.85`）**：

| 方案 | `s01_test.wav` (S01) | `s02_test.wav` (S02) | `guest_test.wav` (S03 访客) | 已登记命中 | 访客误认 | 说明 |
| --- | --- | --- | --- | ---: | ---: | --- |
| 基线：40 维 MFCC 均值+标准差 | `S01` (0.9237) | `S02` (0.9534) | **`S01` (0.9481)** | 2/2 | **1/1** | 同设备同环境录音信道均值相近，导致访客分数高于真说话人 |
| **改进：WeSpeaker ResNet34 ONNX** | `S01` (0.8828) | `S02` (0.8660) | **`unknown` (0.6160)** | **2/2** | **0/1** | 正样本与访客间隔达 `0.25`，情绪+声纹联合推理中位耗时 `367.0 ms` |
| **12/12 复测（官方 Fbank 前端，登记 2+2 条、阈值 0.85）** | `S01` (0.9048) | `S02` (0.8655) | **`unknown` (0.6415)** | **2/2** | **0/1** | 访客与 S01 音色接近（单条最高 0.636），仍是本组最像的异人；间隔 0.224 |

> 表里前两行是旧声纹前端的结果；第三行是 12 月 12 日换成官方 Fbank 前端后的同批录音复测。

## 12 月 1 日电脑端实测

Mac（arm64）、Python 3.14.6、ONNX Runtime 1.32.0、CPU 单线程。FP32 模型约 355.84 MiB，本次加载 270.48 ms。每条预热一次、实测五次，取中位数。文件路径和同一份 WAV 字节的标签及分数一致。

| 样音参考语气 | 模型候选与原始分数 | C 交给 D 的标签 | 中位耗时 | D 回复风格 |
| --- | --- | --- | ---: | --- |
| 平静 | `neutral` / 1.000 | `neutral` | 206.12 ms | 普通、正常语速 |
| 悲伤 | `sad` / 1.000 | `sad` | 229.29 ms | 温和、慢速 |
| 生气 | `angry` / 1.000 | `angry` | 180.44 ms | 温和、慢速 |
| 高兴 | `neutral` / 0.474 | `unknown` | 201.94 ms | 普通、正常语速 |
| 高兴录音加 10 dB 白噪声 | `sad` / 0.692 | `unknown` | 203.97 ms | 普通、正常语速 |
| 1 秒数字静音 | 未调用模型 | `unknown` | 0.01 ms | 普通、正常语速 |

D 使用相同的测试文本「帮我建个出门清单」，每条开独立会话，并传入 C 的实际预测。平静时回复「已创建出门清单。你想带什么？」。悲伤或生气时回复加上「我们慢慢来。」，并返回慢速。高兴样音的低分误判触发了回退。语音与 D 的测试文本分别提供，此处验证 C→D 字段交接和回复分支。公开演示样本数量有限，原始分数和检测阈值仍需用组内录音验证。

旧仓库的 SenseVoiceSmall INT8 在公开演示中能区分平静与高兴，现有 Sherpa 接口只暴露离散标签。本版用 emotion2vec+ 提供 D 所需的分数，同时保留旧基线结果供模型对照。两条模型路线的最终取舍以组内样音和板端实测为准。[旧基线记录](https://github.com/YaoYang-123456/voice-interaction-pi/blob/d8b4b25/paralinguistic/README.md)

## 组内采样与板端验证

- **情绪。** 用同一位组员录制两条「我找不到钥匙了」，分别用平静和明显焦急的语气，记录匿名说话人代号、文件名和人工语气。C 测模型实际标签，A、D 用相同文字和两次实际 `perception` 对照回复风格。公开样音用于先验证接口。
- **声纹。** 准备两位自愿登记组员和一位自愿作为访客的组员。登记与测试分开录制，访客只采测试片段。声纹模板留在设备本地，仓库记录匿名编号、是否匹配和耗时。
- **部署。** 目前验证目标为电脑端。若沿用旧项目的 32 位 `armhf` 系统，已检查当前版本 ONNX Runtime 在 CPython 3.13 / ARMv7 下没有匹配的 PyPI wheel。确认新项目板端架构后再选部署路径，并在树莓派上实测加载、推理和内存。
