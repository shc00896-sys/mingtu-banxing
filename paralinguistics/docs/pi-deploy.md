# 树莓派部署与耗时实测

C 岗的模型（emotion2vec+ base、WeSpeaker ResNet34）都走 onnxruntime CPU，
树莓派上不需要 torch。本文给出可行的系统组合、安装步骤、耗时与内存测量方法，
以及超时时的降级路径。**目前只在 Mac 上实测过，板端数字待填。**

## 1. 结论先说

| 方案 | 可行性 | 说明 |
|---|---|---|
| 树莓派 4/5 + **64 位** Raspberry Pi OS（aarch64）+ Python 3.11/3.12 | ✅ 可行 | `onnxruntime==1.32.0` 在 PyPI 上有 `manylinux aarch64` 的 cp311–cp314 wheel；`numpy==2.5.5` 也要求 Python ≥ 3.11 |
| 树莓派 + **32 位** armhf 系统 | ❌ 不可行 | PyPI 上 `onnxruntime` 从未发布 armv7l wheel（1.32.0 只有 x86_64 / aarch64 / macOS / Windows），装不上就只能源码编译 |
| 电脑端跑 C（现状） | ✅ 已跑通 | 但端到端“麦克风→回复”必须在同一台设备上，答辩前要迁到板子 |

判断系统架构：

```bash
uname -m        # aarch64 -> 64 位；armv7l -> 32 位
python3 -V      # 需要 3.11 或 3.12
```

如果是 32 位系统，最省事的做法是重装 64 位 Raspberry Pi OS（Bookworm 起官方默认 64 位）。

## 2. 安装

```bash
# 1) 依赖
sudo apt update && sudo apt install -y python3-venv libgomp1
python3 -m venv ~/mingtu-c-model/venv
source ~/mingtu-c-model/venv/bin/activate
pip install -r paralinguistics/requirements.txt

# 2) 模型（从开发机 scp 过来，仓库里不放权重）
#    emotion2vec_plus_base.onnx (≈356 MB)、labels.txt
#    wespeaker_zh_cnceleb_resnet34.onnx (≈25 MB)
scp -r ~/Downloads/mingtu-c-model/*.onnx ~/Downloads/mingtu-c-model/labels.txt \
    pi@raspberrypi:~/mingtu-c-model/
sha256sum ~/mingtu-c-model/*.onnx      # 与开发机对比，避免传坏

# 3) 自检
python -B -m paralinguistics.perceive --model-dir ~/mingtu-c-model 测试.wav
```

> **声纹模板能不能直接拷到板子？** 可以：模板是嵌入向量，与设备无关。
> 但前提是模型文件、`paralinguistics/frontend.py` 版本、注册表里记录的 `frontend`
> 三者一致；换模型或改前端后必须重新登记（脚本会直接报 `Registry feature frontend mismatch`）。

## 3. 耗时与内存实测

### 一条命令出完整报告（交给组长用）

在板子上跑一次，把生成的 JSON 发回给 C（不含任何个人数据，只有机器信息、
模型哈希、耗时和登记编号）：

```bash
python -B -m paralinguistics.scripts.pi_report \
  --model-dir ~/mingtu-c-model \
  --recordings ~/mingtu-c-model/录音 \
  --speaker-registry ~/mingtu-c-model/speakers.json \
  --speaker-model ~/mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
  --out ~/mingtu-c-model/pi-report.json
```

它会做四件事：收集环境（板型、架构、内核、Python/onnxruntime/numpy 版本、内存）、
校验三个模型文件的 SHA-256、检查注册表后端与前端指纹、分别用 1 线程和 4 线程测
加载耗时/预热后中位耗时/峰值内存（默认取录音目录前 3 条），最后跑一条端到端
`perceive` 作为连通性证明。输出末尾每个线程给一行 markdown，直接填下表。


用 `scripts/bench_latency.py` 在**目标设备**上跑一遍（先 mac 再板子，同一批 WAV）：

```bash
python -B -m paralinguistics.scripts.bench_latency \
    --model-dir ~/mingtu-c-model \
    --speaker-registry ~/mingtu-c-model/speakers.json \
    --speaker-model ~/mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
    --repeat 5 录音/a.wav 录音/b.wav 录音/c.wav
```

输出包含模型加载耗时、每条的首轮/预热后中位耗时、进程峰值内存（`ru_maxrss`，
macOS 与 Linux 单位不同，脚本已归一化）。把最后一行 markdown 填进下表：

| 设备 | 语音时长 | 加载 (ms) | 预热后中位 (ms) | 峰值内存 |
|---|---|---|---|---|
| MacBook（Apple Silicon，1 线程，空载） | 3.0–4.3 s | 203 | 287 | 605 MB |
| 树莓派 5（aarch64，1 线程） | 待测 | | | |
| 树莓派 5（aarch64，4 线程） | 待测 | | | |

参考：板端单线程大约是 Mac 的 5–10 倍耗时（Mac 数字要在机器空载时测，机器忙时能到 3–4 倍）。按 3 秒语音估算，Pi 4 约 1.5–3 s，
Pi 5 约 0.8–1.5 s。**答辩用的 2 分钟 Demo 里，每轮多 1–2 秒等待是可以接受的上限。**

## 4. 内存预算

- emotion2vec fp32 ONNX ≈ 356 MB，onnxruntime 加载 + 推理峰值实测 605 MB（Mac）；
- 树莓派 4B 4 GB / Pi 5 8 GB 都没问题；2 GB 需要关掉桌面（`raspi-config` → Boot Options → Console）；
- 峰值内存用 `/usr/bin/time -v` 或脚本里的 `peak_rss_mb` 记录，写进报告。

## 5. 超时与降级

按项目约定，C 的推理超时或置信度不足时返回 `unknown`，D 用默认回复继续跑：

1. 先在 `bench_latency` 里确认单轮预算（建议 ≤ 1.5 s）；
2. 超预算时按顺序尝试：`--threads 2`（或 4）→ 限制输入时长（A 的 VAD 已经在断句，
   一般每条 2–5 s）→ 与 A 约定超时后传 `None` 给 D；
3. 换 int8 模型属于最后手段：**必须重测**（我们在 wav2vec2 上的实验里，普通
   `quantize_dynamic` 会让标签一致率掉到 2.4%），而且要重新登记声纹模板。

## 6. 与 A、D 的接口不变

板端只是换设备，`Emotion2VecPerception.predict()` 的返回字段不变：
`emotion`、`emotion_confidence`、`speaker`、`speaker_confidence`、`model_emotion`、`latency_ms`。
A 的主循环只需要把 `predict` 放进自己的进程里调用（模型加载一次，不要每轮重建），
D 侧不需要任何改动。

## 7. 排障

| 现象 | 原因 / 处理 |
|---|---|
| `pip install onnxruntime` 报找不到匹配版本 | 32 位系统，或 Python < 3.11；见第 1 节 |
| `ImportError: libgomp.so.1` | `sudo apt install libgomp1` |
| 首次推理特别慢（数秒） | 会话初始化 + 内存分配；用 `bench_latency` 的 `cold_ms` 与 `warm_median_ms` 区分，Demo 前可先跑一遍预热 |
| `Registry feature frontend mismatch` | 注册表是旧前端建的，重新 `speaker enroll` |
| 板端内存吃紧 | 关桌面、`--threads 1`、只加载声纹或只加载情绪（分两次启动） |
