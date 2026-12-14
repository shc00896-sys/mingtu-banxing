# E 岗试听回传与 ARM32 适配（2026-12-03）

本页保留适配阶段结果。之后已收到真实树莓派原生 Piper 的运行包和现场试听；更新后的设备结论与待办见 [Piper 板端记录](../tts_pi_piper_20261203/README.md)。

组长回传了 3 位组员的同句试听汇总、5 个文件的现场反馈，以及 Python 位数。Piper 候选在这次试听中得到更高的清晰度评分；原音降低电平后，反馈称杂音减轻。设备实际为 32 位 armhf 用户空间，因此增加无需 Python 推理包的原生 CLI 路线，并完成电脑验证，仍需上板运行。

## 回传资料与评分

原包 `source/mingtu-e-feedback.zip` 的 SHA-256 为 `c021ce21693071327afb43709eed2a81bc5c94705e55a83315cb5ddc921b64b6`。包内 3 个文件逐字节保存在 `source/`，汇总与各文件哈希见 `feedback-summary.json`。没有修改原文，也没有根据汇总补造每个人的表单或编号。

| 同句文件 | 来源 | 汇总中三人一致的清晰度评分 |
| --- | --- | ---: |
| 01 | 原 Pi eSpeak 正常 | 4/5 |
| 02 | 原 Pi eSpeak 慢速 | 4/5 |
| 03 | 电脑 Piper 1.8.0 候选正常，在 Pi 播放 | 5/5 |
| 04 | 电脑 Piper 1.8.0 候选慢速，在 Pi 播放 | 5/5 |
| 05 | 01 的 PCM 电平乘 0.75 | 4/5 |

这些是组长提供的聚合评分，报告人数 3、单句 1 条、按汇总计 15 个评分观察值；没有独立逐人记录、盲听/随机顺序记录或精确响度配平。只能作为本次小样本初测，不作显著性或真实视障人群效果结论。

文字为“请带上钥匙和手机”。回传说明三人反馈一致、复述内容与该句相符，但没有逐人逐文件的复述文本或测试顺序，故不计算复述正确率。此前正式 15 条匿名材料的已填表没有返回，其复述正确率和平均清晰度仍为 null；不能把这 3 人的一句试听填成 15 条实验的数据。

`feedback.csv` 记录全部 5 条都播放、未截断，设备为树莓派扬声器、音量正常。具体描述：01/02 略粗糙，02 放慢后节奏尚可，03 比 01 更自然，04 慢速比 02 合适，05 比 01 的杂音减轻。空白杂音栏不等于无杂音，且没有客观噪声测量或扬声器录音定位。

## 32 位环境与运行路线

`python-pointer-bits.txt` 报告 Raspberry Pi 4、Raspbian 13、armhf 用户空间、Python 3.13.5；执行 `struct.calcsize('P')*8` 得到 **32**。先前的 aarch64 是内核信息，不能用来选择 Python/用户空间的软件包。

新增 `piper-cli` 适配 [Piper 2023.11.14-2 官方原生发布版](https://github.com/rhasspy/piper/releases/tag/2023.11.14-2)，其 [固定版本说明](https://github.com/rhasspy/piper/blob/38917ff/README.md#installation) 提供 ARMv7 的 32 位 Pi 路线。`arm32-elf-header.txt` 证明下载的可执行文件为 ELF32、ARM、EABI5 hard-float。运行包地址、大小和项目固定 SHA-256 见 `runtime-download-provenance.json`。官方旧资产没有提供 GitHub digest，记录中的 SHA-256 是本次下载校验后固定的值，不声称为上游签名。

Python 仅做标准库调度，不安装 Python ONNX Runtime，也不改变设备系统。一次请求把多个分段作为 JSONL 交给一个原生子进程，载入一次模型；不同请求仍会重新载入，尚未做原生进程常驻。`tts_ms` 含此次进程、模型、分段、拼接、电平和文件核验；共享子进程时间只在首段的 `batch_subprocess_ms` 中记一次。

这是旧归档运行时，与已试听的 Piper 1.8.0 不同。虽然使用同一权重，音素前端、波形和响度可能变化；这里生成的新音频没有新的真人评分，不继承上表的 5 分。

## 实际验证

| 内容 | 本次实际结果 |
| --- | --- |
| 自动测试 | 同一 31 项在 Windows Python 3.10.4 和 Ubuntu Python 3.10.12 各通过 |
| ARM32 原生程序 | 在 Ubuntu x86_64 上用 QEMU user-mode 执行 ARMv7 二进制，同一模型生成 2 条正常/慢速非空 WAV |
| ARM 模拟正常/慢速音频 | 2.0085 / 2.7632 s；22.05 kHz、单声道 PCM16，最终增益 0.75 |
| Linux x86_64 原生对照 | 5 文本 × 3 条件，15 条全部成功，5 组慢速均更长 |
| 原生 D→E 文本联调 | 原 D 固定版本 `a650dd3` 的 7 轮，6 条 WAV 和 1 次停止控制 |
| 固定提示 | 原生程序生成 5 条命名 WAV 和 manifest，可直接复制到设备播放 |
| 设备脚本 | 在明确使用 x86_64 运行包的电脑环境完整执行，日志与 17 条 WAV 归档再导入核验通过 |
| 电平对照 | 新的 PCM 处理应用到原 Pi 正常文件后，与先前实际试听的 05 文件 SHA-256 完全一致 |

ARM 模拟由 64 位 Python 驱动 32 位 ARM 子程序；`arm32_qemu_check/report.json` 的平台/Python 字段是宿主环境。QEMU 6.2、cortex-a15 和 Ubuntu 2.35 armhf 交叉运行库的版本、文件哈希及执行边界写入 `run-manifest.json`。两次模拟请求约 23.0/20.2 秒，含模拟与挂载盘开销，**不能当作 Pi 时延或作速度比较**。

`native_x86_64_evaluation/`、`native_x86_64_dialogue/`、`native_x86_64_prompts/` 保存桌面实际文件；`native_x86_64_script-output.tar.gz` 是设备脚本在桌面的完整输出。`local-verification.json` 核验 28 条直接归档 WAV 和脚本包内另 17 条 WAV 的帧数、格式与 SHA-256。它们均不是新的设备录音或人类实验。

统一接口新增 `pcm_gain`，默认 1.0、可显式取 0.75。只缩放采样值，保留采样率、时长、分段静音，重算最终 RMS/peak/哈希。测试覆盖负满幅、正满幅、静音区、默认输出一致性、非法增益拒绝，以及原生 CLI 单进程批处理、超时/失败不返回部分音频和运行包哈希错误不解压。没有把降低电平命名为降噪，也不声称已经消除杂音。

## 给设备端的命令

在更新后的 E 岗代码目录运行，输出保持在项目的 `output/` 下：

```sh
python3 -B -m tts.download_piper_runtime --arch armv7l --output output/piper-armhf
python3 -B -m tts.download_piper_voice --output output/piper-model
sh scripts/check_tts_armhf.sh output/pi-piper-armhf-01
```

不需要 sudo/pip。程序不会覆盖已有非空运行包目录或结果；重跑改结果名字。把 `output/pi-piper-armhf-01.tar.gz` 整包回传，失败也回传；成功后现场播放 `check/audio/normal.wav`、`slow.wav`，记录截断、速度、杂音与自然度。若原生候选暂不可用，现有 eSpeak 可继续联调并试用同一电平：

```sh
sh scripts/run_tts_pi.sh --check --pcm-gain 0.75 --output output/pi-espeak-gain075-01
```

原生程序/模型由使用者从上游显式下载，权重和运行库不放入项目或交接音频包。模型来源和数据许可 Unknown 的原模型卡保留在前次记录；这条新路线解决运行兼容性验证，不把音色确认为已获完整再分发许可的最终部署方案。

后续仍需树莓派原生合成耗时和播放反馈、正式 15 条匿名复述表，以及 A 的停止播放/录播互斥和整机链路验证。之前已返回的位数和同句试听不再要求重复收集。
