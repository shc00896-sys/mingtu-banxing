# 组长上板操作 · 明途·伴行 B 岗

当前组内 Pi 为 32 位 armhf，请使用[32 位私包与操作说明](ARMHF.md)。本手册适用于另有兼容 64 位环境时的原发布包。

组长独立在树莓派上运行。把组内私发的 `mingtu-b-leader-kit.zip` 放入板端用户的下载目录，在该目录打开普通终端。APP 可执行终端命令；四段人声由组长本人朗读。首次解压和启动是一行：

```sh
python3 -m zipfile -e mingtu-b-leader-kit.zip mingtu-b && python3 mingtu-b/start.py
```

以后在同一目录执行 `python3 mingtu-b/start.py`。每次首测建立新批次。无需网络、sudo 或向 B 开放 SSH。APP 请保留交互式终端，把提示读给组长。除非已从组长本人得到本次确认，不要代答开麦提示或自动播放朗读样例。

## 首测约四十秒收音

程序先从系统读取设备信息、实际 Python、用户空间位数、glibc、磁盘和录音卡，再在当前用户的 B 专属目录验证和复用／安装匹配离线依赖，加载冻结的 WeNet 与唤醒头，进行一次固定合成 WAV 回放。等终端提示确认麦克风时，组长确认 A 主控已正常释放录音设备、参与者同意组内录音，输入 `y`。每轮按一次回车，看到“开始”后，先留半秒环境声，再按表朗读。屏幕实时显示原始事件。

| 轮次 | 怎么说 | 检验什么 |
| --- | --- | --- |
| 1 | 单独叫一次“小途小途”，然后保持沉默直到本轮结束 | 同一条录音同时验证直接呼叫命中及随后 5 秒无指令；应得到一次 wake、一条 empty，原因 no_speech_within_listen_wait，跳过 D |
| 2 | 正常语速连贯说“请说小途小途” | 句内提及，应拒绝唤醒 |
| 3 | 正常语速连贯说“不用小途小途” | 否定提及，应拒绝唤醒 |
| 4 | 先叫“小途小途”，停约 1.5 秒，再说“创建出门清单” | 同一帧流经过唤醒、收音、断句、attention，检查可交付状态与原始转写 |

首测只验证到 B 的交付边界。第 4 轮逐字有差异会在报告标出，可用留存的命令切片核查。每个负例都保留整段原声和候选分数；完全没截出候选时列为待核听。已在群内交付给 D 的五条指令不用重录。这次的建单录音含唤醒前后连续原声，专门检查这段链路。

**回传。** 结束时把终端最后一行“组内回传文件”后的整个 `*-PRIVATE.zip` 私发给 B。默认目录是 `~/mingtu-b-return/`。首测失败、麦克风忙、仅完成环境检查或手动中断时，也回传本次生成的包；若终端被强杀，未打包的已落盘文件还在同一目录。包内含真人声音，请使用组内私聊。固定回放放在 `fixed/`，与四次实录分目录保存。

## 第二阶段，安静与实际室内噪声各 30 条

在原下载目录运行，程序显示每一句，不需念唤醒词。保持同一说话人、设备和麦距，第二次选择确有日常背景声的室内。每句录 7 秒，回车保留，r 重录，s 标记跳过，q 保存进度。重跑同一条命令接着录。默认匿名代号 lead01、分组 dev；另一个说话人加 `--speaker lead02`。每种环境单独回传一个压缩包。

```sh
python3 mingtu-b/start.py --phase2 quiet
python3 mingtu-b/start.py --phase2 noise
```

每批完成后自动封存逐条 WAV 的 SHA-256、独立的推理 manifest 与参考文本。兼容环境会用现有六方案评分，保留原始 attention、候选、逐条解码耗时、CER、关键词与下游动作对照。数字噪声回放与实际环境分别报告。这个批次用于诊断；既有冻结测试集的模型、阈值和划分沿用原交付。

## APP 读取结果与异常处理

| 观察到的情况 | APP 应执行的动作 |
| --- | --- |
| 仅可运行文件回放，A 在使用麦克风 | 在开麦提示直接回车，或用 `python3 mingtu-b/start.py --replay-only`。固定回放不打开声卡。不要停止 A 的进程或调整音频路由。 |
| 设备不止一个 | 在终端列出的声卡中选实际麦克风，按提示输入设备名。也可按组长确认的输入编号加 `--device plughw:1,0`（1,0 是示例）。原始枚举保存在 `device.json` 的 `alsa_capture`。 |
| 设备忙、共享锁被持有、无可读占用状态、无输入卡、缺 arecord 或权限 | 保留本次 ZIP，组长使用已有方式正常释放设备或接入原定麦克风后重试。脚本不启停主控、不改声卡、用户组或系统包。设备被其他用户占用也不能抢开。 |
| 32 位用户空间、缺少某一 ABI 的离线包、低磁盘、依赖或固定回放失败 | 先看 `device.json`、`run.json.runtime_problems`、`install.log` 或 `fixed/`。仍可按提示用系统已有 ALSA 采集并回传；模式写为 capture-only，板上 ASR 时延、命中和转写留空。以后可离线分析这些 WAV。对于受支持的其他 64 位 CPython，可私下补入与 release.json 一致的 wheelhouse/wheels-cpXXX.tar，或用板上已有的匹配解释器重跑 start.py。 |
| 固定回放通过，真人漏唤醒／建单转写有误 | 照常提交完整 ZIP。对照 `first.json`、各轮 `events.jsonl`、`input.wav` 及 `segments/`。记录原文与触发原因，两者都保留。 |
| 录音提前结束、超时、全零、ALSA overrun 或队列溢出 | 查看 `field-errors.log`、逐轮状态和已落盘的原声。异常轮不计为通过。首测重新运行另建批次；30 条使用原命令续录。 |
| 返回码 | 0 表示该流程完成，逐项对错见报告；2 为主动暂缓、部分录制或中断续录，3 为板端推理未就绪，1 为运行错误，Ctrl+C 可返回 130。 |

`device.json` 记录当前硬件、系统与 Python 解释器的位数、SOABI、系统报告的架构、内存、磁盘和输入卡。模型冷加载计时从实例化开始；进程峰值为该推理进程全生命周期的 RSS 峰值，单位 MiB。每条推理事件的 `asr_ms` 为对应候选或指令的计算时间，`elapsed_ms` 为该段开始以来的墙钟时间，`start_ms/end_ms` 为音频样本时间轴。真人原声、转写、私包和回传 ZIP 保存在 Git 之外。实际播放起点和全系统响应时间由 A 在播放端记录。

设备型号和 Python 参考 E 岗 12 月 2 日实测：Pi 4 Model B Rev 1.2、3.7 GiB、Raspbian 13、aarch64 内核、Python 3.13.5。E 的 eSpeak 数据目录含 arm-linux-gnueabihf，故须以本进程指针宽度和 ABI 选择 wheel。E 的 22,050 Hz 是合成输出；B 用 16,000 Hz 单声道 PCM16 收音。详见[实测报告](https://github.com/shc00896-sys/mingtu-banxing/blob/22d47d76c2399fb7bfbf4caa8eb3d74c7b15ccba/experiments/results/tts_pi_20261202/README.md)。

## A 的主控接入

B 收到仅采集的私包后，可在电脑端解压到独立目录，对每一轮的 `input.wav` 运行 `python -B -m asr.pi.live --wav 输入WAV --out 独立输出目录`。30 条批次用 `python -B -m asr.evaluation.compare_commands --manifest 采集目录/commands/manifest.jsonl --labels 采集目录/commands/labels.jsonl --dialogue-root 正式D目录 --out 独立输出目录`。原声来源沿用设备报告，新测时延和峰值内存归电脑端；原始 ZIP 留存。

当前公开 main 的[实施规划](https://github.com/shc00896-sys/mingtu-banxing/blob/a77a0c7445553db1fae424b6f823985c324cd259/docs/plans/2026-11-30-mingtu-banxing.md)确定 A 持有麦克风、播放时暂停采音、播放结束后恢复。当前未见 A 的可执行主控入口。A 接入时直接传入自己的 PCM 帧，B 无需再次打开声卡。A 和独立采集可共用 `asr.pi.microphone.mic_owner()` 与 `MINGTU_MIC_LOCK`；同一设备的不同用户须使用双方已有权限的同一锁文件。独立首测还检查 ALSA 子流并打开直连设备。主控在另一台机器或另一用户下时，也须由组长确认实际占用。

```python
from pathlib import Path
from asr.wake_stream import WakeAsrAdapter, load_config

adapter = WakeAsrAdapter(load_config("asr/wake_config_trained.json"), output_dir, session=session_id)
for event in adapter.run(pcm_frames):
    if event["event"] == "turn" and event["status"] == "ok" and event["deliver_to_d"]:
        on_recognized(event["turn_id"], Path(event["audio"]), event["text"])
```

`output_dir`、`session_id`、`pcm_frames`、`on_recognized` 由主控提供。采音线程在同步推理期间继续收帧，每帧 320 个采样、640 字节、20 ms 的小端 PCM16。B 保存的 WAV 交 C；同一 turn_id 的原始 text 与可用 perception 交正式 D。empty、too_short、no_speech、timeout、error 或没有 wake 时跳过任务执行；保留 reason、d_status 和仅供诊断的 partial_text。按流维持同一模型实例，换会话使用独立目录避免音频重名。
