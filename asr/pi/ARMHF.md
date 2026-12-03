# B 岗 · Pi 4 的 32 位系统与麦克风

12 月 3 日已在组内 Pi 4 的 armhf、32 位 Python 3.13.5 上通过四项固定回放。现有私包 `mingtu-b-armhf.tar.gz` 可继续使用。现场只枚举到播放设备，下一步从下方“当现场没有录音输入时”接入麦克风并做三秒录音。固定回放命令保留供换板或换包复验。[实机报告表](../evaluation/results/pi4_armhf_20261203/README.md)

## 组长与 APP 的第一步

把压缩包放在树莓派用户有写权限的目录，在该目录打开终端。首次选一个没有同名解压目录的位置。使用板上的普通用户执行：

```sh
tar -xzf mingtu-b-armhf.tar.gz && python3 mingtu-b-armhf/start.py
```

默认做四条**合成**固定回放，用板上现有 32 位 Python 加载包内的 NumPy 和 ONNX Runtime CPU，复用 B 的逐帧状态机。它会测模型加载、推理进程峰值 RSS 和每轮解码时延，并保存原始事件。无需网络、sudo、apt、系统 pip 或麦克风。把终端最后打印的 `~/mingtu-b-return32/b32-…-PRIVATE.zip` 私下发回 B；运行失败也保留本轮包。文件回放的 elapsed_ms 为计算墙钟，音频起止为采样时间，真实交互时延另测。

退出码 0 表示流程完成；固定回放四项不一致返回 4；主动暂缓麦克风返回 2；环境或设备错误返回 1。查看 `device.json`、`run.json`、`runtime-errors.log`、`first.json`。若提示 Permission denied，先看压缩包是否原样解压到允许执行程序的本机文件系统；若提示架构、依赖或校验错误，回传 ZIP。保留旧环境与原系统卡。

## 当现场没有录音输入时

Pi 4 自身没有原生录音输入，3.5 mm 口提供音频输出和复合视频。HDMI 或 USB 扬声器能播放，也可能完全没有录音通道。USB 麦克风、具有麦克风输入的 USB 声卡或正确连接的录音 HAT 才能形成输入。课程课件第 8 页列出了阵列及 USB 麦克风，对本组设备以现场连接为准。[树莓派官方音频输入说明](https://www.raspberrypi.com/news/working-from-home-with-your-raspberry-pi/) · [ALSA arecord 手册](https://manpages.debian.org/trixie/alsa-utils/arecord.1.en.html)

1. **APP 自动枚举。** 执行 `python3 mingtu-b-armhf/start.py --devices`。记录 USB、`/proc/asound/cards`、`/proc/asound/pcm`、`arecord -l`、`aplay -l` 及捕获节点权限。此步不打开麦克风。只看见播放卡，表示仍缺可用的 ALSA 采集通道。
2. **组长连接。** 优先用手头已有、确定能录音的 USB 麦克风或含麦克风输入的 USB 声卡接原有麦克风，再执行同一枚举。USB 列表无变化时核对插头、数据线和端口；USB 可见但无 capture 时，核对设备是否只支持播放或需要驱动。若手头是 ReSpeaker 6-Mic GPIO/I²S 套件，应先确认具体板型、插座、连接和内核兼容性；由组长决定驱动配置，无需为本次试验自动改系统。[阵列厂商说明](https://wiki.seeedstudio.com/ReSpeaker_6-Mic_Circular_Array_kit_for_Raspberry_Pi/)
3. **APP 验证，组长说一句。** 确认 A 已正常释放麦克风后，运行 `python3 mingtu-b-armhf/start.py --mic-check`。输入 y，留半秒说“录音测试一二三”。若有多个输入按提示选定实际麦克风。程序保存 3 秒、48,000 个采样的 WAV、SHA-256、峰值、RMS 和满幅采样数。听回是否为本人说话可区分麦克风与回环输入。设备忙、权限不足、丢帧或全零都会记录。必要时看用户是否有实际节点的访问权限；忙碌的设备一般仍会被列出。APP 不停止服务、不改 ALSA 混音器及用户组。
4. 麦克风正常后，组长可独立运行 `python3 mingtu-b-armhf/start.py --mic-four` 取得板端真人全链路证据。手机四条已完成电脑回放。这里只为验证板上实际收音，先做固定回放不会要求再录四句。

## 推理能力与验证边界

组内旧包使用 PyTorch/torchaudio 2.11 的 ARM64 wheel，不能加载到 armhf 解释器。官方 PyTorch ARM pip 包支持 aarch64；Debian 13 的 torch、torchaudio 包表也没有 armhf。Debian 提供 armhf 的 ONNX Runtime 1.21，兼容 Python 3.13。子进程使用板上现有 CPython 3.13 和系统加载器，只给这一个进程指定包内的 Debian ARM hard-float 推理依赖，系统 arecord 继续使用它原有的运行环境。[PyTorch 树莓派说明](https://docs.pytorch.org/tutorials/intermediate/realtime_rpi.html) · [Debian torch](https://packages.debian.org/trixie/python3-torch) · [Debian torchaudio](https://packages.debian.org/trixie/python3-torchaudio) · [Debian armhf ONNX Runtime](https://packages.debian.org/trixie/python3-onnxruntime)

从原检查点导出整段 encoder/CTC 与两层 attention decoder 单步图。保留完整上下文、原词表、beam=10、缓存顺序、七特征冻结唤醒头和阈值 0.9162448110116052。端点检测和 `WakeAsrAdapter.run` 使用原实现。此入口覆盖训练唤醒、原整句对照所需的 CTC 与命令 attention；历史 CTC-prefix、领域重排和六方案评分可继续用电脑端原环境。[手机录音对照](../evaluation/results/field_20261202/README.md)及[实体 Pi 固定回放](../evaluation/results/pi4_armhf_20261203/README.md)已有逐轮证据。现场麦克风、与 A 同时运行及长期稳定性仍待验收。

## 平台方案选择

本机的 Debian armhf 用户态在创建 ONNX 会话时会把算子 schema 重复注册的诊断写到 stderr。两套配置的判决和 30 条固定句的转写在此次核验中保持一致。返回 ZIP 的 `runtime-errors.log` 保留了原始诊断，APP 应同时核对返回码与逐轮结果。

| 方案 | 对项目的影响 |
| --- | --- |
| 原 armhf 系统运行私有 ONNX 包 | 首选验证。模型与运行库留在 B 目录，现有系统与其他岗位依赖可继续用。A 仍持有麦克风，按既有约定把 16 kHz 单声道 PCM16 帧送 B。若 A 与 B 在不同 Python 进程，须由 A 选择集成方式并在正式主控上验收；此包只证明独立 B 入口。 |
| 单独备用系统卡安装 64 位 Raspberry Pi OS | Pi 4B 在官方支持清单内，可复用原 ARM64 离线包。由组长决定是否启用另一张卡。A 重新检查主控服务、声卡、播放与状态；C 核对感知模型和原生依赖；D 复测 FAQ、清单与会话；E 重测板端 eSpeak、语音资源和扬声器。保留原卡以便切回。[树莓派官方系统清单](https://www.raspberrypi.com/software/operating-systems/) |
| 树莓派采音、局域网电脑推理 | 可用作接口联调和故障定位；网络传输同时引入掉线和延迟。课程《语音信息处理综合实践整体说明》第 2 页第 7 节要求语音识别等模块及整体系统在树莓派上实现；允许笔记本虚拟平台训练。把 B 推理持续放在电脑上不能按这条要求验收为板端 ASR。若要作为正式替代，由老师确认。 |

## B 维护者复跑

在电脑端具备原 ASR 环境与匹配的模型权重时，可在隔离依赖目录安装导出依赖 `onnx==1.18.0`；本轮 PC 对照使用 `onnxruntime==1.21.0`。模型图、系统包、录音和成绩回传包放仓库外。

```sh
python -B -m asr.pi.export_armhf --out "$PRIVATE/model"
bash asr/pi/armhf_sysroot.sh "$PRIVATE/debian" /usr/share/keyrings/debian-archive-keyring.gpg
python -B -m asr.pi.build_armhf --sysroot "$PRIVATE/debian/root" --model "$PRIVATE/model" --fixtures "$PRIVATE/synthetic" --out "$PRIVATE/mingtu-b-armhf.tar.gz"
```

`$PRIVATE/synthetic` 放前次首测验收的四个固定合成 WAV。构建器只接受指定的四个合成文件哈希。软件包来自经过签名校验的 Debian trixie armhf 索引，只在构建目录内提取依赖。在 Linux 构建 tar 以保留可执行权限。板端先保留本次回放的 `device.json` 和原始计时，再决定是否进入真麦。
