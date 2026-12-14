# E 岗桌面实验与交接（2026-12-01）

E 由兰书恒（@lanshuheng9-oss）认领，见 [Issue #6](https://github.com/shc00896-sys/mingtu-banxing/issues/6)。当前完成桌面文件合成与接口验证，尚未验证树莓派音频设备或真实视障用户效果。

## 实测范围

| 项目 | 结果 |
| --- | --- |
| Windows SAPI，Microsoft Huihui Desktop | 5 条原文 × 原始正常/优化正常/优化慢速，15 段 WAV 全部通过非空、PCM16、单声道、16 kHz 和帧数检查 |
| 固定可听提示 | 5 段实际音频，包含就绪、聆听、处理、重试和未找到答案；见 `prompts/manifest.json` |
| D→E | D 原负责人 PR #1 固定版本的实际文本引擎，7 轮均得到预期流程：6 次合成成功，1 次停止控制不生成音频 |
| 自动测试 | 14 项通过，包含文本、分段静音、失败/超时清理、D 重读控制、批处理和听测评分边界 |
| Tacotron CPU 兼容基线 | 权重实际载入；初始 3 次探测为 2 次解码上限、1 次 35 秒超时；修正拼音标点和轻声后，默认权重短句与较长句仍在 300 步上限内未结束，均明确失败，无成品音频 |
| 真实人群清晰度和复述 | 未测。听测表仅有表头，人数 0，正确率和清晰度为 `null` |
| 树莓派/eSpeak NG | 仅提供入口和配置，当前机器无该引擎或树莓派实测记录 |

Windows 标准库部分使用 Python 3.10.4。课程模型在另一解释器 Python 3.10.20、PyTorch 2.5.1+cu121 的 **CPU 模式**运行；依赖和限制见 `tacotron/environment.json`。没有使用 GPU 合成。

## 音频和耗时

`sapi/results.json` 保留逐段规范化文本、停顿、样本数、幅度、哈希和耗时。`tts_ms` 包含 PowerShell 启动、语音对象创建、分段合成和文件写入，不包含实际播放，也不是端到端语音交互延迟。

| 文本 | 原始正常：请求耗时 / 音频时长 | 优化正常：请求耗时 / 音频时长 | 优化慢速：请求耗时 / 音频时长 |
| --- | --- | --- | --- |
| 短句 | 786 ms / 2.005 s | 652 ms / 2.005 s | 661 ms / 2.491 s |
| 电话号码 | 689 ms / 4.810 s | 676 ms / 4.380 s | 704 ms / 5.466 s |
| 三个步骤 | 750 ms / 6.920 s | 746 ms / 8.940 s | 798 ms / 10.978 s |
| 六项清单 | 812 ms / 7.380 s | 774 ms / 10.000 s | 795 ms / 12.248 s |
| 长回复 | 949 ms / 17.210 s | 869 ms / 17.850 s | 916 ms / 22.118 s |

这是每种条件一次的文件运行，没有重复测量或独立控制并发负载。优化增加停顿，因此时长变长不等于合成慢或清晰度更高。数字规范化、分段、语速三个因素也未做独立消融。

SAPI 已从逐段启动 PowerShell 改为一次请求内复用语音实例，再逐段输出 WAV、插入静音。初次测量的六项清单优化正常请求为 3364 ms，最终单次为 774 ms；前后运行未严格控制负载，不能据此宣称普遍的百分比加速。历史数据在 `sapi/per_segment_startup_results.json`，最终音频以 `sapi/results.json` 的哈希为准；若历史音频与最终内容不同，历史记录的音频路径已清空。

## 课程模型失败记录

课程默认 `checkpoint_latest.pt` 的 epoch 为 188；另试了 epoch 200 的 `checkpoint_0200.pt`，两者均为完整权重。文件尺寸和 SHA-256 在 `tacotron/weights.json`。`initial_probe.json` 与 `revised_probe.json` 保存本次实际失败、耗时和错误，不用既有示例 WAV 冒充新合成结果。

初始尝试暴露解码不结束，另一次没有在 35 秒内完成。随后将中文标点映射到训练使用的 ASCII 标点，并显式写轻声 5；修订后短句与较长句仍触及 300 步上限，耗时约 19.1 秒和 26.0 秒。现采用独立子进程、明确步数与时间上限，把失败交给 A；Windows 桌面演示明确选择已实测的 SAPI 后备。未证明课程模型对所有句子都不可用，也没有稳定的课程合成成品可用于自然度对照。

300 步和子进程模式是本次兼容入口的约束，不是原始脚本的 1000 步常驻模型测量。首次无时间上限的探索已中断，没有作为成功、超时统计样本或可靠耗时写入上述结果。

## D→E 复跑

使用 @oioioi-521 的 D 岗 PR #1，固定提交 `a650dd30f5447d862228feaa97ad4293b2ac133b`。未修改 D 代码。将该版本检出至独立目录，再运行：

```sh
python -B -m tts.probe_dialogue --dialogue-root <含dialogue和data/faq的目录> --backend sapi --output experiments/results/tts_replay/dialogue
```

`dialogue/results.json` 记录文字输入、D 实际回复、E 实际音频、慢速重读和停止。这里没有 ASR、真实感知或扬声器播放。D 文件的 LF 规范化哈希与 E 源码哈希分别保存在记录和 `run-manifest.json`。

## A 可接入的内容

1. 固定提示优先读取 `prompts/manifest.json` 对应音频；路径相对于该 manifest。
2. 动态回复使用 `SpeechSynthesizer.synthesize()` 或 `handle_dialogue()`；检查 `status` 后再播放，失败不要使用旧文件。
3. `repeat` 用 D 的 `repeat_text` 按当前语速重新合成；`stop/set_rate` 由 A 执行，E 不播放声音。
4. 设备端使用 `scripts/run_tts_pi.sh` 或 `python3 -m tts --backend espeak-ng`。先实际核验中文声线、采样率和耗时，再选择后端。

详细字段和安装见 [tts/README.md](../../../tts/README.md)。

## 仍需现场完成

- 在树莓派安装并实测 eSpeak NG 或可用的课程模型，验证设备端长短句、语速和内存；不能使用这里的 Windows 时延代替。
- A 接入扬声器、停止播放、录播互斥，并确认网页与真实播报是同一轮。
- 按 `sapi/listening_responses.csv` 采集自愿听测；`answer_key.csv` 对测试者保密。电话号码的完整数字串作为一个目标项。
- 统计真实参与人数、复述正确率和清晰度，报告参与群体与样本限制。目前 `listening_status.json` 明确为 `not_measured`。
