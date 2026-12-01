# E 岗 Linux 验证与听测准备（2026-12-01）

本次在实际 Ubuntu 22.04、Python 3.10.12、x86_64 WSL2 环境验证 eSpeak NG 1.50。未使用树莓派、麦克风或扬声器，也没有真人听测分数。

## 已验证内容

| 内容 | 实际结果 |
| --- | --- |
| 自动测试 | 相同 19 项测试在 Windows Python 3.10.4 与 Linux Python 3.10.12 各通过一次；不是 38 项独立测试 |
| 两档语速诊断 | 正常 2.4023 秒、慢速 3.5439 秒；均为实际非空 22.05 kHz、单声道 PCM16 WAV |
| 对照集 | 5 条原文 × 原始正常/优化正常/优化慢速，15 段全部合成成功 |
| 固定提示 | 5 段实际 Linux 音频 |
| D→E | 原负责人 D 固定版本 7 轮通过：6 段真实合成、1 次停止控制不生成音频 |
| Linux 启动脚本 | `--check` 诊断通过；8 行 JSONL 中 6 次合成、2 次控制成功 |
| 长句本地目录对照 | 同一长句、相同语速和准备条件，另生成 3 段 WAV，用于观察输出目录影响 |

本目录交付 **31 段实际 Linux WAV**：诊断 2、对照 15、提示 5、D→E 6、本地目录对照 3。启动入口 smoke 的 6 段只在运行时核验，未重复收录，记录中用 `temporary_audio_omitted` 明确标注。第一阶段的 26 段 Windows SAPI 音频保留在相邻 `tts_20261201` 目录，后端和测试环境分开记录。

`run-manifest.json` 保存平台、架构、Python、引擎版本、Ubuntu 软件包 SHA-256、E 源码 LF 规范化哈希、命令和退出码。Linux 运行库由 Ubuntu 官方仓库软件包解压到项目临时目录，再在同一 WSL 会话内复制到 Linux 临时文件系统；没有全局安装或修改系统配置。二进制和依赖不提交仓库。目标树莓派需自行安装对应架构的包。

## 时延范围与输出目录

`evaluation/results.json` 的逐条 `tts_ms` 包含进程、分段合成、检查和写文件。当时语音库在 Linux 本地临时目录，项目及成品写到 Windows 挂载盘。长句原始正常、优化正常、优化慢速分别测得约 2.34、21.02、9.18 秒，不能据此判断树莓派速度。

随后将相同长句的输出也放到 Linux 本地临时目录，完成后再复制归档；见 `native_io_control/results.json`：

| 条件 | 本地请求耗时 | 音频时长 |
| --- | ---: | ---: |
| 原始正常 | 395 ms | 16.7674 s |
| 优化正常 | 349 ms | 16.6049 s |
| 优化慢速 | 438 ms | 24.2214 s |

这是每种条件一次的排查，未控制所有并发负载或进行随机重复，不能宣称普遍的加速倍数。它提示挂载盘和环境开销对本次测量影响很大；本地请求耗时不含随后复制到 Windows 的归档时间，两组数值的存储范围不同。设备端应在实际输出位置重新测量，不能使用 WSL 数据代替板端结果。

## 本次修正

- `铁路12306预约` 现在能逐位读出客服号码，同时保留 `ID12306A`、版本号和 ASCII 编号，避免号码边界误判。
- 评估要求新的空目录，已有音频或听测表时明确拒绝覆盖。测试确认已经填过的表单不会被改写。
- 增加 `tts.doctor` 和 `run_tts_pi.sh --check`，记录真实平台、后端、波形、语速和耗时。诊断不播放音频，不证明声音可听或实际停止播放。
- Shell 文件通过仓库属性固定为 LF，避免 Windows 检出换行影响 Linux 脚本。

## 可直接使用的听测材料

本机 `output/tts-listening-20261201/public-listening.zip` 包含原 Windows SAPI 的 15 段实际音频、3 份不同随机顺序的表单及填写说明。公开包不含原条件名、答案或条件映射；测试者私下保存 `private/`。准备与核验结果见 `listening-preparation.json`。

三份表单均未填写，实际参与人数和响应数都是 0。新评分逻辑跳过未作答行，而不会把预生成的行计为受试者或答错。生成的表单数不是人数，隐藏文件名也不是严格双盲；语速可察觉、同文重复有学习效应。

ZIP 未重复存入 Git；可用仓库里已提交的真实音频重建：

```sh
python -B -m tts.prepare_listening experiments/results/tts_20261201/sapi/results.json --output output/listening-new --forms 3
python -B -m tts.score_listening output/listening-new/public/form-01.csv --answer-key output/listening-new/private/answer_key.csv --blind-key output/listening-new/private/clip_key.csv --participant-id P01
```

这些命令只准备或评分实际填写的数据，不招募、不发送表单，也不会填入模拟的人体结果。单元测试中的示例回答只用于验证计算，不是本实验参与数据。

## 上板复跑

在树莓派安装 eSpeak NG 后，从仓库根目录执行：

```sh
sh scripts/run_tts_pi.sh --check --output output/pi-check-new
sh scripts/run_tts_pi.sh tts/data/demo.jsonl --output-dir output/pi-demo
python3 -B -m tts.evaluate --backend espeak-ng --output output/pi-evaluation-new
```

所有评估和诊断输出使用新目录。D→E 联调需另检出 D 岗固定版本 `a650dd30f5447d862228feaa97ad4293b2ac133b`，再用 `tts.probe_dialogue --dialogue-root` 指向该目录。本次只读使用原 D 模块，未修改其他岗位代码。

仍需实际完成：树莓派 ARM、音频设备播放、停止与录播互斥、真实 ASR/C 输出串联，以及真实听感和复述。当前合成成功只证明文件生成与接口行为，不能当作听懂率或无障碍用户体验结论。
