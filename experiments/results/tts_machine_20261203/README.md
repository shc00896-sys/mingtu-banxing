# E 岗机器回识别核查（2026-12-03）

对真实树莓派返回的 15 段 Piper 文件，已实际运行课程 WeNet 和 Whisper base 多语种模型。这里记录机器转写与要求播读文本的差异；不填写真人复述表，不生成主观清晰度。正式真人实验留到下一阶段。

## 材料与方法

音频来自 `../tts_pi_piper_20261203/source/pi-piper-armhf-01.tar.gz`，对应结果文件 SHA-256 为 `6e8e8a474d4faa086ceb26074630c61d2a77e58b54b1d20a655c3fbdec8b680a`。两次识别均在 Windows 电脑 CPU 上执行，不是树莓派识别性能。原始 22,050 Hz、单声道 PCM16 不变；识别副本经 torchaudio sinc 插值转换为 16 kHz，各条原始和派生 SHA-256 保存在 JSON 内。

- WeNet：B 岗代码提交 `c146b27269f971ea156b48d2b31fb992bade8a4f`，课程 `avg_20.pt`，attention 解码，CPU 2 线程，Python 3.10.20、Torch/torchaudio 2.5.1+cu121。模型、配置和词表指纹在 `results.json` 中。
- Whisper：`openai-whisper==20250625`，base multilingual，CPU 2 线程，中文、temperature=0、beam_size=5、无初始提示、不拼接前文。权重 SHA-256 `ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e`。
- 原文和关键词没有提供给解码器。原始转写没有人工改字；参考文本只在识别后比较。
- `comparison.json` 统一使用 NFKC、大小写规范化、OpenCC t2s 繁转简、去空格标点和逐位数字规范化；不合并同音字。CER 为总编辑距离除以总参考字符数，按字符加权。不是逐条 CER 的简单平均。

## 当前结果

| 条件 | 段数 | 参考字符数 | WeNet CER | Whisper CER |
| --- | ---: | ---: | ---: | ---: |
| 原始正常 | 5 | 111 | 264.86% | 33.33% |
| 优化正常 | 5 | 117 | 49.57% | 17.95% |
| 优化慢速 | 5 | 117 | 52.99% | 18.80% |

WeNet 原始正常条件的一条输出出现长串重复，插入错误使 CER 可超过 100%；原始输出保留。两种识别器都在优化条件下得到较低的 CER；本批慢速没有优于优化正常。电话中仍有零位遗漏，同音字也会被计错。因此只将这些数字用作有限样本的机器检查，不据此宣布某档人类听懂率更高，不换算为“准确率”或主观清晰度。

五条原文涵盖短句、电话、步骤、清单与长句；原始与优化条件要求播读的文字不完全一致，参考字符数也不同。这是一次探索性对照，不能隔离所有音频和识别器因素。识别耗时同样不能作为 TTS 耗时或整机响应时延。

## 重算与溯源

`results.json`、`whisper-results.json` 是原始运行结果，`comparison.json` 是最终统一规范化统计；原始 JSON 内的早期 strict/digit_normalized 指标与最终统一口径不同，汇报采用 `comparison.json`。

本目录对原始 JSON 和脚本快照关闭 Git 换行转换，保持字节及指纹可核对。

使用已安装 `opencc-python-reimplemented==0.1.7` 的 Python 执行：

```sh
python -B experiments/results/tts_machine_20261203/recompute.py
```

重算只读三个 JSON，对每行编辑距离及汇总逐项比对，不重新下载模型或运行识别。`source/` 保留当时两次推理的原脚本快照，按原执行布局放在仓库 `tmp/` 后运行，依赖原脚本中记录的本地 B 模块、课程权重、已导入音频和隔离环境；它们是历史方法记录，不是新增的通用安装器。权重、运行库及依赖不随本记录分发。

本轮正式真人参与人数为 0，复述正确率与主观清晰度为 null。此前组长回传的三人单句评分和两条设备定性试听仍分别归各自原始记录。
