# E岗任务播报机器实验归档（2026-12-06）

方法、模型结构、完整结果和限制见 [实验说明](../../task_prosody/README.md)。

本目录保留540条原训练/验证/旧测试测量、90条新测试测量、120次任务对照的全部元数据，
包括首轮失败模型及第二版残差模型。部署权重见 `tts/data/duration_model.json`。
音频按实验设计预先选每类第一条，保留五类×四条件20个WAV，以及全部10个重读示例和4个CLI探针。
其余原始音频保留于本地 `output/task-prosody-20261206/` 与本地完整数据包，未全部上传Git。

```sh
python3 -B experiments/task_prosody/audit_results.py --root experiments/results/tts_task_prosody_20261206
```

`machine-audit.json` 是本地全量760个WAV的核验结果；本目录精简审计应核验30个主实验WAV、
明确报告其余730个未包含，另4个CLI探针以其events记录对应。不能把完整审计结果误称为当前目录包含全部音频。
`verification/` 保留两平台58项检查的原控制台日志，WSL包装日志含少量编码噪声。
`manifest.json` 记录本目录其余文件的大小与SHA-256。

新版本树莓派未测；真人参与者0，准确率、清晰度为null。旧设备记录不替代本次验证。
听测只已准备4份空表，本目录不发布其私有答案映射；公开文本属于虚构实验情境。
