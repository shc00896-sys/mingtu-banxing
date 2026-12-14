# E岗：任务感知播报、自训练时长预测与局部重读

2026-12-06。面向纯听觉交互中的电话号码、清单、步骤、替换确认、服务条件，完成可选择的新接口、
自己训练的时长网络、四条件音频对照及待开展的听测材料。旧版接口继续作为基线。

## 实际实现

1. **任务单元切分**：电话号码按3/4/4分组，清单按项目、步骤按序号、替换按旧值/动作/新值切分。
   业务否定与条件保留原文。每个单元有稳定ID、原文偏移和实际音频帧位置。
   所有单元按序拼接必须逐字等于规范化后的源文本；不通过删词满足预算。
2. **自训练单调残差时长网络**：26维文字特征，26→16→8→2，tanh，586个神经网络参数，另有2个线性系数。
   标签是固定中文Piper产生的实际WAV秒数。以训练集拟合的字数线性估计为基础，学习有界残差；
   对length scale的时长关系保持单调。JSON权重约22KB，部署推理仅用Python标准库。
3. **预测预算下的分段语速规划**：关键片段候选scale为1.0/1.35/2.0，背景片段为1.0。
   加入任务停顿与验证集欠估裕量，通过多选择背包选择整套语速。
   目标权重是明确的人工设计先验，尚未从真人理解效果训练，不能称为“学习到最优可懂度”。
   显式要求慢速时，保留用户选择。
4. **会话内局部重读**：只合成/复用用户指定的原单元，保持顺序与原语速。
   可重读“第二项”“最后一组号码”，上游D岗需将自然语言映射为返回的unit_id。
   不索引其他会话；原轮被淘汰、索引错误或重复turn_id会明确失败。

波形生成仍用原生Piper及 `zh_CN-huayan-medium.onnx`，没有重训声学合成器或微调音色。
新增贡献在时长预测、受预算约束的任务播报与错误恢复方式；不是首创某类算法或复现完整论文。
新代码位于 `tts/duration.py`、`task_plan.py`、`task_render.py`、`task_cli.py`。

## 真实数据与模型选择

原始文本是项目编写的虚构任务刺激，不是真人录音、真实业务规定或用户评语。
180条不重复文本，每条1.0/1.35/2.0三档，共540段原生Piper音频。
训练100条/300段，验证40条/120段，原测试40条/120段；按模板家族分开，同一句的三个速率放在同一集合。
音频均22050Hz单声道PCM16，标签由帧数/采样率得到；原测量记录保留四位小数。
CPU训练使用Python3.10.20、PyTorch2.5.1+cu121（实际在CPU、2线程）、NumPy2.2.6。
原生采集与任务实验使用WSL Ubuntu22.04 x86_64、Python3.10.12。

第一版1426参数绝对时长MLP在原测试集失败：MAE **0.973秒**，比字数线性基线 **0.591秒** 更差。
报告、权重与预测均保留在 `training/`。看到这一测试后才改为有界残差结构，因此不能再次把原测试称为未见数据。
第二版只用原训练/验证集拟合、早停和选种子/残差混合比例，没有用原测试拟合。
三种种子20261216/17/18，按验证MAE选20261216、epoch74、残差混合1.0；训练脚本包含完整选择过程。

随后冻结第二版权重和预测代码，在生成对应音频前保存另外30条文本的90个预测、时间戳和SHA-256。
再实际生成90段新音频，按原始帧数重新核算；没有根据新测试重新训练或调参。
本地冻结记录用于检查实验顺序，不是第三方时间认证。

| 新测试的时长预测 | MAE/秒 | MAPE |
|---|---:|---:|
| 字数线性估计 | 0.7409 | 13.38% |
| 自训练残差网络 | 0.5877 | 11.15% |

平均绝对误差描述性下降20.68%。这是30个文本、五个任务模板家族的结果，三个语速相关，不能写成90个独立用户样本。
按类看，替换确认的网络MAE为0.7422秒，差于线性估计0.5831秒；其他四类较好。
后续应补充短确认句、状态/否定表达及更多模板，而不是仅按平均指标宣布全面改善。
验证裕量在新整句上覆盖88/90，但不是对未来数据或树莓派的90%概率保证。

## 四条件播报对照

同30条原文，四个条件各生成30段实际WAV，共120段。每条文本随机排列条件生成顺序，缓存关闭，固定PCM增益0.75。
`legacy-normal/slow` 均沿用原 `optimized=True` 接口；`semantic-normal` 仅加入任务分块和停顿；
`budget-neural` 增加时长预测与关键单元语速规划。内容逐字、WAV参数、帧索引与文件哈希均已核对。

| 条件 | 平均播放时长/秒 | 桌面平均处理耗时/秒 |
|---|---:|---:|
| 原优化正常 | 5.614 | 1.511 |
| 原优化整句慢速 | 8.189 | 1.814 |
| 任务分块正常 | 6.509 | 2.194 |
| 任务分块+预算规划 | 7.717 | 2.930 |

处理耗时为单轮桌面文件实验，包含文件I/O与原生进程；新接口还包含规划/首次后端初始化，原接口为 `tts_ms`。
每种文字/条件仅一次生成，不能推断稳定吞吐量或树莓派速度。
新策略平均播放时长比整句慢速短5.77%，但只有18/30条更短；电话和替换确认两类平均反而更长。
短单元的额外模型输出边界、停顿和多档位重复加载使其存在开销。
**当前不宜直接替换默认播报，也没有证明首次生成变快。**

30条预测预算均可行，实际音频也都在各自预算内。默认预算是加验证裕量后正常预测的1.4倍，较宽松；
这不意味着真实截止时间已被保证。接口持续返回 `actual_within_budget/actual_budget_excess_s`，超时不裁剪内容。
所选114个单元的时长预测MAE约0.167秒，仅涉及实际选中的动作，未对所有单元/档位做独立校准。
四条件对照也未单独隔离“神经网络对预算规划的因果贡献”；不能把全部差异归给网络。

另用五类任务各一条真实音频验证局部重读，源音频与片段共10个WAV。
片段播放时长分别1.800、1.266、2.299、1.266、5.225秒；完整源音频分别9.822、8.270、7.907、5.588、7.198秒。
五次片段均复用了所选原始单元，缓存缺失为0，桌面本次处理117–179毫秒。
这是文件级正确性与开销观察，尚未验证用户理解收益或整机纠错成功率。

Windows与Linux各58项检查通过，覆盖旧接口回归、独立穷举对照背包、预算不可行保留原文、
用户慢速选择、单调预测、scale原生命令、失败不输出部分结果、缓存、跨会话隔离与重读顺序。
新增JSONL入口和交接shell脚本还在桌面真实原生Piper运行过，生成4个WAV、2次缓存局部重读和1个停止控制。
这些新增代码尚未在真实树莓派运行。

## 复现与审计

结果索引为 `experiments/results/tts_task_prosody_20261206/`：包含所有测量表、失败/成功训练报告、
冻结预测、全120次任务结果、五类代表性四条件音频、全部10条局部重读音频及机器核验脚本。
完整训练/新测试/任务音频在本地 `output/task-prosody-20261206/`，完整音频不全部放入Git。
精简归档审计会明确报告缺失WAV数量；不能把缺少原始音频当作已逐文件复核。

```sh
python3 -B experiments/task_prosody/audit_results.py --root experiments/results/tts_task_prosody_20261206
python3 -B experiments/task_prosody/audit_results.py --root output/task-prosody-20261206 --require-all-audio
python3 -B experiments/task_prosody/audit_fresh.py --root output/task-prosody-20261206
```

全量本地机器审计核验760个WAV（540训练数据、90新测试、120对照、10重读）；不包含另4个CLI探针音频。
JSON模型、冻结预测及原测量采用原字节保存，避免Git换行转换破坏哈希。

重新采集时先准备当前平台的固定原生运行包及本地模型，输出必须使用新的目录：

```sh
python3 -B experiments/task_prosody/build_corpus.py --output output/my-task-run/corpus.jsonl
python3 -B experiments/task_prosody/collect.py --texts output/my-task-run/corpus.jsonl --executable /absolute/path/piper --model /absolute/path/zh_CN-huayan-medium.onnx --output output/my-task-run/duration-data
```

训练环境需另装 `requirements-training.txt`，设备推理无需安装。两个训练实验分别运行：

```sh
python -B experiments/task_prosody/train_duration.py --measurements output/my-task-run/duration-data/measurements.jsonl --collection output/my-task-run/duration-data/collection.json --output output/my-task-run/training
python -B experiments/task_prosody/train_residual.py --measurements output/my-task-run/duration-data/measurements.jsonl --collection output/my-task-run/duration-data/collection.json --output output/my-task-run/residual-training
```

导出模型不会自动替换部署权重；本次部署已选出的v2权重见 `tts/data/duration_model.json`。
使用新权重需明确复制到该位置并重新冻结、生成未见文本，再采集和评估。
`build_fresh_test.py --corpus <原文本JSONL> --output <新目录>` 在生成新音频之前执行；
它默认读取已部署模型。不要覆盖本次冻结记录后继续沿用旧结果。
本次新音频由 `collect.py` 从 `fresh-test/cases.jsonl` 生成；四条件由
`evaluate_tasks.py --cases <cases.jsonl> --executable <piper> --model <onnx> --output <新目录>` 生成。
原生Piper的随机声学采样和平台数值差异会使重新生成的WAV不同；训练复现应先用已保存的540条标签。

## 下一阶段验收

先在真实树莓派拉取E岗分支，复用原模型与运行包：

```sh
sh scripts/check_task_tts_pi.sh output/pi-task-aware-01
```

回传 `output/pi-task-aware-01.tar.gz`，再核对新时长模型的板端偏差、分档位加载开销和重读缓存。
这个脚本只生成文件；真实扬声器播放与A岗非阻塞播放、麦克风调度仍需联调。
D岗可选择发送 `task_type/prosody_policy/session_id/turn_id`，并用源结果中的unit_id实现局部重复。
不得让停止请求排在阻塞合成后等待。

真人听测继续留在下一阶段。目前人数0，复述准确率与清晰度均为null。
已从120个真实WAV生成4份平衡分配表，每人30个不同文本、每条只听一个条件，四份轮换覆盖全部条件。
匿名音频与空表在本地 `listening/public/`，条件映射/答案在 `private/`，只把public给参与者。
每位参与者先听一次，逐字记下复述，再由其本人评分1至5；评分不能由复述准确率换算。
建议8–12人预实验，记录实际人群/设备/音量/次序，按参与者配对分析，普通同学不代表视障用户。
数字比较完整正确率，清单比较项目召回与误添，步骤比较动作与顺序，替换比较旧/新值和状态，服务比较条件/否定。
主结果应为真人关键槽位正确率和完成时间；播放/生成时长只是代价指标。
已有的旧听测材料与旧树莓派成功记录不移作本次优化的真人或板端证据。

## 参考与方法边界

- Choi等，CHI2020，[Nobody Speaks that Fast!](https://www.dasomchoi.com/papers/Nobody.pdf)：语速偏好与个人、情境和任务有关，因此保留用户选择，不能假定所有视障用户都需要慢速。
- Yang等，ICASSP2023，[Duration-aware pause insertion](https://arxiv.org/abs/2302.13652)：区分停顿位置和时长的研究启发；本文没有复现其BERT/BiLSTM，也没有将英语LibriTTS结果套用于中文。
- [FastSpeech 2](https://arxiv.org/abs/2006.04558)：显式时长建模的参考。本项目网络预测单元总秒数，不是其音素时长网络或完整声学架构。
- Eskimez等，Interspeech2024，[Total-Duration-Aware Duration Modeling](https://www.microsoft.com/en-us/research/publication/total-duration-aware-duration-modeling-for-text-to-speech-systems/)：总时长约束的研究背景；本项目使用分段预测加离散规划，未复现其算法或引用其性能作为本项目结果。

本阶段可报告自己实现并训练了轻量时长模型，验证其新文本预测误差、分段预算与局部重读；
“更清楚、更适合视障用户、更快的整机交互”仍需对应真人与设备实验支持。
