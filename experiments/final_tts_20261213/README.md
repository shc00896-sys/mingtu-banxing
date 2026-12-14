# E岗最终阶段：关键词时长编辑与按项重读

2026-12-13。对应12月12日组内安排的问题：只对关键单元局部变速，能否提高首遍复述正确率，同时控制播报代价？
下文保留初始冻结实验口径。冻结时真人数据为空；后续已收到P01的24条耳机清晰度评分及新版Pi回传，
见[后续核验与声调排查](../pi_prosody_20261213/README.md)。复述未提供逐条答案，不报告复述准确率。

## 论文依据与本项目修改

主参考为Tuttösí等2026年预印本 [Covertly improving intelligibility with data-driven adaptations of speech timing](https://arxiv.org/abs/2603.30032)。
论文通过语音对比实验研究局部时序，Study 3使用MatchaTTS调整英语目标词附近的音素时长。
其结果提示主观“清楚”与实际识别表现可能不一致。本文借鉴局部时长调整及主客观分开评价的思路，
没有复现其音素上下文算法，也不将英语二语实验的收益套用于中文视障用户。

本项目新增的是中文任务单元策略及其工程实现：

- 电话按数字组，清单按项目，时间按完整时刻，步骤按动作短语建立关键单元。
  步骤序号作为背景单元，原动作ID仍可用于局部重读。切分必须完整、按序覆盖规范化文本。
- 支持合法24小时制HH:MM读法，例如09:05读为“九点零五分”，15:40读为“十五点四十分”。
  四条件实验都使用同一份已规范化文本，避免读法差异混入语速对照。
- 新 `keyword` 策略将所有正常语速单元放进**同一个原生Piper进程批量合成**，随后用纯Python标准库实现的简化WSOLA延长关键单元。
  关键单元目标时长为正常音频的1.35倍，其余保持原时长。参数在测试前固定，未根据听众成绩或最终测试调参。
- 采用20ms分析窗、10ms合成步长、±5ms相似性搜索和重叠相加，保持采样率，避免直接改采样率造成的音高变化。
  已用已知纯音检查主频与目标帧数，但真实语音自然度、边界伪影及理解效果仍需听测。
  WSOLA是已有的信号处理方法，本项目不宣称发明它。
- 原生预算策略仍使用原自训练586参数时长模型与多选择背包，可能为不同档位加载多个Piper进程。
  新策略也用该网络估计正常片段时长和预计预算；波形实际编辑长度按原WAV帧数计算，不重训时长网络或声学模型。
- 冻结版新策略的原始正常片段有独立8MiB有界缓存，局部重读再次处理所选片段并输出新路径。
  原生预算、关键词和旧接口三套缓存各自有界，混用时原音字节上限合计24MiB，另有元数据和处理工作区。
  默认缓存关闭。会话索引仍最多32轮、128KiB序列化元数据。
  后续缓存修复将该8MiB额度拆为原始4MiB与编辑后4MiB；冻结结果不重新标记为修复后的计时。

这是固定声学模型上的任务适配、时长预测与局部恢复方法。新增标准库实现无需给32位Pi安装Torch、NumPy或新的TTS权重。
旧 `synthesize()` 默认行为保留；只有显式 `prosody_policy="keyword"` 才进入新方法。

## 冻结与对照

旧代码锚点为 `22559eb`。保留原预算算法，统一扩展时间读法；时间类使用本轮新增前端，不能称为逐字执行旧提交。
本轮编写8条开发文本与24条新测试文本，开发/测试文本不重叠。开发文本保留备用，不参与最终指标。
24条覆盖电话、清单、时间、步骤各6条，属于小规模作者编写刺激，不能代表开放场景或24个真实用户。
生成音频之前保存测试文本、参数、模型与实现文件SHA-256，见 `protocol/frozen.json`。
冻结记录是本地实验顺序记录，不是第三方时间认证。

四个主条件：

| 条件 | 方法 | 每条件文本数 |
|---|---|---:|
| normal | 原优化正常接口 | 24 |
| slow | 原优化整句慢速接口 | 24 |
| budget | 已有时长模型与原生预算规划 | 24 |
| keyword | 单进程正常合成与关键词WSOLA时长编辑 | 24 |

每条文本的四主条件生成顺序按固定种子轮换。每个条件使用新引擎实例，无前轮段缓存；
同一测量进程共用已核验后端身份，原生合成进程仍每次重新启动。未清除OS文件缓存，不是操作系统冷启动实验。
固定增益0.75，22050Hz单声道PCM16。主条件共96个实际WAV。

另外生成：

- 24个配对消融WAV：同一批正常原始PCM、同一文本边界与停顿，只移除关键词时长编辑。
  它复用热缓存以保证基音完全相同，**其处理计时不能与主条件冷合成直接排名**。
- 24个同文热缓存WAV：同策略、同文本、同语速，逐对检查输出文件哈希与首次完全一致。
- 4个按项重读WAV：四类各一例，只返回指定单元；PCM逐字节等于源文件对应的内容切片。

148个结果WAV与108个原始单元WAV均已实际生成并核验，`audit.py` 检查帧数、哈希、单元边界、原始PCM、
同文输出一致性及源内容完整性。结果中不存在真人生成的评分或复述。

## 本次机器结果

环境：WSL Ubuntu22.04 x86_64、Python3.10.12、原固定原生Piper及中文huayan-medium模型。
各文本/主条件一次生成，处理耗时包括文件I/O，新任务API包含规划；不推断稳定吞吐量或Pi性能。

| 条件 | 平均处理/秒 | 平均播放/秒 |
|---|---:|---:|
| normal | 0.771 | 5.079 |
| slow | 0.909 | 7.426 |
| budget | 1.499 | 7.419 |
| keyword | 1.414 | 7.470 |

关键词方案与预算方案的本轮平均处理开销接近，仍慢于正常和整句慢速生成，不能宣称全面加速。
平均播放也没有缩短：电话类预算9.588秒、关键词8.545秒，但步骤类预算7.878秒、关键词9.777秒。
不能只选改善的类别，或把不同文本的指标写成同一批的提升。

配对消融平均播放6.395秒，关键词组7.470秒，显示本设计确实增加关键部分时长；没有证明首遍听对率提高。
同文关键词热缓存平均处理0.490秒，首次为1.414秒。24对输出哈希相同，热缓存仍重新做局部编辑。
它是本轮桌面配对观察，不与先前Pi片段的52–62ms混成同一性能指标。
Windows Python3.10.4与WSL Python3.10.12各66项检查通过；新增脚本还在桌面实际生成14段探针WAV。

## 已收到的真实Pi证据

12月12日组长回传的原包已经字节保留并独立复算，见
[回传审计](../results/tts_pi_return_20261212/README.md)。它对应此前22559eb原生预算版本：

- 4份实际Pi WAV、1个停止控制，音频/模型指纹与记录匹配；两个局部片段与源音频PCM切片相同，任务耗时51.826与61.719ms。
- D→E→A有9轮脚本文本播放和状态核对，D版本日志注明462c8f6。它不是真实麦克风输入，且未附这9份WAV字节。
- A岗6次打断原始日志可重算。控制输入到控制结果的中位耗时由3054.7降至111.0ms；
  同一起点到播放器进程退出的中位数为102.6与102.8ms。这里没有声学测量，采集为ALSA null。
- A岗分段首播表为每组3次，整句与分段的中位首播4891.9/3805.9ms。
  原包只含汇总CSV，未附逐次底层日志或音频，所以只能列为提供者汇总，不能称为逐事件复核。

这些属于各自岗位的设备证据，不证明本轮新增WSOLA已经上板，也不是E岗独立实现了A岗调度。

## 听测工具与后续分析

新批次 `keyword-874dc546b4cd0e2a`，4份材料，每人24个不重复文本、每条件6条，轮换覆盖每条文本的四条件。
`listening.py` 生成96段匿名音频、4个可直接打开的本地HTML工具和4份空JSONL表。
HTML先播放一遍，锁定首遍复述及本人评分后才允许重听，记录额外整段播放次数，再本地下载记录。
工具不上传数据。已用静音无头浏览器和隔离的单元夹具验证交互；自动化记录不属于真人数据。
语速可以被察觉，匿名文件名也不等于严格双盲。

只把 `public/` 发给参与者，`private/answer-key.json` 由组织者保留。
实际人数现在是0，准确率和清晰度均为null。建议先组织小规模预实验并如实报告实际人数、群体与条件。
普通同学的结果不能表述为真实视障用户验证。电脑听测和Pi实机回放分别注明设备。

收到真实记录后：

```sh
python -B experiments/final_tts_20261213/score.py returned/P01.jsonl returned/P02.jsonl --key output/final-tts-20261213/listening/private/answer-key.json --prepare-coding output/coding-new.jsonl --output output/listening-pending.json
```

核对员根据逐字复述填写 `slot_correct` 布尔列表、必要的 `order_correct` 与 `extra_items`。
号码按3/4/4三个组，清单按项目，时间按完整时刻，步骤按动作和顺序核对；不要把参与者复述改成标准答案。
`clarity_1_to_5` 保留参与者原评分。没有核对完时准确率仍为null。

```sh
python -B experiments/final_tts_20261213/score.py returned/P01.jsonl returned/P02.jsonl --key output/final-tts-20261213/listening/private/answer-key.json --coding output/coding-new.jsonl --output output/listening-scored.json
```

脚本拒绝混批次、音频哈希不符、同一人重复听同题、表单顺序不符和非法评分；保留响应文件SHA-256。
主结果为先按参与者、条件平均再汇总的槽位召回，另外报告完整案例正确率、清晰度和额外重放次数。
不根据复述准确率推算主观评分。主实验重读次数是整条音频的额外重放，局部重读功能实验另报。

## 运行与回传

API示例：

```python
whole = engine.synthesize_task("预约取件时间是09:05，请记住。",
    task_type="time", policy="keyword", session_id="S01", turn_id="T01")
piece = engine.repeat_units(session_id="S01", source_turn_id="T01",
    unit_ids=["time-1"], turn_id="T02")
```

复用原Pi原生运行包与中文模型，不重新安装旧环境：

```sh
sh scripts/check_keyword_tts_pi.sh output/pi-keyword-01
```

默认每类3次同文冷/热对照，四类共24份；另4份局部重读，以及同一清单文本原预算方案的6份冷/热，共34份WAV。
回传 `output/pi-keyword-01.tar.gz`，失败也保留日志。快速检查可设 `TTS_TRIALS=1`，生成14份。
这是文件生成脚本，不自动播放或测试麦克风。实际扬声器听感、主控轮次有效性与A岗非阻塞调度需要单独联调。
沿用A岗已验证的停止控制绕过阻塞合成队列，不要求重复跑旧版本安装步骤。

重新生成全部实验时使用新空目录：

```sh
python -B experiments/final_tts_20261213/build_cases.py --output output/final-protocol-new
python3 -B experiments/final_tts_20261213/evaluate.py --cases output/final-protocol-new/test.jsonl --frozen output/final-protocol-new/frozen.json --executable /absolute/path/piper --model /absolute/path/zh_CN-huayan-medium.onnx --output output/final-evaluation-new
python -B experiments/final_tts_20261213/listening.py --cases output/final-protocol-new/test.jsonl --results output/final-evaluation-new/results.json --output output/final-listening-new
```

审计本次完整本地结果：

```sh
python -B experiments/final_tts_20261213/audit.py --root output/final-tts-20261213 --require-all-audio
python -B experiments/results/tts_pi_return_20261212/audit.py
```

Git中保存全部逐例机器记录、冻结文件、听测状态和预先按每类第一条规则选取的代表音频。
完整原始音频与匿名听测包保存在本地交付包，避免将所有音频和私有映射放进Git。
