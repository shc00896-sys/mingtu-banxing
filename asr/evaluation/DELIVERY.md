# B 岗电脑端交付 · 2026 年 12 月 1 日

B 岗负责唤醒、端点检测和命令转写。D 岗依赖取自 [PR #1 的 a650dd3](https://github.com/shc00896-sys/mingtu-banxing/tree/a650dd30f5447d862228feaa97ad4293b2ac133b)，该模块在独立目录加载。与 11 月 30 日采用 PR #3 的结果分别归档。[项目实施规划](../../docs/plans/2026-11-30-mingtu-banxing.md)要求在 12 月 4 日前完成文件基线，8 日前接入音频流，12 日前在安静和室内噪声下比较至少 30 条固定指令及其人工转写。

## 唤醒模型怎样工作

主控创建一次 `WakeAsrAdapter(load_config(...), out_dir, session=...)`，输入 16 kHz 单声道 PCM16 小端数据，每帧 320 个采样，末帧可短。训练配置为 `asr/wake_config_trained.json`。原整句匹配配自适应底噪为 `wake_config_adaptive.json`，固定底噪为 `wake_config.json`。模型和判别头常驻，重新开流时重估底噪，事件编号继续递增。

WeNet 权重冻结。唤醒段只经过一次编码器。整句贪心结果为“小途小途”或“小图小图”时唤醒。其余候选提取七个特征：四种同音目标写法中的最佳 CTC 序列得分、与贪心文本的得分差、前后半段各自对“小”与“途／图”的峰值、转写长度与四字的差。逻辑回归采用训练集标准化、L2 正则、C=1 和类别平衡。301 个训练候选含 44 个正例。阈值取高于验证集 76 个负候选最高分的下一个浮点数，下限 0.5，冻结值 **0.9162448110116052**。权重及训练、验证特征哈希见 [模型文件](../models/xiaotu_wake.json)。

训练与验证分别使用 Huihui 的 80、24 段源语音，语速和源音频分开。跨音色测试使用 Yaoyao 的 75 段源语音。各集合的源 PCM 哈希无交集；同一源的不同扰动相互相关。训练包含近音词、句中提及、常规指令、不同噪声与纯噪声。源句、语速、扰动和随机种子由 [prepare.py](wake_training/prepare.py) 生成。本机从 179 段源语音重新合成、提取、拟合，得到与冻结权重完全相同的 SHA-256。独立真人十条仅用于评估。[音源核验](results/delivery_20261201/source_isolation.json) · [复建哈希](results/delivery_20261201/provenance.json)

| 同一输入 | 原整句匹配＋自适应 | 加入冻结判别头 |
|---|---:|---:|
| 20 个合成场景通过 | 18/20 | 20/20 |
| 20 个场景中预期唤醒事件 | 11/13 | 13/13 |
| 56 条历史流，命中／误触发 | 4/8，0/48 | 5/8，0/48 |
| 387 条跨音色流，命中／误触发 | 3/30，0/357 | 9/30，1/357 |
| 一名真人、笔记本麦克风，命中／句中提及误触发 | 0/4，0/6 | 4/4，0/6 |

20 个场景的固定底噪基线为 17/20。训练方案恢复两个白噪声漏唤醒；跨音色仍漏 21/30，并将一条 10 dB 白噪声下的“不用小途小途”误唤醒。真人“请说小途小途”的得分是 **0.91408794**，与阈值仅差 **0.00215687**。453 条历史与真人输入的两种判决逐条和独立实验一致，有候选分数的真人条目分差均为零。本批数据不足以估计人群命中率或长期每小时误触发次数。[逐流复核](results/delivery_20261201/wake_parity.json) · [20 场景](results/delivery_20261201/wake_trained.json)

## B → D 接口及逐轮结果

B 的 `dialogue_bridge.deliver` 将成功事件交给正式 D 的 `handle_turn(session_id, text, perception=...)`，沿用同一会话的清单、上次回复与语速。空录音、超时及错误在 B 侧返回 skipped。超时保存残句供诊断，执行字段为空。20 场景覆盖无唤醒、连续两轮、唤醒后无指令、长录音及恢复。训练配置下 13/13 个产出的轮次录音与输入切片逐字节相同，超时残句执行 0 次。C 可读性由 B 按格式和采样检查，全组实机联调另行验收。

正式演示 7 轮依次是导盲犬问答、建单、加水杯、改雨伞、查询、慢速重读和结束。输入正确文本，7/7 符合预先登记的目标。安静 Huihui 合成音经过真实 WeNet 解码后，attention 在建单处识别为“当我准备明天去图收管的出门清单”；随后“把水杯也加上”“把水杯换成雨伞”“清单里有什么”都转写正确，却遇到空会话。只在诊断对照中修正建单，后三轮恢复。完整语音驱动演示在两种声学条件、六套配置下均未走通。[安静逐轮记录](results/delivery_20261201/quiet_turns.jsonl.gz) · [噪声逐轮记录](results/delivery_20261201/noise_turns.jsonl.gz)

每条记录保留真实候选、原文、选中转写、D 输出及前后状态。评分阶段分别重放正确文本路径、当前 ASR 状态加正确文本、正确历史状态加当前 ASR。由此识别正确文本本身的 D 差异、历史状态传播、本轮转写改变执行及转写有错但任务输出相同。

## 领域识别与消融

比较课程 attention、CTC 贪心、CTC 前缀搜索（beam=10）及基于同一 N-best 的领域、上下文、两者联合重排。领域词来自正式 D 的 FAQ 必需词和别名。[实际词表](results/delivery_20261201/domain_terms.txt) 上下文词来自当轮之前已经加入清单的物品。三组使用相同的声学分差上限 3.0、最多两字编辑、否定和问句保护。补选文本的每个改字须同音且被新增的词项覆盖，D 在会话副本上接受候选；原首选已被 D 接受或候选导致不同任务结果时保留原首选。上下文消融关闭的是状态词项，安全探测在各组都使用真实的轮前状态。

推理入口只收音频清单、D 版本和运行参数。六组各有独立会话。写完预测才加载参考文本及目标标签，逐条核验 WAV 哈希。历史 34 轮已在旧实验使用，本轮作为回归集。正式 D 对正确文本的任务目标符合 **29/34**，与历史目标的全部输出字段严格一致 **28/34**。

| 34 轮，6 个会话 | CER | 领域关键词命中 | 任务目标符合 | 完整会话 | 错误执行 |
|---|---:|---:|---:|---:|---:|
| attention | 44/267 | 11/14 | 7/34 | 0/6 | 0 |
| CTC 贪心 | 42/267 | 11/14 | 8/34 | 0/6 | 2 |
| CTC 前缀 | 42/267 | 11/14 | 8/34 | 0/6 | 2 |
| 仅领域／仅上下文／联合，各自 | 42/267 | 11/14 | 8/34 | 0/6 | 2 |

CTC 把“水壶”听成“水湖”，把“帽子”听成“冒者”，正式 D 均执行了错误的添加。三种重排相对前缀首选，纠正与引入的错字和任务错误次数均为 0。现阶段保留 attention 命令默认值，重排作为显式实验。Windows 2 线程的 34 轮前缀与联合方案中位延迟约 32 和 33 ms；详见同批 p95 和选择开销。所有延迟按单机文件推理统计，重排复用前缀候选，首次词音查询会增加开销。[六套方案汇总](results/delivery_20261201/holdout_summary.json) · [逐轮识别和归因](results/delivery_20261201/holdout_turns.jsonl.gz)

30 条独立指令加 7 轮正式任务各在两种条件下评测一次。attention 在安静合成音上 CER 为 37/356，在加确定性白噪声的合成音上为 250/356。后者模拟 10 dB，真实室内背景需另录。CER 以去标点、空白的参考文本累计；关键词统计每轮参考中出现的不同领域词。30 个独立句评估 CER、词和与正确文本输入的 D 一致性，7 轮正式任务另有独立的任务预期。完整会话须所有已规划目标都通过；跳过目标轮会使会话无法通过。误执行计入相同轮前状态下，ASR 触发修改清单或播报动作，且输出偏离正确文本的情形。[安静汇总](results/delivery_20261201/quiet_summary.json) · [噪声汇总](results/delivery_20261201/noise_summary.json)

## 复跑及真人采集

从仓库根目录使用 ASR 的 Python 环境。D 另行检出，主控可直接传入同一个已加载的适配器实例。Windows 合成复验要求安装对应中文系统音色。

```powershell
git clone --no-checkout --filter=blob:none https://github.com/shc00896-sys/mingtu-banxing.git ../mingtu-D
git -C ../mingtu-D fetch origin refs/pull/1/head
git -C ../mingtu-D sparse-checkout set dialogue data/faq
git -C ../mingtu-D checkout --detach a650dd30f5447d862228feaa97ad4293b2ac133b
$d = (Resolve-Path ../mingtu-D).Path
$o = Join-Path $env:TEMP 'mingtu-b-eval'
python -m pip install -r asr/requirements.txt -r asr/evaluation/requirements-collector.txt
python -B -m asr.evaluation.check_endpoint_config
python -B -m asr.evaluation.check_rerank --dialogue-root $d
python -B -m asr.evaluation.build_wake_replay --out "$o/input"
foreach ($c in 'wake_config','wake_config_adaptive','wake_config_trained') {
  python -B -m asr.evaluation.run_wake_replay --config "asr/$c.json" --manifest "$o/input/manifest.json" --dialogue-root $d --out "$o/$c"
}
python -B -m asr.evaluation.replay_holdout --dialogue-root $d --out "$o/34"
python -B -m asr.evaluation.replay_collection --dialogue-root $d --out "$o/synthetic"
python -B -m asr.evaluation.collect --dialogue-root $d --out "$o/human"
```

真人录音用长期保留的本地目录替换最后一行的临时目录。输入匿名说话人代号和 dev/test 分组；同一人在两个环境使用相同代号和分组。选 quiet 或 noise，各含 30 条独立句和 7 轮对话。保持麦克风距离和正常说话音量。每条点“录音”，念完再点一次，试听并核对实际念词，读错可重录。点“保留并下一条”或“跳过”。重开后用同目录、代号、环境续录。最后封存，程序自动输出 manifest、WAV 哈希、六方案逐轮结果和汇总。测试批在首次打开时锁定模型、主要程序、解码配置及 D 词表指纹。开发说话人和冻结测试说话人分开；环境标签以录制现场为准。现有十条唤醒录音继续单独封存。模拟回放已验证窗口创建、保存、重录、续录、跳过、篡改拒绝、冻结和自动评测；本轮未新开麦克风或人工验听。

## 复现训练与上板

快速复拟合可在独立环境安装 `asr/evaluation/wake_training/requirements-fit.txt` 后运行以下命令。输入是随仓库提供的合成训练、验证特征，输出写入临时目录。

```powershell
python asr/evaluation/wake_training/fit.py --out "$env:TEMP/xiaotu-refit.json"
```

从源音重建时，复制 `wake_training` 到仓库外的工作目录，先将仓库根加入 `PYTHONPATH`。在工作副本内依次运行 `python prepare.py`、Windows PowerShell 的 `.\synthesize.ps1`、`python check_sources.py`、`python extract.py train`、`python extract.py validation`、`python fit.py --out refit.json`。特征提取使用 ASR 环境，拟合使用固定版本的训练环境。原始独立实验目录和本地真人文件仍可用 `python -m asr.evaluation.verify_wake_delivery <独立实验目录> <十条真人录音目录> <本地输出.json>` 逐条检验。

WeNet 检查点 58,473,184 字节，判别头 986 字节；另需仓库课程模型的训练配置、CMVN、字表及匹配版本的 WeNet 源码。Windows x64 进程峰值工作集约 343 MiB，两线程。本机核验了 PyPI 为 Python 3.12 发布的 torch 和 torchaudio 2.11.0 的 manylinux_2_28_aarch64 轮子。板上先核对 64 位系统、Python ABI、glibc、剩余内存和音频设备，再安装匹配的包。将上面生成的阳性流复制到板上，运行 `python -B -m asr.evaluation.check_runtime n01_wake_faq.wav --out pi-runtime.json`，记录实际内存和冷启动；再经 A 的真实音频帧测麦克风、误触发、端到端延迟与长时间运行。板端不需要 Windows TTS、录音 GUI 或 scikit-learn。[PC 预检](results/delivery_20261201/runtime.json) · [ARM 发行文件](results/delivery_20261201/arm_wheels.json)

12 月 2 日起，树莓派由组长统一执行。离线安装、固定回放、四轮真麦验收、分阶段 30 条和私下回传按[组长与 APP 手册](../pi/LEADER.md)操作。

组长返回的四轮手机录音已完成电脑端冻结双方案回放，两套均命中直接呼叫 2/2、句内提及误唤醒 0/2，第 4 轮原始转写为“创建出门清单”。12 月 3 日，实体 Pi 4 的 32 位进程也通过了四项固定合成回放，待补现场真麦与主控响应时延。[手机真人实验](results/field_20261202/README.md) · [Pi 4 实测表](results/pi4_armhf_20261203/README.md) · [armhf 实机步骤](../pi/ARMHF.md)。
