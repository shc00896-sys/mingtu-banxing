# D 岗问答与多轮对话

在仓库根目录用 Python 3.10 或更新版本运行。不需要额外安装 Python 包。

```sh
python -B -m dialogue dialogue/demo.jsonl
python -B -m dialogue dialogue/integration_demo.jsonl
python -B -m unittest discover -s tests -v
python -B -m dialogue.evaluate
python -B -m dialogue.evaluate --cases data/faq/challenge.csv
python -B -m dialogue.evaluate --cases data/faq/home_evaluation.csv
```

也可以运行 `python -B -m dialogue`，从标准输入逐行传入 UTF-8 JSON。每行包含 `session_id` 和 `text`，可另带 `turn_id` 和 `perception`。程序逐行输出 JSON，保留输入字段并追加处理结果。

## 主控接口

```python
from dialogue import DialogueEngine

engine = DialogueEngine(speaker_names={"demo-speaker": "小林"})
result = engine.handle_turn(
    "demo", "帮我建个出门清单",
    perception={
        "emotion": "anxious",
        "emotion_confidence": 0.94,
        "speaker": "demo-speaker",
        "speaker_confidence": 0.91,
    },
)
```

主控启动时创建一个 `DialogueEngine`，按顺序传入每轮 ASR 文本。空转写传空字符串。会话状态保存在当前进程内，同一个任务使用同一个 `session_id`。

| 输出字段 | 含义 |
| --- | --- |
| `route` | `faq`、`task`、`playback`，空转写时为 `null` |
| `status` | `ok` 或 `clarify` |
| `reply_text` | 非空时交给 E 合成并由 A 播放，包含澄清提示 |
| `action` | `repeat`、`set_rate`、`stop` 或 `null` |
| `repeat_text` | `repeat` 时为上一条有效回复，由 A 按当前语速重播或重新合成 |
| `speech_rate` | `normal` 或 `slow`，由 A、E 映射到实际播报参数 |
| `checklist` | 当前物品列表，空列表代表已创建，`null` 代表当前没有打开的清单 |
| `faq` / `faq_score` | 来源信息与检索余弦分数。未命中时来源为 `null` |
| `reply_style` | `neutral` 或 `gentle`。重读时沿用被重读文本的风格标记 |
| `speaker_status` | `registered` 或 `unknown` |

说“慢一点，再读一遍”时，输出 `action=repeat` 和 `speech_rate=slow`。澄清提示之后仍可重读最近一次有效回复。

新增 `handle_request(request)` 可直接接收主控的字典：必填 `session_id`，识别成功时必填字符串 `text`，建议提供字符串 `turn_id`。B 的处理状态可放在 `asr_status` 或输入 `status` 中（同时提供时必须一致）。支持 `ok`、`empty`、`no_speech`、`timeout`、`error`、`cancelled`，默认 `ok`。非成功状态只返回提示，不执行可能残留的识别文字，也不覆盖上一条有效回复。输出的 `status` 是 D 的处理结果，B 的原状态另存为 `asr_status`。`dialogue_ms` 只度量本轮 D 处理耗时，不含模型加载、ASR、TTS、实际播放或端到端延迟。命令行入口同样使用此适配器。

```python
result = engine.handle_request({
    "turn_id": "turn-001", "session_id": "user-1",
    "text": "把水杯也加上", "status": "ok",
    "perception": {"emotion": "neutral", "emotion_confidence": 0.95},
})
```

清单还支持“删除水杯”“把水杯从清单里删除”。一次操作一个物品，含糊指代、多个选择、否定修改及串联操作返回澄清，不改动原清单。新用户会话应使用新的 `session_id`；A 确认会话结束后可调用 `engine.reset_session(session_id)` 释放该会话。状态不写磁盘，重启进程会清空。

## C 岗感知字段

主控可把 C 的本轮结果作为 `perception` 传给 D。情绪支持 `anxious`、`fear`、`fearful`、`sad`、`angry`、`frustrated`，也支持相应的中文标签。达到阈值时，问答和清单回复使用温和措辞和本轮慢速，既有任务状态和用户设定的会话语速继续有效。识别到的身份须存在本地 `speaker_names` 配置里，并达到说话人阈值，才使用登记称呼。

情绪和说话人默认阈值分别为 0.75 和 0.85。它们是文本联调用的暂定值，可通过 `emotion_threshold` 与 `speaker_threshold` 配置，实机接入时需和 C 对齐标签与分数。未知情绪或无有效分数时使用中性措辞。未知说话人或无有效分数时省略称呼。`perception=None` 可用于超时或缺失结果。

没有显式语速设置时，普通重读保留上一条有效回复的语速，包括情绪触发的本轮慢速；用户说“正常语速”或“慢一点”后，以该会话的显式设置控制重读。当前温和策略是温和措辞加慢速参数，未验证真实人群体验。

[文本样例](demo.jsonl)包含 12 轮，覆盖清单、重读、FAQ、未命中、空转写和同一句话的中性与温和回复对照。样例中的感知结果是预设数据。

## 知识库与检索实验

[FAQ 数据](../data/faq/QA.csv)有 36 条，包含原基线的 12 条出行、18 条居家数字设备辅助功能，以及新增的 6 条居家整理问答。每条含来源、URL、适用范围和核对日期；原基线与本次核对范围见[来源说明](../data/faq/SOURCES.md)。`required_terms` 按分号分组，每组至少匹配一个竖线分隔的词。`excluded_terms` 里的词命中任意一项即可排除该条目。

两组实验使用同一份 FAQ、范围规则及阈值。词典版用[领域词典](../data/faq/domain_terms.csv)将同义叫法归一化，再计算 TF-IDF 余弦相似度。特征包括中文单字和双字组合，以及完整的英文词。本次先按范围规则筛选候选，再在候选问句词汇的并集上构造查询向量，避免新居家词汇对铁路问句的相似度产生无关惩罚。语料 IDF 仍由完整知识库计算，因此扩库后仍需复跑。接受答案的最低相似度是 0.27，第一名至少比第二名高 0.035。Top-1 统计成功返回预期条目的问句数，澄清或答错都算未命中。

| 样本 | 基础 TF-IDF Top-1 | 加词典 Top-1 | 库外拒答 |
| --- | ---: | ---: | ---: |
| [常规改写集](../data/faq/evaluation.csv) | 30/30 | 30/30 | 两组均为 12/12 |
| [补充挑战集](../data/faq/challenge.csv) | 16/16 | 16/16 | 两组均为 10/10 |
| [居家改写集](../data/faq/home_evaluation.csv) | 12/12 | 12/12 | 两组均为 8/8 |

上述是当前候选词汇处理版本的复跑结果；与 PR #1 的原检索版本不同，当前三组样本没有测出加词典的额外收益。这些人工文本与索引问句分开存放，开发期间用于检查和调整检索，不能当作独立盲测或真实用户准确率。最低分数和范围词规则也尚未用真实 ASR 校准。

评估加 `--output <路径>` 可保存逐条预测、分数、输入 SHA-256、实现 SHA-256 和运行环境。提交的[验证记录](../experiments/results/dialogue_20261130/README.md)还包含 17 项自动测试、原 12 轮样例和新增 18 轮联调样例。这里所有感知字段均为预设数据，树莓派与真实音频仍待 A/B/C/E 联调。
