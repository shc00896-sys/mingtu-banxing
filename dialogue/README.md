# D 岗问答与多轮对话

在仓库根目录用 Python 3.10 或更新版本运行。不需要额外安装 Python 包。

```sh
python -B -m dialogue dialogue/demo.jsonl
python -B -m unittest discover -s tests -v
python -B -m dialogue.evaluate
python -B -m dialogue.evaluate --cases data/faq/challenge.csv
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

## C 岗感知字段

主控可把 C 的本轮结果作为 `perception` 传给 D。情绪支持 `anxious`、`fear`、`fearful`、`sad`、`angry`、`frustrated`，也支持相应的中文标签。达到阈值时，问答和清单回复使用温和措辞和本轮慢速，既有任务状态和用户设定的会话语速继续有效。识别到的身份须存在本地 `speaker_names` 配置里，并达到说话人阈值，才使用登记称呼。

情绪和说话人默认阈值分别为 0.75 和 0.85。它们是文本联调用的暂定值，可通过 `emotion_threshold` 与 `speaker_threshold` 配置，实机接入时需和 C 对齐标签与分数。未知情绪或无有效分数时使用中性措辞。未知说话人或无有效分数时省略称呼。`perception=None` 可用于超时或缺失结果。

[文本样例](demo.jsonl)包含 12 轮，覆盖清单、重读、FAQ、未命中、空转写和同一句话的中性与温和回复对照。样例中的感知结果是预设数据。

## 语音预演口令

先说「火车站有轮椅吗」检验 FAQ，然后在同一会话依次说「创建出门清单」「把水杯加到清单里」「清单里有什么」「请用慢速再说一次」。最后一轮应返回 `action=repeat`、`speech_rate=slow` 和 `repeat_text=清单里有水杯。`。也可以分两轮说「放慢语速」和「请再说一次」。

12 月 2 日在 Windows 上用 B 的 `22e4e48` 和 E 的 `0fda7bd` 离线复跑组长提供的五条录音。第 3 轮使用补录，其余四轮沿用原文件。默认 attention 的原始转写和五轮任务结果均符合预期。正常与慢速两段「清单里有水杯。」的 WAV 分别为 2.255 秒和 2.805 秒。板端实时采集、真实 C 输入及扬声器播放仍待联调。

## 知识库与检索实验

[FAQ 数据](../data/faq/QA.csv)有 30 条，覆盖 12 条出行和 18 条居家数字设备辅助功能。每条含来源、URL、适用范围和核对日期。`required_terms` 按分号分组，每组至少匹配一个竖线分隔的词。`excluded_terms` 里的词命中任意一项即可排除该条目。

两组实验使用同一份 FAQ、范围规则及阈值。词典版用[领域词典](../data/faq/domain_terms.csv)将同义叫法归一化，再计算 TF-IDF 余弦相似度。特征包括中文单字和双字组合，以及完整的英文词。接受答案的最低相似度是 0.27，第一名至少比第二名高 0.035。Top-1 统计成功返回预期条目的问句数，澄清或答错都算未命中。

| 样本 | 基础 TF-IDF Top-1 | 加词典 Top-1 | 库外拒答 |
| --- | ---: | ---: | ---: |
| [常规改写集](../data/faq/evaluation.csv) | 30/30 | 30/30 | 两组均为 12/12 |
| [补充挑战集](../data/faq/challenge.csv) | 13/16 | 16/16 | 两组均为 10/10 |

补充挑战集里，词典补回了“失物招领”“停用 TalkBack”和英文“Narrator”三种表述。这些人工文本与索引问句分开存放，开发期间用于检查和调整检索。报告中的数字只反映当前样本，实机效果需要用独立采集的语音转写再测。
