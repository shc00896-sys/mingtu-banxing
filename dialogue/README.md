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

## 清单选择性确认

由 A 显式启用 `DialogueEngine(confirmation_policy="selective")`。既有入口默认使用 `direct`，可按原口令复跑。对比策略 `always` 对每个可提交的清单写入都追问。

```sh
python -B -m dialogue --confirmation-policy selective dialogue/confirmation_demo.jsonl
python -B -m dialogue.evaluate_confirmation --output confirmation-results.json
```

### 技术要点

1. 用现有的正则意图规则提取操作和物品。在不可变的清单快照上生成候选变更，比较实际操作和变更后的清单。多种说法如果产生同一变更，只保留一个方案。
2. 用规则决定是否追问。替换、结束清单、候选之间发生语义冲突、以及只有备选能解析时，都先暂存。只有一个方案时接受「确认」或「取消」，两个方案时接受「第一项」「第二项」或「取消」。没有可信方案时请用户重说。识别为疑问或否定的清单指令不给备选写入机会。
3. 用 `session_id` 隔离待确认动作。确认仅作用于同一会话的下一条输入，提交前核对快照和确认候选。取消、失败包或新指令会结束上一次确认。同一会话最近 16 个带非空字符串 `turn_id` 的请求复用第一次结果。
4. 现有 FAQ、清单查询和播报动作继续使用原接口。D 仍使用 Python 3.10+ 标准库，算法不依赖外部模型。

### 采用技术与创新点

![D 岗采用技术与创新点](figures/confirmation-technology.png)

答辩时可以这样介绍。我们先用正则把转写解析成操作和物品，再在同一清单快照上试算各候选会产生什么结果。**创新点是把清单变更的风险用于确认决策**。普通、无分歧的写入直接执行。候选有分歧、只有备选有效，或涉及替换、结束时，先暂存动作，等用户明确确认或选择后再写入。

候选转写沿用 ASR 的输出。D 负责候选效果比较、会话内暂存和确认提交，采用 Python 标准库实现。[ASR 多候选与对话状态](https://www.isca-archive.org/interspeech_2008/williams08_interspeech.html) · [语音对话的异常澄清](https://www.isca-archive.org/interspeech_2005/krum05_interspeech.html)

### D 岗技术流程图

![D 岗清单选择性确认流程](figures/confirmation-flow.png)

流程图中的高影响操作指替换物品和结束清单。暂存方案只用于同一会话的下一次确认。

<details>
<summary>可编辑流程图</summary>

```mermaid
flowchart TD
    A["输入首选转写、可选候选与会话 ID"] --> B{"识别成功且文本非空？"}
    B -->|否| X["清除待确认动作，跳过或提示重说"]
    B -->|是| C{"是否在回答待确认问题？"}
    C -->|是| H{"选择明确且清单快照一致？"}
    H -->|否或取消| Y["清除待确认动作"]
    H -->|是| I["提交变更并返回更新后的清单"]
    C -->|无或新指令| D["在同一清单快照上试算候选"]
    D --> E{"是否有可提交的清单方案？"}
    E -->|否| F["正常处理问答、查询、重读或澄清"]
    E -->|是| G{"候选冲突、仅备选有效，或高影响操作？"}
    G -->|否| I
    G -->|是| J["暂存方案，提出针对性确认问题"]
    J -->|收到下一轮| A
```

</details>

### 主控传参

```python
engine = DialogueEngine(confirmation_policy="selective")
result = engine.handle_request({
    "session_id": "demo", "turn_id": "02", "status": "ok",
    "text": "添加水湖", "candidates": [{"text": "添加水壶"}],
})
```

`candidates` 可省略，也接受字符串数组。D 最多检查前三项，使用其文字和相对于同一快照的执行效果。声学分数不参与本策略。主控要按会话串行交付，保留唯一 `turn_id`，并把超时或空录音通过 `status` 一起送到 D，以清空待确认动作。识别失败返回 `status=skipped`，不执行残句。`status=clarify` 且带 `confirmation` 时，按现有接口播报 `reply_text`。确认结果仍通过现有 `checklist`、`reply_text` 字段交付。树莓派实时流接入和默认解码传送候选仍待实机验证。

### 当前对照结果

同一份 [20 个标注转写案例](../data/dialogue/confirmation_cases.jsonl) 依次跑三种策略。每个案例从相同清单开始，确认回合按标注选项脚本回放。表中的确认轮只计候选追问引出的额外回合。重复添加、查询和明确拒绝以预期清单是否保持为准。

| 策略 | 最终清单符合预期 | 错误写入 | 额外确认轮 |
| --- | ---: | ---: | ---: |
| 直接执行 | 12/20 | 7 | 0 |
| 每次修改都确认 | 18/20 | 0 | 15 |
| 选择性确认 | 18/20 | 1 | 7 |

![同一批 20 个标注转写案例的三种清单执行策略对照](figures/confirmation-comparison.png)

选择性确认较直接执行多得到 **6 个正确案例**，少发生 **6 次错误写入**。和每次都确认同为 **18/20**，额外确认从 **15 轮降到 7 轮**，同时多出 **1 次错误写入**。答辩 PPT 可直接使用技术与创新图、流程图和对照图，三张均为 16:9 PNG。[逐例评估结果](../data/dialogue/confirmation_results.json)

选择性确认剩余的一次误写是「添加帽子」只有「添加冒者」这一条转写，形式上仍是一条合法的添加指令。以上是开发阶段的转写回放，包含口语误识别案例与人工构造的候选情形。实际效果还需用独立真人录音验证。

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
