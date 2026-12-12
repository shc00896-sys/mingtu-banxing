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

## 12 月 12 日改进：风险联合决策与物品追问

NAACL Findings 2025 的 *Clarify When Necessary* 用候选意图的不确定性估计追问价值。本模块借鉴在候选意图分歧时澄清的思路，把判断落在清单写入效果、操作影响和物品词表覆盖上。当前决策使用可复查的规则，沿用 ASR 给出的转写和候选。[论文原文](https://aclanthology.org/2025.findings-naacl.306/)

- **单候选物品存疑。** 启用 `risk` 后，新增物品词表覆盖以外的物品时先回读。用户可以确认原物品、直接补一个常用物品名，或者取消。例中「添加冒者」先询问，用户说「帽子」后才写入。
- **多个候选只在物品上有分歧。** 超过两个候选都表示添加物品时，只追问物品名。接受明确的候选物品或常用物品，复核清单快照。有取消、超时、疑问或确认候选冲突时，按会话清除待确认动作。
- **兼容原入口。** A 可为本轮联调显式创建 `DialogueEngine(confirmation_policy="risk")`。原策略和缺省行为仍可按原命令使用。新追问保留 `status=clarify` 和 `reply_text`，在 `confirmation.mode` 为 `item` 时表示希望用户只说物品名。A 继续用同一 `session_id` 交付下一轮，并传递识别失败状态。

```sh
python -B -m dialogue --confirmation-policy risk dialogue/risk_demo.jsonl
python -B -m dialogue.evaluate_confirmation --cases data/dialogue/risk_cases.jsonl --policies direct always selective risk_no_slot risk --output risk-results.json
python -B -m dialogue.evaluate_confirmation --cases data/dialogue/risk_regression_cases.jsonl --policies direct always selective risk_no_slot risk
```

### 新旧处理路径

```mermaid
flowchart TD
    A["接收转写和候选，在清单快照上试算"] --> B{"只有一个物品候选且超出常用词表？"}
    B -->|是| C["回读物品，请用户确认或只补物品名"]
    B -->|否| D{"多个候选都在添加物品？"}
    D -->|超过两个| E["只追问物品名"]
    D -->|其他| F["沿用原选择性确认"]
    C --> G["核对下一轮回答和快照"]
    E --> G
    G -->|明确| H["提交物品变更"]
    G -->|取消、疑问或识别失败| I["清除待确认动作"]
```

原选择性确认会直接执行无候选分歧的合法添加，超过两个写入方案时要求用户重说。新版在这两处加入物品回读或物品级追问。

### 新增转写案例和消融

对同一批 [18 个新增案例](../data/dialogue/risk_cases.jsonl) 使用相同的初始清单、首选转写、候选和预期状态。确认回复按策略提示由脚本回放。`risk_no_slot` 保留风险规则，将物品级追问换回原确认或重说方式。

| 策略 | 最终清单正确 | 错误写入 | 额外确认 | 标注纠错案例恢复 |
| --- | ---: | ---: | ---: | ---: |
| 直接执行 | 9/18 | 8 | 0 | 0/4 |
| 每次都确认 | 14/18 | 0 | 12 | 0/4 |
| 原选择性确认 | 13/18 | 3 | 5 | 0/4 |
| 风险规则去掉物品级追问 | 14/18 | 1 | 8 | 0/4 |
| 风险规则与物品级追问 | 17/18 | 1 | 10 | 3/4 |

![D 岗风险联合决策和物品级追问的对照结果](figures/risk-comparison.png)

[新增案例逐例结果](../data/dialogue/risk_results.json) · [组长提出的两条失败用例及标注](../data/dialogue/risk_regression_cases.jsonl) · [两条用例的回归结果](../data/dialogue/risk_regression_results.json)

「帽子」和「帽套」两条指定的纯文本用例均在不误写的情况下恢复。新增案例中还有一条常用物品误写，单条「水壶」转写本身符合规则，缺少能区分「水杯」的证据。表中数据来自转写回放。

### 设备证据与联调

树莓派 4B 在 `df4c8cb` 上启用 `risk`，原九轮脚本 9/9 通过，并通过两条纠错场景的纯文本对照。两条真人物品回答各录一次。B 岗 P3 将第一条正确转写为「帽子」，D 成功写入。第二条「帽套」被转写成「冒套」，D 当时转入 FAQ，清单保持为空。两条场景的会话连续性、查询和慢速复播均符合当时的清单状态。首轮候选由脚本注入，这次验收只使用麦克风采集物品回答。

### 物品级追问的同音纠错

- 多候选添加触发物品追问后，优先按现有规则接受明确物品名。若首选转写未命中，D 只在本轮暂存的物品里查找恰好一个字不同的同音匹配，首批词对为同声同调的「帽／冒」。词对在 D 的规则中维护，板端仍可直接使用 Python 标准库。
- 唯一匹配且备选转写无冲突时，D 返回 `confirmation.reason=item_homophone` 和确认播报。例如听到「冒套」时，D 问「你说的是帽套吗？是帽子的帽。请说确认或取消。」A 用原来的 `session_id` 把下一轮交给 D，只有明确确认才提交。取消、疑问、冲突或识别失败都不会提交这项改动。
- B 岗现有对接层会把整轮请求交给 D，原始转写继续放在 `text`，有真实备选时沿用可选字段 `candidates`。本次 P3 日志只记录了首选。接口验证使用了 [B 岗对接层](https://github.com/shc00896-sys/mingtu-banxing/blob/feat/asr/asr/dialogue_bridge.py)。

本次交付用树莓派日志中的原始转写「冒套」回放故障。D 先追问且保持空清单，在收到脚本补入的「确认」后写入「帽套」，查询和慢速复播文本均正确。原九轮 D 输出与板端日志一致，32 项自动测试通过。新增确认轮的验证范围为本地转写回放，板端真人确认和耳机播报未纳入本次交付验收。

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
