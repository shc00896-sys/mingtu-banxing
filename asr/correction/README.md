# B 岗 · 清单纠错候选

**接入位置**　在 B 生成命令轮之后、A 送给 D 之前。先预览，明确开启才传候选。主控原路径不导入这里的代码，开关默认关闭。此目录不加载模型，不管理麦克风，也不写清单。

## 电脑预览

仓库根目录运行，Python 3.10+，仅用标准库。下列示例不调用实际业务。

~~~sh
python -I -B -S -X utf8 asr/correction/preview.py --text "添加水北" --offer
python -I -B -S -X utf8 asr/correction/preview.py --text "把水湖换成纸巾" --item 水壶 --mode FULL --offer
python -I -B -S -X utf8 asr/correction/preview.py --text "把水湖换成纸巾" --item 水壶 --mode NOCTX --offer
~~~

第一条保留“添加水北”，备选有“添加水杯”。第二条在清单中已有水壶时，离线首选为“把水壶换成纸巾”。第三条屏蔽清单，首选保留“水湖”。两条的请求 text 都保留原文。去掉 --offer 就只预览单文本请求。--item 可重复，默认 [] 表示已建空清单，--items null 表示尚无清单，--pending 表示正在等用户回答。

## A 如何接入

以下示例适用于已有的、供联调用的 D 会话。A 绑定 session_id 和 turn_id，并持有该会话上一轮确认后的只读快照。拿不到可信快照时关掉提议。开关仅是本示例的参数，不会被部署入口自动读取。

~~~python
from asr.correction import build_request, propose, pronunciations
from asr.dialogue_bridge import deliver

phones = pronunciations()

def prepare(event, items, *, known, pending, preview=False, offer=False):
    plain = build_request(event)
    if plain is None or plain["status"] != "ok":
        return plain, None
    if not preview or not known or pending:
        return plain, None
    snapshot = None if items is None else tuple(items)
    result = propose(plain["text"], snapshot, "FULL", phones=phones)
    return build_request(event, result, offer=offer), result

def forward(engine, event, items, **switches):
    request, diagnostic = prepare(event, items, **switches)
    reply = deliver(engine, request) if request is not None else None
    return reply, diagnostic
~~~

- preview=False 保持原交接。preview=True、offer=False 只做本地诊断。两个开关都开启，且已确认 D 采用支持候选的策略后，再单独测试传递。回退时关闭两个开关，或直接移除可选调用。没有更改 P0、P3 或现有主控默认值。
- 只有 turn、status=ok、deliver_to_d=true、有效原文且 d_status 无冲突才形成业务命令。唤醒事件和拒绝事件不进 D。命令超时或失败只用真实失败状态和空 text 通知 handle_request，D 跳过并清理待确认，partial_text 不得执行。A 仍将同一原始命令切片交 C。真实设备上另核对播放期间的收音暂停和播完后的恢复。
- text 为原转写。candidates 为最多三条去重整句，不含原文。scored_text 是离线首选，仅用于比较，改动时也列入候选。排序分只表达规则相似性，不是声学置信度。slots 记录触发片段、位置与来源，reason 记录保护或放弃原因。不要在公共日志中记真人文本或音频路径。
- D 的 handle_request 可接收候选，旧 handle_turn 兼容分支只接收单文本。**direct 会忽略备选并可能提前写入，不能依靠它保护冲突操作。** 实测的 selective 与 risk 能就本次替换先询问。候选选择、确认、取消、陌生物品处理和写入归 D。即使使用支持确认的策略，也不能假定每种输入都会追问。
- 一个清单会话用同一个 D 实例和 session_id。每条新输入换 turn_id，只有完全相同的请求重传才沿用原号。D 记录最近 16 轮，无法替代跨进程持久去重。先等本轮返回再开始下一轮。待确认时原样转发用户回答，禁止旧请求的建议附在“确认”上。

固定文字冲突例来自 [真实桥接日志](../evaluation/r2/data/contracts.jsonl) 的 current / selective / two_writes。先建好空单，再发送下列内容。D 保留空单并询问两个选项。新轮次回答“第二项”后才写入水杯。

~~~json
{"session_id":"sandbox-two_writes","turn_id":"sandbox-two_writes-2","status":"ok","text":"添加水北","candidates":["添加水杯"]}
~~~

## 发音与状态评分

受 [He 和 Toda 的 PMF-CEC（2025）](https://arxiv.org/abs/2506.11064) 启发，先找疑似错误，再用发音及有限上下文约束建议。论文研究音素增强多模态融合和选择性解码。本组独立实现中文句式检测、词段评分和保守交接，未训练或复现论文模型，也未复用论文分数。

1. 在限定的建单、查询、添加和替换框架中找动作、原物品与目标物品。对已知词保持原样。每次只考虑等长、相差一个汉字的词段，不插删字。否定、引述、疑问、复合命令、取消或待确认答复优先保护，规则覆盖有限。查询中的“什么”也会被保护，原文仍交给 D。
2. 字面相似度 T 为 1 − 1/词长。DICT 以 0.65 为候选下限，不加载发音表。拼音版只比较不同的那个字。同音同调 P=1，异调同音 P=0.93，其他为 0，未知、多读音或 P 小于 0.75 时跳过。
3. 拼音版排序分为 0.30T + 0.70P + 动作框架分 + 状态分。动词加 0.18。FULL 对替换旧项已有完全匹配时保留，对发音邻居在清单中加 0.15，不在扣 0.13。已有清单避免重建。新增物品不因没在清单中被排除。NOCTX 只屏蔽状态，不更换词表、其他阈值或 D 策略。
4. 分数达到 0.71 才入备选。同分按 Unicode 排序，最多三条，单条只改一个词段。若前两名分差小于 0.095、多槽都可疑、属于开放物品或旧项证据不足，保留原句。其余达到 0.86 可作离线建议。错误反例见[合成与文字对照](../evaluation/r2/README.md)。

[任务词表](terms.json)和[有限普通话读音表](sounds.tsv)按项目出门物品、动作和常见混淆人工整理，无外部拼音库。它们没有覆盖所有多音字、专名或方言。按项目现有使用范围提供，未引入第三方字典授权。原始匹配和规则入口见 [correction.py](correction.py)，交接约束见 [adapter.py](adapter.py)。
