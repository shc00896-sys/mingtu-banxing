# D 岗认领与联调交接

岗位更正（2026-12-01）：D 已有 @oioioi-521 的交付。@lanshuheng9-oss 撤回重复认领，转认 E；原 [Issue #2](https://github.com/shc00896-sys/mingtu-banxing/issues/2) 作为补充贡献记录归档。本分支代码保留供 D 原负责人选用，不表示接管 D 岗。

本次以 @oioioi-521 的 [PR #1](https://github.com/shc00896-sys/mingtu-banxing/pull/1) 文本基线为起点，保留其作者提交。本分支 `codex/dialogue` 将其与包含课程代码和数据的 main 整合，再补充下列内容。main 和已有 PR 不在本次自动合并范围内。

## 当前可运行内容

- 36 条带来源的 FAQ，含 6 条新增居家整理问答，以及 TF-IDF、领域词典与范围过滤。
- 按会话保存的出门清单：创建、添加、替换、删除、查询、结束；歧义修改先澄清。
- 重读、慢速、恢复正常语速、停止播报动作；重读保留有效回复与相应语速。
- C 的情绪与说话人字典输入、置信度回退。感知模型本身不由 D 实现。
- `handle_request()` 主控适配入口，区分 B 的 ASR 状态和 D 的处理结果，返回 `turn_id` 与本轮 `dialogue_ms`。ASR 失败不执行残留文字。
- 17 项自动测试、三组共 88 条人工问句评估、12 轮原样例与 18 轮新增联调样例。[验证记录](../experiments/results/dialogue_20261130/README.md)。

## A/B/C/E 接入

主控启动时保留一个 `DialogueEngine`，逐轮、串行调用 `handle_request()`。不要每轮新建引擎。不同用户使用不同 `session_id`。清单和历史只在进程内保存，重启会清空；当前不提供并发写同一会话或跨进程共享状态。

| 对接方 | 输入或输出约定 | 联调时核对 |
| --- | --- | --- |
| B → A → D | `turn_id`、`session_id`、`text`，以及 `status` 或 `asr_status` | 真实状态词需映射为 `ok/empty/no_speech/timeout/error/cancelled`；失败时不改清单。原始转写由 A 留在统一日志。 |
| C → A → D | `perception` 中的情绪、说话人及各自置信度 | 标签和阈值目前暂定；身份只有在本地 `speaker_names` 中登记且分数足够时才称呼。缺失传 `None`。 |
| D → A/E | `reply_text`、`action`、`repeat_text`、`speech_rate` | 有 `reply_text` 就合成并播报；`repeat` 时用 `repeat_text` 按本轮语速重合成或选择匹配语速的缓存音频；`set_rate` 和 `stop` 由 A 执行。 |
| D → A/网页 | `route/status/checklist/faq/reply_style/speaker_status/dialogue_ms` | 把同一轮结果与 ASR、感知、TTS、真实播放开始时间合并；D 的耗时不是端到端耗时。 |

完整字段及命令见 [dialogue/README.md](../dialogue/README.md)。新增联调样例全部是人工文本与预设感知数据，不能标成实机结果。

## 仍需真实联调完成

1. B 提供项目真实录音和原始转写，用独立改写重新测 FAQ 命中与清单操作成功率，尤其检查同音词。
2. C 确认情绪标签和分数含义，校准暂定阈值；用同一句不同语气录音检验回复变化，并验证访客不被错误称呼。
3. A/E 在树莓派执行真实重读、语速切换和停止，确认播放期间不会误收自身音频。
4. 同一轮网页、清单、合成文本与播放日志保持一致；测超时、空录音、模块失败及重启后状态。
5. 正式报告前复核原 30 条知识库来源的设备版本和地区适用性，补真实音频、设备耗时和失败案例。

当前完成的是 D 岗桌面文本基线与接口准备；真实识别、感知、合成和树莓派端到端效果尚未验证。
