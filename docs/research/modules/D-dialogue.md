# D · FAQ、清单与多轮对话

2026-12-06 核对，供 D 审阅。正式接口以 `feat/dialogue@8ebd4f3` 为准。`codex/dialogue@b1ec863` 是另行提交、供负责人选用的补充贡献，不能据此切换调用方的正式版本。[正式 PR](https://github.com/shc00896-sys/mingtu-banxing/pull/1) · [补充 PR](https://github.com/shc00896-sys/mingtu-banxing/pull/3)

| 状态 | 已核对内容 |
|---|---|
| 已实现 | `DialogueEngine.handle_turn` 按会话管理清单、重读和语速；FAQ 使用字符/词项 TF-IDF、余弦相似度、领域词典和范围规则；有拒答和澄清路径。C 的感知字段可影响措辞与语速。[引擎](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/engine.py) · [检索](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/faq.py) |
| 已验证 · 桌面文本 | 同一 FAQ 上，常规改写的 Top-1 为 30/30（两组），挑战集由基础 13/16 到加词典 16/16，挑战集的库外拒答均为 10/10。历史人工开发样本与真人独立任务应分别记录。[评测条件](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/README.md) · [评测入口](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/evaluate.py) |
| 瓶颈 | 错转写对清单误执行、澄清负担和真实用户任务成功率的影响仍需配对语音轮次。 |
| 待讨论 | 由 D 确认是否与 B 在状态副本上比较单候选、上下文重排与澄清。A 维持会话 ID，E 按回复、重读、语速或停止字段处理。 |

**负责人补充栏**　认可的研究问题及候选策略：待填。新增受测提交、数据口径、设备、结果及协作事项：待填。
