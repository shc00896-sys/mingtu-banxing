# FAQ 来源与核对范围

知识库当前共 36 条。`QA.csv` 是检索唯一入口，每行保留稳定 `id`、问句、播报答案、来源名称、URL、适用范围、核对日期，以及用于限制回答范围的关键词。答案为面向语音的简短改写，不把某城市或某设备版本的能力推广到其他环境。

## 原有 30 条

来自 @oioioi-521 的 [PR #1](https://github.com/shc00896-sys/mingtu-banxing/pull/1)，本分支保留原始提交。来源包括铁路 12306、北京市政府，以及 Apple、Google、Microsoft 官方帮助。原条目的 `verified_on=2026-11-30` 沿用该交付的元数据，**不代表本次逐页重新核对了所有原来源**。

本次重新读过[铁路特殊重点旅客说明](https://kyfw.12306.cn/otn/gonggao/specialKeyPassengers.html)，确认其包含预约渠道、时限、会合点和取消服务等说明。剩余原来源在接入真实设备前仍需核对：特别是手机系统版本、默认手势、功能可用性和北京限定服务。不能用其他城市的问句直接套用北京回答。

## 本次新增 6 条

以下原文页面于 2026-11-30 读取，使用一般生活整理原则，不引入英国当地福利或服务政策。

| 条目 | 来源 | 核对的依据与改写范围 |
| --- | --- | --- |
| `home-keys`、`home-walkway`、`home-furniture` | [RNIB：减少跌倒风险](https://www.rnib.org.uk/living-with-sight-loss/independent-living/reduce-your-risk-of-falls/) | 物品固定放置、环境不堆杂物、作为参照的家具移动后复位。钥匙查找建议是基于收纳原则的项目改写，原文没有定位或查找钥匙的功能。 |
| `home-worktop` | [RNIB：无障碍烹饪](https://www.rnib.org.uk/living-with-sight-loss/independent-living/cooking/) | 厨房用品放在容易够到的固定位置，并减少操作台杂物。 |
| `home-label`、`home-cupboard` | [Blind Veterans UK：厨房基础](https://www.blindveterans.org.uk/sight-loss-resources/kitchen-basics-guidance-for-people-with-sight-loss/) | 用橡皮筋区分罐子和包装，用后关好柜门与抽屉。不同数量的标记约定属于项目改写。 |

这些问答不提供室内定位、实时导航、药品确认或食品保质期判断。检索未覆盖的请求返回澄清；`excluded_terms` 是有限范围规则，不是完整语义理解。新来源、新城市或新设备功能应增加专门条目与拒答样例，不能只删范围限制。

## 方法与评价来源

课程参考包 `speech/问答/QA_base.zip` 中的 `sentenceSimilarity.py` 使用词频向量、TF-IDF 和相似度检索，`tmodel1.py` 使用自定义分词词典。项目基线沿用其检索流程，用 Python 标准库实现中文单字/双字特征和余弦计算，不需要旧版 gensim、jieba、NLTK 环境，也不声称逐行复用了原实现。

常规改写和挑战集沿用 PR #1，新增 `home_evaluation.csv` 提供 12 条居家改写和 8 条范围外问句。它们在开发时可见，用于回归检查；没有独立标注员或真实语音盲测证据。后续报告要分别写清“开发集结果”“真实 ASR 转写结果”和“树莓派整机结果”。
