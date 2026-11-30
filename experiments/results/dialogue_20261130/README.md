# D 岗桌面文本验证（2026-11-30）

运行环境为当前 Windows 桌面与 Python 3.13.9。实现使用 Python 标准库，声明支持 Python 3.10+，本次未在其他 Python 版本或树莓派运行。

## 自动验证

`unit-tests.txt` 记录 17 项测试，覆盖清单创建到结束、删除与歧义回退、会话隔离、重读、显式语速、感知阈值、ASR 失败防止误修改、会话释放，以及实际命令行 JSONL 入口。

`demo-output.jsonl` 为原 12 轮文本样例输出，`integration-output.jsonl` 为新增 18 轮主控联调样例输出，后者已通过自动断言。感知输入是预设数据，音频和扬声器均未参与。`dialogue_ms` 是本轮 D 处理时间，不含初始化或端到端语音延迟；这里不据此宣称树莓派性能。

## FAQ 结果

| 人工开发集 | 正例 | 范围外问句 | 不加领域词典 | 加领域词典 |
| --- | ---: | ---: | --- | --- |
| 常规改写 | 30 | 12 | Top-1 30/30，拒答 12/12 | Top-1 30/30，拒答 12/12 |
| 补充挑战 | 16 | 10 | Top-1 16/16，拒答 10/10 | Top-1 16/16，拒答 10/10 |
| 新增居家 | 12 | 8 | Top-1 12/12，拒答 8/8 | Top-1 12/12，拒答 8/8 |

对应 `evaluation.json`、`challenge.json` 和 `home.json` 保存逐条预测、相似度、输入和实现哈希及运行环境。同一组 88 条样本分别运行两种配置，不是 176 条独立样本。Top-1 把澄清或答错都记作未命中；范围外问句只有未返回 FAQ 条目才算拒答。

文本哈希先按 UTF-8 解码、去掉 BOM 并把换行统一为 LF，再编码为 UTF-8 计算，避免 Windows 和 Linux 检出时的换行转换导致哈希不同。

本次扩库后，原来的全局查询词汇处理曾让一个铁路改写问句低于阈值。现改为先按适用范围筛候选，再在候选词汇并集上构造查询向量；两组配置共用此流程和原阈值。本版开发集没有测出领域词典的额外收益，不能沿用 PR #1 旧算法下的提升数字。

这些问句在开发中可见，部分用于改进算法，不是独立盲测。36 条 FAQ 与有限范围规则不能代表开放领域问答，也不能证明真实 ASR、真实视障用户或实机性能。

## 复跑

在仓库根目录执行：

```sh
python -B -m unittest discover -s tests -v
python -B -m dialogue dialogue/demo.jsonl
python -B -m dialogue dialogue/integration_demo.jsonl
python -B -m dialogue.evaluate --output experiments/results/dialogue_20261130/evaluation.json
python -B -m dialogue.evaluate --cases data/faq/challenge.csv --output experiments/results/dialogue_20261130/challenge.json
python -B -m dialogue.evaluate --cases data/faq/home_evaluation.csv --output experiments/results/dialogue_20261130/home.json
```

Windows 终端如不能正确显示中文，可先设置 `PYTHONIOENCODING=utf-8`。控制台日志和 JSONL 结果建议用 Python 的 `subprocess.run(..., capture_output=True)` 捕获字节后保存，避免旧版 PowerShell 重定向成 UTF-16。
