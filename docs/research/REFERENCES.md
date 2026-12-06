# 可核查的研究参考

核对日期 2026-12-06。读原论文可追溯方法，判断项目用了什么则以固定提交中的实现、配置、运行记录为准。跨岗位模型条目供负责人校订。

| 资料 | 与项目的关系 | 原始来源 |
|---|---|---|
| Gulati 等，*Conformer: Convolution-augmented Transformer for Speech Recognition*（2020） | B 用作理解卷积和自注意力结合的依据。项目学生网络的层数和维度取自课程配置；论文基准集成绩不外推到本项目 | [论文](https://arxiv.org/abs/2005.08100) · [项目配置](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/speech/语音识别/wenet_expri/examples/s1/pkd/train.yaml) |
| WeNet 开源工具包 | 对照编码器、CTC 与 Attention 解码的术语、运行模式。项目实际使用随课程权重提供的代码和配置 | [官方仓库](https://github.com/wenet-e2e/wenet) · [项目识别入口](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/recognize.py) |
| Choi 等，*Temporal Convolution for Real-time Keyword Spotting on Mobile Devices*（2019） | B 的 M3/M4 借鉴在时间轴上使用轻量卷积的思路，项目输入为冻结 Conformer 末层；融合方式、数据、设备和评测均由项目定义 | [论文](https://arxiv.org/abs/1904.03814) · [项目探索汇总](modules/B-asr.md) |
| emotion2vec 情绪表征与上游模型 | C 使用 emotion2vec+ base 的 ONNX 导出。区分上游模型、所用导出文件、项目标签映射与低分回退 | [上游项目](https://github.com/ddlBoJack/emotion2vec) · [C 的模型版本与推理配置](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/README.md) |
| WeSpeaker 说话人识别工具包 | C 以 ResNet34 ONNX 嵌入作可选声纹后端，可和同一音频上的 MFCC 基线对照。正式选择和阈值应由 C 核实 | [官方仓库](https://github.com/wenet-e2e/wespeaker) · [项目嵌入与匹配实现](https://github.com/shc00896-sys/mingtu-banxing/blob/e60a4225ebb51f88c182f20ec6eea7de913d5f91/paralinguistics/speaker.py) |
| Piper 本地神经语音合成 | E 的当前设备证据对应原生 CLI 与 huayan 模型。复用音色需分别核对运行时和权重的许可 | [官方仓库](https://github.com/OHF-Voice/piper1-gpl) · [项目后端、模型卡来源与许可备注](https://github.com/shc00896-sys/mingtu-banxing/blob/17335c6c52cdd440c028f4898a6c8b2a3adf60ed/tts/README.md) |
| ONNX Runtime Python API | `InferenceSession` 和运行 provider 是 B 的 encoder/轻量头桌面验证及 C/E 推理的参考；目标 armhf 构建实际支持的图和算子需单独测试 | [官方 API](https://onnxruntime.ai/docs/api/python/api_summary.html) · [B 的设备后端](https://github.com/shc00896-sys/mingtu-banxing/blob/c146b27269f971ea156b48d2b31fb992bade8a4f/asr/pi/onnx_backend.py) |
| 项目 FAQ 检索与对话技术说明 | D 的 TF-IDF、范围规则、会话字段和评测方法可从同一公开提交交叉核对 | [检索实现](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/faq.py) · [评测说明](https://github.com/shc00896-sys/mingtu-banxing/blob/8ebd4f3bf1e19e0a84a21c300fafe36df2f05997/dialogue/README.md) |

新条目请附原始出处和一条与本岗实现的具体关联。公开页只需必要的技术信息，内部资料通过负责人在授权范围内复核。
