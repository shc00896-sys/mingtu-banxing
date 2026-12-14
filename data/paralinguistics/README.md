# C 岗感知结果样例（给 A 联调、给 D 离线测试）

`perception_cases.jsonl` 是 C 模块**真实推理**的结果快照，不含音频、不含个人身份信息
（说话人只有登记编号 `s01` / `s02` / `unknown`）。A 在树莓派模型还没跑通时，可以用它当
“固定模块返回值”串通主控与演示页；D 可以用它把文本用例和真实感知值一起回放。

## 格式

第一行是说明，其余每行一条：

```json
{"wav": "s01_test.wav", "source": "real-recording",
 "perception": {"emotion": "neutral", "emotion_confidence": 0.9999,
                "speaker": "s01", "speaker_confidence": 0.9048,
                "model_emotion": "neutral", "latency_ms": 368.33}}
```

| 字段 | 含义 |
|---|---|
| `wav` | 源文件名（真实录音来自组内采集，公开样音来自 fun-audio-llm 演示页） |
| `source` | `real-recording` 或 `public-demo` |
| `perception.emotion` | 交给 D 的情绪标签；低置信度时是 `unknown` |
| `perception.emotion_confidence` | 模型最高类别的 softmax 分数（未在组内数据上校准） |
| `perception.speaker` | 登记编号；未登记或低于阈值时是 `unknown` |
| `perception.speaker_confidence` | 最高余弦分数（clamp 到 [0,1]） |
| `perception.model_emotion` | 阈值处理前的模型标签，便于排查 |
| `perception.latency_ms` | 本机单条耗时；**换设备会变**，不要当板端数据 |

`_thresholds` 记录生成时的阈值（情绪 0.75、说话人 0.85），与 D 岗 README 里的默认值一致；
`_models` 记录权重文件名。

## 生成方式

```bash
python -B -m paralinguistics.scripts.dump_perception_cases \
  --recordings ../mingtu-c-model/录音 \
  --model-dir ../mingtu-c-model \
  --speaker-registry ../mingtu-c-model/speakers.json \
  --speaker-model ../mingtu-c-model/wespeaker_zh_cnceleb_resnet34.onnx \
  --extra ../mingtu-c-model/demo/zh_neutral.wav ../mingtu-c-model/demo/zh_sad.wav \
          ../mingtu-c-model/demo/zh_angry.wav ../mingtu-c-model/demo/zh_happy.wav \
  --out data/paralinguistics/perception_cases.jsonl
```

公开样音用 `scripts/fetch_demo_samples.py` 复现（四个语气、16 kHz 单声道）。

## A 怎么用

```python
import json
FIXTURE = {row["wav"]: row["perception"]
           for row in map(json.loads, open("data/paralinguistics/perception_cases.jsonl"))
           if "wav" in row}
perception = FIXTURE.get(Path(audio_path).name)   # 拿不到就传 None，D 按中性处理
```

页面上的“样例回放”与“实机运行”要区分标注；`latency_ms` 换成主控实测值再展示。

## D 怎么用

把 `perception` 塞进自己的一轮输入即可（字段与 `dialogue/README.md`「C 岗感知字段」一致）：

```python
{"turn_id": "c-1", "session_id": "c-demo", "text": "我找不到钥匙了",
 "perception": {"emotion": "sad", "emotion_confidence": 0.9998,
                "speaker": "unknown", "speaker_confidence": null}}
```

`calm.wav` / `anxious.wav` 两条正好对应“同一句话的平静与焦急”，可用来验证回复风格切换。
