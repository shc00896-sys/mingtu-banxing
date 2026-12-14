# B 独立回放 · P0 与 P3

本目录是 R2 交接资产中与 P0、P3 有关的公开源码子集。C 服务与 R2 同字节。Python 入口从原版常驻识别链拆出文件回放，去掉现场采集、采集打包、其他研究路径和设备管理，加入外部资产校验。主控、麦克风和线上路由不变。原树莓派完整发行件由组内另行保管。

| 路径 | 唤醒和端点 | 命令 | 用途 |
|---|---|---|---|
| P0 | WeNet CTC、冻结七维逻辑回归、原端点 | 原 Attention | 原基线与回退 |
| P3 | 与 P0 相同 | 常驻 SenseVoice-Small INT8 | 明确启用的联调候选，原配对脚本内部叫 W0 |

W1 是研究对照。此入口不运行 W1、不修改部署默认值，也不自动打开纠错。若 P3 加载失败，先保留错误并关闭 worker，再对同一输入显式选 P0，使用新输出目录。禁止把同一轮命令送 D 两次。

## 文件与环境

- 从仓库根目录执行。桌面复验使用 Windows x64、Python 3.12.14、NumPy 2.5.5、ONNX Runtime CPU 1.21.0、独立 Sherpa-ONNX 1.12.40 子进程。桌面子进程只需 NumPy 和匹配版 sherpa_onnx，可用 --sense-lib 指定该包的上一级目录。主进程与子进程保持独立，避免两套原生库混用。
- 树莓派目标为 Pi 4、32 位 armhf 用户空间、CPython 3.13。需匹配的外部 NumPy 与 ONNX Runtime、Sherpa-ONNX 1.12.40 原生库及系统依赖。文件回放不使用声卡。模型和运行库遵守原授权，本仓库增量不含权重、运行包、音频或设备回包。
- --model 指向获得授权的 WeNet 导出目录，需 model.json、encoder.onnx、decoder.onnx、frontend.npz、tokens.json、wake.json。--sense 目录需 model.int8.onnx 和 tokens.txt。沿用 [ONNX 校验](../onnx_backend.py)和[冻结唤醒配置](../../wake_config_trained.json)。[版本表](versions.json)记录原部署提交标识、模型、服务、头文件和原生库摘要。candidate_git、research_close_git 为本地历史来源，不代表 GitHub 发布提交。
- 输入必须是 16 kHz 单声道小端 PCM16 WAV，包含呼叫与命令。示例假定仓库同级目录 assets 中已按下列相对位置准备授权文件。--out 须在仓库外、尚未存在。命令原声切片与转写只在本机产生，不提交 Git。

~~~sh
python -B -m asr.pi.p3 --route P0 --model ../assets/model --wav ../assets/synthetic/create.wav --out ../b-check-p0
python -B -m asr.pi.p3 --route P3 --model ../assets/model --sense ../assets/sense --wav ../assets/synthetic/create.wav --out ../b-check-p3
python -B -m asr.pi.p3.check_replay --model ../assets/model --sense ../assets/sense --fixtures ../assets/synthetic
~~~

前两条应先校准、识别呼叫、交付状态 ok 的建单轮。第三条使用[合成文件摘要和预期事件](synthetic_check.json)，按 P0 与 P3 分别回放 4 个文件，再重复建单检验常驻进程。两路各 5 次，只有 4 个不同文件，不能算 10 个独立样本。比较唤醒、空状态、命令文字、交付标记、采样边界、切片 PCM 指纹，不比较耗时。完整音频不公开。没有授权文件时使用[不依赖模型的文字实验](../../evaluation/r2/README.md)。

## ARM32 原生服务

目标板使用 --native-worker 和 --native-lib 同时指定原版服务与库目录。带这两个参数时不需要桌面 sherpa_onnx 包。服务通过 stdin 每行收一个 WAV 路径，stdout 先回答 ready，再逐条输出识别结果。一次初始化，中文、ITN 关闭、CPU 两线程。采用逐条同步调用，主控需另行管理超时、异常和重启。不能把本目录的独立回放当成 A 的整机入口。

~~~sh
python3 -B -m asr.pi.p3 --route P3 --model ../assets/model --sense ../assets/sense --native-worker ../assets/native/sense-service --native-lib ../assets/native/lib --wav ../assets/synthetic/create.wav --out ../b-arm-check
~~~

[原生服务源码](sense_service.c)需同版的 c-api.h 及动态库。用 Zig 0.13.0 在独立构建目录编译，确保头文件与源码及 lib 目录所需库位于构建目录，命令如下。

~~~sh
zig cc -target arm-linux-gnueabihf.2.28 -mcpu=cortex_a7 -O2 -fPIE -pie -std=c11 -I. sense_service.c -L. -lsherpa-onnx-c-api -Wl,--allow-shlib-undefined -o sense-service
~~~

本次本地交叉编译所得 SHA-256 与原服务一致。公开入口限定已核对的原版指纹。工具链、路径或构建变动可能造成摘要不符，须先核实来源，不要直接绕过校验。

## 已验收范围

原 R2 运行时配同版本桌面 Sherpa 适配器，与本目录代码在同一电脑上逐例一致。create 能建单转写，call-silence 返回 empty，mention-no 和 mention-say 不唤醒。只检查 B 的识别输出，未执行真实清单操作。硬件现场延迟、峰值内存、阵列通道、首播与播后恢复没有在本次重新验证。A 应只保留一个采音入口，C 仍收到同一原始命令切片。B 等待唤醒与重唤醒沿用原逻辑。候选接口与关闭办法见[纠错说明](../../correction/README.md)。
