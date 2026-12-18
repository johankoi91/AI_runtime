# 在 M5 Pro 上对照 Hush 实时推理

本目录独立于声流的 CMake 推理目标。App 和主库不加载 Python、vLLM 或 ONNX Runtime。

## 官方 Apple Silicon 路径

[实机结果](../../docs/heterogeneous/studies/apple-capacity.md) · [数据](../../docs/heterogeneous/evidence/apple-capacity/)

本轮使用 ONNX Runtime 1.32.0 的原生 CoreMLExecutionProvider。先用下文的导出脚本准备 graph 目录，包含原始单步图与动态批量图和指纹文件。使用独立的 arm64 Python 环境安装官方 1.32.0 wheel，设置 `ORT_HEADERS` 指向同版本 C/C++ 头文件目录，`HUSH_MODEL_BUNDLE` 指向 Hush 权重。在 M5 Pro 的 Documents 下一个新的独立对照目录内执行 `bash /path/to/source/benchmarks/hush_vllm/run_apple_capacity.sh`。脚本以每档 30 秒实时输入跑完后排空滞后计算，高负载下单档可能耗时数分钟。归档数据可从源码根目录复核。

```sh
python3 -B benchmarks/hush_vllm/verify_apple_capacity.py docs/heterogeneous/evidence/apple-capacity --verify
```

另在 Python 3.12 的隔离环境安装 vLLM 0.35.0 的 macOS arm64 官方 wheel 与 vllm-metal 0.35.0。将两个 GitHub 发布页的 Release API 数据保存在工作目录的上级目录，分别命名为 vllm-latest.json、vllm-metal-latest.json。将对应的两个 wheel 放入工作目录，执行 `python -B /path/to/source/benchmarks/hush_vllm/vllm_metal_support.py`，核验 wheel、Metal 平台和原生模型注册。以下 0.11.2 自定义模型实验独立保留。

## 历史对照 · vLLM 0.11.2 自定义 Hush

下表记录早期实验的按时增强率。该版 vLLM 使用自定义 CPU 模型。声流按各轮配置执行，统一调度组允许使用 GPU。各列的负载和计时方式不同，只在同一列内比较。

| 路径 | 固定 32 路，含建流 | 固定 64 路，含建流 | 七阶段全程，三轮中位数 |
| --- | ---: | ---: | ---: |
| 声流统一调度 | 99.919% | 99.269% | 100% |
| 声流仅 CPU | — | — | 100% |
| ONNX Runtime 单步，C++ | 0% | 0% | 50.777% |
| ONNX Runtime 单步，Python | — | — | 50.610% |
| ONNX Runtime 动态批量，C++ | 99.889% | 97.353% | — |
| vLLM 自定义 Hush | 0% | 0% | 100% |

表中的 0% 表示全部超出 30 ms 就绪期限。横线表示该轮没有测量。独立的单步模型实验覆盖 1、2、4、8 路，48 次试验共 186,660 帧，无回退或缺失。项目只保留这组旧实验的汇总结果。逐帧分析和交互图表需要另行采集的数据。

### 每路连续 30 秒的固定并发对照

含建流组按 1、8、32、64 路分别测量。全程使用同一 C++ 计时与交付代码。默认组把创建会话计入时钟。32 和 64 路另测提前建流，所有会话均在第一帧计划释放前创建。每种条件只运行一次，轮换四种实现的次序，含语音排尾和迟到结果排空。按时率与延迟的计算起点始终为计划释放时刻。输入音频不足 30 秒时循环取样，逐路设置不同的相位与混合偏移。

沿用下节隔离环境，在独立对照目录执行以下命令。

```sh
bash ../runtime/benchmarks/hush_vllm/run_continuous.sh --long
```

输出在新建的 replay 目录下。long 为含建流的对照，preopen 为提前建流的补测。导出动态批量 ONNX 图后，先在 1 至 32 的所有批宽上核对输出与状态。两种 ONNX 图均通过独立的 C++ 测试库运行。vLLM 通过下文的模型注册方式工作。所有对照均使用 FP32。测试中的音频、特征和流状态均未上传到外部推理服务。

脚本自动校验两组逐帧记录，分别在 `long/` 和 `preopen/` 写入 `summary.json`。手动复核时，将下方的 `replay` 指向脚本输出的目录，从源码根目录执行。

```sh
python3 -B benchmarks/hush_vllm/verify_long.py "$replay/long" --verify
python3 -B benchmarks/hush_vllm/verify_long.py "$replay/preopen" --preopen --verify
```

### 七阶段连续负载对照

七阶段主试验包含声流统一调度、声流禁用 GPU、ONNX Runtime CPUExecutionProvider 和 vLLM 自定义 Hush。另测 ONNX Runtime C++ 直调。每组使用相同 C++ 时钟和音频链，输入分七阶段错峰增减，512 个缓冲位置用于保留过期计算。实际截止时间仍为 30 ms。迟到时交付原声，继续更新历史并核验迟到结果。允许外部图保留逾期批次宽度以加速追赶，vLLM 可批量处理，ONNX 单步图逐路执行。

在 M5 Pro 的 Documents 下独立目录内运行下方命令。先运行 setup.sh 安装隔离环境。将与 [SDK 摘要](ort-sdk.json) 相符的 ONNX Runtime 1.23.2 头文件及动态库放在当前目录的 ort/include 和 ort/lib 中。可用 VENV、ONNXRUNTIME_SDK、HUSH_MODEL_BUNDLE 指定路径。

```sh
bash ../runtime/benchmarks/hush_vllm/run_continuous.sh
```

该脚本只对独立测试库启用 VOICEFLOW_COMPARE_GRAPH，运行时通过回调执行外部模型。全部测量包括提交、复制和调度开销，不含模型加载和离线打分。窗口间保留积压。脚本在新建的 `replay.*` 目录下保存 `series/` 逐帧记录并生成 `hush-pk.html`。

## 旧版固定并发 CPU 对照复跑

在 Mac mini 的 Documents 下用独立目录保存依赖、构建和结果。将本目录复制到该目录的 `benchmarks/hush_vllm`。默认读取相邻 `runtime` 中的源代码、`build-app/models/hush-real-model.tar.gz` 和两段 `apps/resources` 合成语音。可以通过 `VOICEFLOW_SOURCE` 指向另一份含相同文件的源码。需有 Xcode 命令行工具，首次安装依赖需联网。

```sh
# 在原实验机的独立对照目录中执行，脚本会检查机型和所在目录。
bash benchmarks/hush_vllm/setup.sh
bash benchmarks/hush_vllm/run.sh --smoke --streams 1 8
bash benchmarks/hush_vllm/run.sh
```

短测使用 64 步，仅检查数值。正式运行会在新建的 `runs/` 子目录写入 `report.md`、`trials.json.gz` 和分轮日志。用下列命令独立检查完整的 48 次试验。校验器只需 Python 标准库。

```sh
archive=$(ls -td runs/*/trials.json.gz | head -1)
.venv/bin/python benchmarks/hush_vllm/verify.py "$archive"
.venv/bin/python benchmarks/hush_vllm/html_report.py "$archive" "${archive%/*}/hush-vllm.html"
```

Apple Clang 21 会拒绝 vLLM 0.11.2 两个注意力模板中的链式比较。安装脚本仅在编译 vLLM 时传入 `-Wno-parentheses`。Hush 无注意力层，实测使用本地 FP32 权重。安装脚本核对官方源码包散列，不修改 vLLM 源码。

## 模型如何进入 vLLM

- 声流调用 C++ 的 `HushPlan`，每步导出内部状态。ONNX Runtime 通过 `CPUExecutionProvider` 运行由同一权重包导出的单步图。导出时校验单步图的 SHA-256，运行时预先绑定输入和输出内存。
- vLLM 0.11.2 没有原生 Hush 架构。这里通过 `ModelRegistry` 注册 `HushForPooling`，通过 `register_model_loader` 从 `monitor_export` 导出的 FP32 权重初始化模型。PyTorch 对照组直接运行同一份 `HushStep`，方便估算引擎接入成本。
- 该版 vLLM 的 [pooling 请求输出要求 token ID](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/output_processor.py)。每个请求用一个 ID 定位进程内的输入行，每路一行。音频从未转换为文本。该行包含 160 个特征、320 个卷积历史值和 5 组 256 维 GRU 状态。每次同步调用 `LLM.encode` 返回 32 个掩码、640 个滤波系数和 1,600 个更新后的状态值。关闭前缀缓存和输出归一化。
- 每次试验检查引擎、调度器、执行器、工作进程与输入缓冲区地址，核对每次响应的路号、完成状态、缓存命中和模型实际处理行数。`apply_model` 仅用于取得输入缓冲区和读取计数。计时请求全部通过 `LLM.encode`。

## 读数口径

所有执行方式共用 C++ 特征提取、滤波合成、主讲保护和独立的软件播放线程。每 10 ms 提交一批，每路 160 个采样，16 kHz。第一个模型步骤仅积累历史，最后补零排尾，按原长度裁剪。每路 1,038 次模型计算对应 1,037 帧、165,905 个有效音频采样。多路由不同的合成音频混合与错位产生，状态彼此独立。

每轮先预热 32 步并重置历史。三个主要引擎按轮次轮换顺序，PyTorch 对照每轮在最后单独运行。每项独立进程，限制数学库线程数。声流与 ONNX Runtime 在一批内逐路计算，vLLM 与 PyTorch 可以合批。各路共享该批就绪时间与截止时间。该协议不能用来推断独立到达、多线程生产调度下的极限容量。

- 每批耗时含各自的输入输出适配、模型和框架调度。多路时是整批耗时。
- 整链 CPU 使用 `getrusage(RUSAGE_SELF)` 的用户态与内核态总和，含驱动、输入输出复制、前后处理、逐帧留存、播放和最终排空。vLLM 使用进程内 CPU 执行器。统计与逐样本检查在计时结束后进行。
- 就绪时间从对应输入帧的计划时刻算起，包含一帧分析延迟。30 ms 截止时未就绪就交付对齐原声。播放记录和缺失量按实际软件输出检查，不包含设备或网络延迟。
- 各路每帧的掩码、系数和状态与通用 CPU 图比较，最大绝对误差限值为 `2e-4`。保护前后音频与完整 Hush 处理流程比较，限值为 `5e-5`。检查覆盖迟到的模型结果，回退不会掩盖增强误差。

历史版本的 C++ 多线程测试使用另一套驱动，不能和这里的结果合并排名。
