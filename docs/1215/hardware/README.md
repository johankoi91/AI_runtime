# 声流 Runtime ｜ M5 Pro 硬件实测

2026-12-15 · Mac mini · Apple M5 Pro，16 核 GPU，24 GB 统一内存 · macOS 27.0 (26A425) · Xcode / Instruments 27.3 (27C47)

**两个硬件单元均在各自的独立实验中得到验证。** Xcode 逐编码器回放显示，TensorOps 的 GPU Neural Accelerator 利用率为 **92.72%**，普通 Shader 为 **0.00%**。独立 ANE 在 Hush 单层卷积负载期间出现 **148 个硬件预测事件**。这两组数据都不能用来推算整条语音链路的加速比。

## 独立 Neural Engine

**Hush 编码器的一层卷积在负载期间有明确的 ANE 硬件活动。** 从真实权重包读取 `/erb_conv1/erb_conv1.1/Conv` 的 1×1 卷积权重与偏置，输入是四组轮换的合成激活，形状为 1×16×32×16。三个 Core ML 配置分别预热 10 次，逐次回读输出。每段持续推理 2 秒，相邻阶段留 1 秒空闲。

| 配置 | Core ML 提交次数 | Instruments 硬件预测事件 | 另两轮 ANE 功耗中位数 |
| --- | ---: | ---: | ---: |
| 空闲，合并四段 | 0 | 0 | 0 / 0 mW |
| 仅 CPU | 108,448 | 0 | 0 / 0 mW |
| CPU + Neural Engine | 15,740 | 124 | 737 / 748 mW |
| 自动选择 | 16,299 | 24 | 747.5 / 708 mW |

[硬件事件原表](evidence/ane-hw.xml)有 152 行，剔除 4 行 Load，剩下 148 个 `Neural Engine Prediction` 事件。按同一次录制的 [7 段 signpost](evidence/ane-sign-extract.xml) 汇总，核对[进程 5597 的阶段记录](evidence/neural01-clean.json)，没有跨界、遗漏或无法解析的引用。完整 96,201 行标记表与精简表复算结果相同。硬件事件为设备级观测，事件数与推理调用无法一一对应，不能计算命中率。

[独立功耗记录](evidence/rails.txt)包含 330 个采样周期。每行依次为 Unix 结束时间（秒）、周期（毫秒）、CPU、GPU、ANE 功耗（毫瓦）。只保留完整落在负载段内且离两端各至少 60 ms 的周期。每种配置各测两轮、每轮 2.5 秒。[单层负载](evidence/ane1.json)与[32 层合成压力对照](evidence/ane32.json)分别统计，后者复用权重并插入 tanh，允许 ANE 时功耗中位数为 906 / 911 mW。两次实验独立计时，不将功耗采样点与 Instruments 事件逐个配对。[完整汇总](evidence/ane-evidence.json)

**运行时决策**　保留 CPU 与 Metal 主链。此前的 [32 步数值对照](../voiceflow/evidence/coreml-32.json)中，原始允许 ANE 配置有 425 次逐元素超差，补偿后通过但计算量增加到 36 倍。重新编译后的[短复测](evidence/current-coreml.json)中，原始 CPU 通过，另两种配置各有 18 次超差，补偿后均通过。硬件活动仅适用于这层的独立实验，不能据此断言完整 Hush 已在 ANE 上运行或获得加速。

## GPU TensorOps

[Metal 探针](../../../apps/voiceflow_metal.mm)在同一组 1024×1024 矩阵上比较普通 Shader 与 MSL 4.0 MPP TensorOps。FP16 输入、FP32 输出，固定随机种子 73，缓冲区为 shared。以 Accelerate SGEMM 为参考，最大绝对误差分别为 0 与 5.48 × 10⁻⁶，均低于 2 × 10⁻⁴。

| 顺序 | 每段提交数 | 匹配的 GPU 时间区间 | 按提交数计算的平均 GPU 时间 |
| --- | ---: | ---: | ---: |
| Shader | 235 | 236 | 4,004.58 µs |
| TensorOps | 2,468 | 2,468 | 174.64 µs |
| TensorOps | 2,475 | 2,475 | 175.14 µs |
| Shader | 235 | 236 | 4,004.02 µs |

[应用记录](evidence/gpc2.json)中的 GPU 累计耗时除以提交数，仅计 GPU 时间。[Instruments 归并结果](evidence/gpu-evidence.json)按进程 5999、编码器标签及[阶段起止时间](evidence/gpupoints.xml)筛选，两段 TensorOps 共匹配 4,943 个 GPU 区间。Shader 的区间数每段多一条，不能将所有区间都当作提交。普通 Shader 仅为朴素对照，这些数据不能代表语音链路的端到端加速。

[公开 Metal 计数器](evidence/counters.json)仅返回 GPUTimestamp。[Instruments 配置](evidence/gpc2-config.txt)为 Performance Limiters，但[计数器定义](evidence/gpc2info.xml)和 1,346,659 行数据仅含光追指标 RT Unit Active。[其他组复查](evidence/gpu-profiles.json)也未导出 MXU。缺失指标不能按利用率为零处理。

### Xcode GPU Debugger 逐任务回放

**确认 TensorOps 在这次矩阵乘法回放中使用了 GPU Neural Accelerator。** 在 Performance → Counters → Encoders → Performance Limiters 中逐行核对，结果如下。

| 编码器 | Execution Cost | Neural Accelerator Limiter | Neural Accelerator Utilization |
| --- | ---: | ---: | ---: |
| 4 · VoiceFlow.Shader (2) | 94.798% | 0.00% | **0.00%** |
| 21 · VoiceFlow.TensorOps (2) | 5.202% | 92.82% | **92.72%** |

按这台 M5 Pro 上的 [Xcode 计数器定义](evidence/gpu-counter-definitions.json)，Limiter 指尝试执行矩阵乘法的相对负载，Utilization 衡量实际执行相对于峰值的比例。**92.72% 是该编码器回放时的利用率**，不能解释为耗时下降 92.72%、调度命中率或所有 16 个 GPU 核心的平均占用率。

[独立捕获](evidence/pair.json)只提交两次计算。Xcode 在原机以 Full 模式回放，Performance 页显示 16 个核心中采样了 6 个，合计 6.43 ms。普通 Shader 是第 0 批、管线 1，TensorOps 是第 1 批、管线 2。两者在该次回放中分别占 94.80% 与 5.20%。[回放索引和原始数据指纹](evidence/gpu-replay.json)保存了两条编码器标识，便于与原始报告核对。回放耗时与上面的连续运行测量分开报告。

原始报告保存在测试机的 `~/Downloads/voiceflow.gputrace`，其 capture、metadata 和 index 三个文件均与原始双任务捕获逐字节一致。上述百分比由 Xcode 界面读出，保存在 [counters_ui](evidence/gpu-replay.json)。命令行导出的 `no_signal` 和探针自报的 `hardware_accelerator_verified: false` 保留原值，它们只描述各自可读的计数器。实际硬件归因依据另一次 GPU Debugger 回放。

## 复现

以下命令在 M5 Pro 运行。用此前构建的 Hush 权重包设置环境变量 `HUSH_MODEL_BUNDLE_PATH`。输出路径请使用尚未存在的文件。

```sh
cmake -S . -B build-app -DCMAKE_BUILD_TYPE=Release
cmake --build build-app --target voiceflow_ane_trace voiceflow_metal voiceflow_coreml -j4
bin="$PWD/build-app/bin"
xcrun xctrace record --template 'Core ML' --instrument os_signpost --time-limit 19s \
  --output "$PWD/neural.trace" --target-stdout "$PWD/neural.json" \
  --launch -- "$bin/voiceflow_ane_trace" "$HUSH_MODEL_BUNDLE_PATH" 2000 1 1
MTL_CAPTURE_ENABLED=1 "$bin/voiceflow_metal" --capture "$PWD/voiceflow.gputrace" > pair.json
```

用 Xcode 在同一台 M5 Pro 打开捕获，勾选 **Profile after replay** 后回放。[Apple 的演示](https://developer.apple.com/videos/play/tech-talks/111432/?time=1909)介绍了逐着色器的 Runtime Statistics。核对计算阶段的 Kernel GEMM Instructions 或 Neural Accelerator Utilization，区分单纯发出操作和实际执行。

在仓库根目录可用已收录的数据复算 ANE 结果。

```sh
e=docs/1215/hardware/evidence
python3 apps/voiceflow_ane_evidence.py --intervals "$e/ane-hw.xml" \
  --signposts "$e/ane-sign-extract.xml" --metadata "$e/neural01-clean.json" \
  --rail "$e/rails.txt" --loads "$e/ane1.json" "$e/ane32.json" --output ane-replay.json
cmp ane-replay.json "$e/ane-evidence.json"
```

要分析新录制的 Metal System Trace，选 Performance Limiters 并启用 os_signpost，用 `voiceflow_metal --trace` 生成四个阶段。从同一份轨迹的同一轮导出 `metal-gpu-counter-intervals`、`OSSignpostIntervals`、`metal-gpu-intervals`，依次交给[分析脚本](../../../apps/voiceflow_trace_export.py)的 `--counters`、`--signposts`、`--activity`。仓库只保留选定的实验数据与统计，不分发整机轨迹。

已有完整语音运行目录时，执行 `python3 apps/voiceflow_report.py 运行目录 --hardware-evidence docs/1215/hardware/evidence`，可在路演页同时显示这两组独立硬件实验。省略该参数时只报告当次运行的观测。
