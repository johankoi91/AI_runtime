# 声流 Runtime 1.5｜演示与研发历程

[现场演示](#现场演示) · [离线与答辩](#离线与答辩) · [Runtime 里程碑](#runtime-里程碑) · [产品目标](../PRD.md) · [接入与构建](../runtime.md)

## 现场演示

本地成品在 `build-app/`，完整演示包解压后从 `VoiceFlow/` 打开。现场先听声音，再看实测。使用两段合成语音，无需联网或开启麦克风。

1. **听声音。** 打开 `VoiceFlowStage.app` 的「实时增强」。开始播放后，把背景人声从 −18 dB 调到 −6 dB，依次切换混合原声、Hush 增强和实际交付。切轨使用 10 ms 交叉淡化。主讲保护会混回部分原声，因此仍可能听到背景人声。对听结束后停止播放。
2. **看数据。** 切到「M5 Pro 实测」，从「计算路径」讲一次 Metal 提交，再讲「过载恢复」，最后打开「容量与对照」。千路结果来自提高并发上限后的 30 秒回放，右侧 CPU 对照来自过载修复前的独立实验。

## 离线与答辩

只有浏览器时，先打开[同位置试听](listen.html)，再打开[三屏实测](final.html)。下列六个页面都能离线使用。

| 页面 | 演示时怎么用 | 相关记录 |
| --- | --- | --- |
| [同位置试听](listen.html) | 切换主讲、混合与增强音轨，在相同位置听回退接缝。 | 音轨已嵌入页面。[音质验收](studies/gaps.md)另有独立语料和评分。 |
| [三屏实测](final.html) | 用左右键依次展示计算路径、过载恢复、容量与对照。 | [GPU 驻留](studies/residency.md) · [过载恢复](studies/overload.md) · [同机对照](studies/apple-capacity.md) |
| [逐帧诊断](diagnostics.html) | 点「下次停顿」或「下次回退」，对照六条音轨和实际交付。 | 页面内含六轨音频和同轮帧记录 |
| [四路径选路](routes.html) | 对照 CPU、两种 Metal 实现和 Core ML 的预计成本与实际选择。四条路径只覆盖末端投影和激活。 | 页面内含逐帧选路记录，见[调度器](../../include/runtime/device_scheduler.h) |
| [早期引擎对照](industry.html) | 展示静态执行计划与 ONNX Runtime 的单路、8 路对照。与后续高并发实验分开解读。 | 页面内含各轮汇总，未收录完整逐帧记录 |
| [30 项技术验收](gaps.html) | 按结论筛选或打印。24 项已验证，4 项有限验证，1 项使用替代输入，1 项 ANE 精度未达标。 | [验收原文](studies/gaps.md) · [按需复测](../runtime.md#按需实验验收) |

### 离线备选

- **现场推理**　用 Chrome 打开 `VoiceFlow-Live.html`，浏览器通过 Worker 在 CPU 上执行 Hush。没有可用声卡时选择「静音渲染」。停止后可保存最近 30 秒的 WAV。页面显示最近 5 秒的单步计算 P99，单步超过 20 ms 时回退。原生版默认的 30 ms 软件就绪期限是另一项指标。
- **投屏或打印**　完整包中的 `VoiceFlow-Results.html` 与 App 的三屏实测内容相同，支持左右方向键翻页和打印。
- **交互回放**　构建 App 时生成的 `build/showcase/index.html` 可回放动态调度、投影、诊断和 M5 Pro 实测。也可[单独生成回放页](../runtime.md#复现与打包)。

### 原生 App 答辩操作

- **动态调度**　启动 20 秒实测。请求从 4 路升至 48 路后回落，这个演示最多接纳 32 路，排队数表示尚未接纳的需求。
- **本机实测**　选择 1、2、4、8、16 或 32 路，处理 5 秒合成语音和 30 批后台任务。
- **麦克风**　点击开始后才申请权限。该页独立使用 CPU 处理录音，内存保留最近 30 秒，切页或清除后移除。

按时增强、对齐原声回退和缺失分别计数。实测覆盖合成输入及原生 AudioUnit 静音输出，未覆盖物理拾音、扬声器声学往返和网络时延。

## Runtime 里程碑

### 1. 10 月 22 日 · 有状态流式推理

[Hush 会话](../../src/hush_session.cpp)让连续音频帧共享同一路的模型历史，接通特征提取、推理和音频重建。可从一次初始化、连续处理和重置三个操作解释流式模型。对应提交 `4ecf423`、`19e76b6`。

### 2. 10 月 23–24 日 · ONNX 执行计划与音频一致性

[编译执行计划](../../src/onnx_plan.cpp)让执行器按预先整理的节点顺序运行。与 ONNX Runtime 对齐时，修正了 GRU 更新门和每 32 帧丢失历史等问题。对应提交 `7af8177`、`d7bbbd5`。在 Git 仓库中可用 `git show d7bbbd5:docs/hush-audio-validation.md` 查看当时的误差排查记录。

### 3. 12 月 15 日 · 独立核心、RTC 和硬件核验

- [通用流式核心](../../include/runtime/voice_runtime.h)将样本时钟、队列、节点状态和到期交付从模型中抽出，应用可以接入自己的节点。见[最小示例](../../examples/voiceflow_core.cpp)和提交 `269d99f`。
- [RTC 适配器](../../include/runtime/voiceflow_rtc.h)用合成音频验证 10 ms 录音回调和本机 RTP 收发。该实验未覆盖公网通话。历史记录为 `69c80ef:docs/1215/voiceflow/rtc.md`。
- Xcode 回放确认 GPU 矩阵加速单元参与计算，独立卷积实验观察到 ANE 活动。硬件路径见 `69c80ef:docs/1215/hardware/README.md`。后续[ANE 实测](evidence/milestones.json)验证了精度边界。五层 GRU 的状态误差达到 0.17079，默认主链继续使用 CPU 和 Metal。

### 4. 12 月 17 日 · 合批、TensorOps 协同与 GPU 驻留

以下各行来自不同轮次，CPU 时间单位为进程毫秒／音频秒。只比较同一行内的结果。

| 推进 | 该轮结果 | 依据 |
| --- | --- | --- |
| 五层 GRU 卸载 | 引入 vDSP，将五层 GRU 与投影合在一次 Metal 提交中。同步 32 路时，四轮 CPU 中位数从 12.50 降至 2.82。 | [早期同步摘要](evidence/milestones.json) · [同步能耗](evidence/gaps/synchronized.json) |
| 动态合批 | 1、8、32 路独立到达，63 次试验共 172,200 帧全部按时增强。8 路时优先降低 CPU，使 CPU 时间从 22.35 降至 11.63，但设备能耗从 43.16 升至 74.53 mJ／音频秒。 | [错峰与连续负载](evidence/milestones.json) |
| TensorOps 协同 | 根据实际批量选择 Shader 和 TensorOps 的分工。18 阶段对照中 GPU 命令时间下降 13.09%，进程 CPU 时间增加 2.46%。 | [标定表](../../src/hush_m5_profile.inc) · [协同验证](evidence/milestones.json) |
| GPU 状态驻留 | 将卷积、GRU 和滤波历史留在 GPU。同轮同步 32 路对照中，CPU 时间从五层方案的 1.947 降至 0.954。 | [驻留与接管](studies/residency.md) · [三轮汇总](evidence/residency/main/summary.json) |

### 5. 过载恢复 · 从 1,520 ms 到 60 ms

最早一帧单独处理也赶不上期限时，调度器保留 GPU 合批来追赶历史。以下结果采自 2026 年 12 月 17 日的 Apple M5 Pro Mac mini，macOS 27.3，arm64 Release。

| 实验 | 实测结果 | 怎样解读 |
| --- | --- | --- |
| 128 → 768 → 128 路，峰值最后 120 ms 模拟 GPU 忙 | 恢复时间中位数从 1,520 ms 降到 60 ms，缩短 96.1% | 新旧各三轮。解除限制后，全部保留流开始连续一秒按时增强，才算恢复 |
| 128 → 1,024 → 128 路，每段 10 秒 | 单独增减流时全程无回退。另一次峰值模拟 GPU 忙 300 ms 后约 170 ms 恢复 | 有干扰和无干扰各一轮 |
| 固定 1,024 路错峰输入，持续 30 秒 | 307.2 万帧，99.495% 按时增强，就绪 P99 为 11.34 ms，P99.9 为 80.31 ms | 前 10 秒回退 15,510 帧，后 20 秒全部按时。未测长期稳定容量 |

默认软件就绪期限 30 ms。测试提高了最大流数，批量上限为 128。默认接口最多 64 路、每批 32 路。超时默认静音计缺失，测试显式选择对齐原声回退。恢复时间、单帧就绪延迟和宿主取帧延迟分别计量，本次未测声学往返延迟。

[调度和过载报告](studies/overload.md) · [三轮汇总](evidence/overload/summary.json) · [固定并发](evidence/overload/capacity.jsonl) · [升降流](evidence/overload/spikes.jsonl) · [22 项回归](evidence/overload/ctest.txt)

[修复前的同机对照](studies/apple-capacity.md)使用另一轮负载。256 路时声流和 ONNX Runtime 1.32.0 启用 Core ML 后的 CPU 时间分别为 0.779 和 4.239 ms／音频秒。vLLM 0.35.0 已激活 Metal 插件，[436 个已注册架构](evidence/apple-capacity/vllm.json)中没有 Hush。

## 如何复核

[studies/](studies/) 只保留四份说明，分别是[30 项验收原文](studies/gaps.md)、[完整 GPU 路径](studies/residency.md)、[修复前同机对照](studies/apple-capacity.md)和[过载恢复](studies/overload.md)。

- [里程碑摘要](evidence/milestones.json)记录五层 GRU、动态合批、连续负载、TensorOps 协同与 ANE 精度。连续负载的三轮统一调度共交付 260,400 帧，45,503 个 GPU 批次的实际宽度最大为 15。这里保留逐轮统计，逐帧分析需要另外采集记录。
- TensorOps 使用编译进程序的[选路表](../../src/hush_m5_profile.inc)，[重新标定](../../benchmarks/hush_system/README.md#tensorops-实验)时另行采集 16 档 FP32 数据。完整路径、同机对照及恢复数据分别见 [residency/](evidence/residency/)、[apple-capacity/](evidence/apple-capacity/) 和 [overload/](evidence/overload/)。
- [30 项验收报告](gaps.html)记录当时的结果。[同步实验摘要](evidence/gaps/synchronized.json)保留相关能耗、压力与质量统计。原生 App 与验收共用[调度时间线](evidence/gaps/regular.json.gz)。硬件路径的原始验证方法见第 3 个里程碑中的 Git 记录。
- 需要新一轮连续负载和协同图表时，按[系统基准说明](../../benchmarks/hush_system/README.md)重新采集。早期 CPU 与能耗数据不能直接外推到完整 GPU 路径。
