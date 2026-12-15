# 声流 Runtime 核心层设计与验收

2026 年 12 月 15 日 · C++20 · 开发分支 `codex/voiceflow-runtime`

**核心交付是一个能独立链接的语音运行时。** 应用决定接入哪种模型、可接受的延迟和回退方式。Runtime 负责样本时钟、节点状态、计算队列和每个交付时刻的决定。真实 Agora SDK、频道、网络、麦克风和展示页面均不属于核心验收条件。

[公开入口](../../../include/runtime/voice_runtime.h) · [核心实现](../../../src/voice_runtime.cpp) · [节点协议](../../../include/runtime/voiceflow_stream.h) · [最小程序](../../../examples/voiceflow_core.cpp) · [独立测试](../../../tests/voice_runtime_tests.cpp)

## 1. 开发者接入时只需管理两类对象

创建一个 `VoiceRuntime`，共享执行后端和计算预算。每条音频流用 `open` 打开一个 `VoiceStream`。下面这条增益链只需要 CPU，校准值是示例占位，不代表测量结果。

```cpp
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;

VoiceRuntime engine(std::make_shared<CPUBackend>(), nullptr,
                    {{"gain/160", {20, 20}}});
Pipeline pipeline{"gain/160", [](const Backend&) {
  Chain nodes;
  nodes.push_back(std::make_unique<Gain>(0.5f));
  return nodes;
}};
StreamOptions options;
options.first_release = Clock::now() + 10ms;
options.budget = 50ms;
auto stream = engine.open(std::move(pipeline), options);
```

应用把任意长度的连续 PCM 交给 `push`，按时调用 `read`。流结束时调用 `finish`，继续读取直到 `Read::End`。[完整示例](../../../examples/voiceflow_core.cpp)分两次送入 80 和 170 个样本。M5 Pro 上独立链接的程序依次返回 160 和 90 个有效样本，起点分别为 0 和 160。输入为 0.5，输出为 0.25。

换模型时，适配器实现节点的规格、初始化、处理、必要的排尾与重置。节点工厂每次创建新的可写状态。需要共享模型权重时，应在工厂中按值捕获只读模型的共享指针。模型推理的工作线程与临时池由运行时管理。

## 2. 分层和所有权

```mermaid
flowchart TB
    app["调用方 · 提供音频位置和消费时钟"] --> stream["VoiceStream · 一条流一个句柄"]
    config["Pipeline · 签名与节点工厂"] --> stream
    stream --> io["StreamSession · 分帧、有界输入和独立历史"]
    io --> jobs["ComputeScheduler · 校准、排队与选路"]
    bg["BackgroundLane · 有限后台准入"] --> jobs
    jobs --> cpu["CPU 工作队列"]
    jobs --> metal["可选 Metal 工作队列"]
    cpu --> out["有界完成队列"]
    metal --> out
    out --> book["按流、代次、样本位置匹配"]
    book --> commit["截止时刻只交付一次"]
    stream -.-> fallback["默认静音或显式允许的对齐原声"]
    fallback --> commit
    book -.-> trace["独立观测队列"]
    commit --> app
```

| 范围 | 持有的资源 | 保证 |
| --- | --- | --- |
| `VoiceRuntime` | 后端、校准表、计算调度器、全局流 ID 与配额 | 每个子句柄持有资源引用。销毁入口对象后，已打开会话仍能完成工作 |
| `VoiceStream` | 交付预算、起点、代次、未消费窗口、回退策略与统计 | 每个已接受区间最多交付一次。窗口满时拒绝新输入，不覆盖尚未消费的音频 |
| `StreamSession` | 组帧余量、私有节点链、工作线程、临时内存池和结果队列 | 同一流按顺序推进，重置隔离旧任务。节点异常不会自动重试 |
| `Processor` | 单个模型或 DSP 的私有历史 | 只处理自己的数学计算与状态，不依赖音频设备、网络或页面 |
| `BackgroundLane` | 一条后台任务序列、一个在途结果 | 前后台配额独立。上一项未结束时返回 false，调用方决定是否稍后重试 |

通用层不引入 Hush 或 Agora 头文件。核心静态库包含基础 Tensor、CPU 算子、执行队列和音频时钟。Hush 的 ONNX 模型与保护逻辑留在[模型适配层](../../../include/runtime/voiceflow_hush.h)，网络回调桥保留为独立的可选目标。原有 `voiceflow.h` 继续兼容旧代码。

## 3. 一帧从哪里来，什么时候应该交付

- **音频契约。** 当前是 16 kHz、单声道、Float32，节点步长为 160 个样本。允许变块长，允许任意非零起始样本。位置不连续返回 `OutOfOrder`。缺口需要调用方显式 `reset`，不偷偷补零推进模型。
- **节点链。** `compile_plan` 在创建工作线程前检查节点数量、格式和延迟。支持 1 至 64 个串联节点，每个可声明零或一个步长的延迟，整条链的固有延迟为各节点之和。首帧占位不会被下游当成有效音频。
- **时间基准。** `first_release` 是第一个完整步长的计划可用时刻。第 i 个输出对应的样本位置为 `first_sample + 160 × i`，截止时刻为 `first_release + budget + 10ms × i`。延迟预算必须大于链固有延迟，并且能被未消费窗口容纳。
- **截止决策。** 到期前返回 `Pending`；到期后只接受键匹配且在截止前就绪的结果。没有合格结果默认输出静音并计入 `Missing`。只有显式开启 `AlignedInput` 才缓存并回退到对齐原声。过期的增强结果仅供观测，不补播。
- **尾部。** `finish` 将余下的部分帧连同有效长度送入链，再按上游到下游的顺序排空每个延迟节点。已排完的上游不会被额外推进。有效样本外的空间清零。即使输入还不足整条链的延迟，也能交还最后的有效区间。
- **可观测性。** 交付计数满足 `delivered = enhanced + fallback + missing`。独立的跟踪环满时淘汰最旧的观测并增加 `trace_dropped`，音频交付不依赖日志是否有人读取。

### 生命周期与失败路径

| 操作 | 返回结果 | 调用方动作 |
| --- | --- | --- |
| `push` | Accepted / Busy / Full / OutOfOrder / Closed | 只有 Accepted 才前移输入位置。Busy 或 Full 保留原块，不能在实时回调无限自旋 |
| `read` | Pending / Ready / End | Ready 时消费 `Packet.valid` 个样本；若调用方迟醒，按序取回已到期的交付决定 |
| `finish` | Accepted / Full / Closed | 满时等工作线程腾出空间再试。接受后禁止追加输入，直至 reset |
| `wait` | 工作线程空闲、超时或异常 | 只用于控制线程和离线排查。空闲不代表所有音频已交付 |
| `reset` | 新代次、新时钟与新样本位置 | 清除半帧、原声、交付窗口和观测。旧任务可结束，但不会回写新代次 |
| `metrics` | 当前代次交付计数、底层累计资源与队列统计 | 在串行 I/O 拥有者或已停止 I/O 时采集。底层处理统计跨 reset 累计 |

每条流由一个 I/O 拥有者串行调用 `push/read/poll_trace`，控制操作与其互斥。多条独立流可以并发。节点需要在返回前完成异步设备工作，不能从调度器的任务中等待同一个调度器。后台任务捕获的资源须存活到任务完成。应用应显式等待在途任务以取得异常。

## 4. 状态感知调度如何使用

运行时按模型、实现、精度和尺寸区分成本签名。校准表由调用方提供，未知签名会在打开链时拒绝。动态策略比较各路径的预计等待加预计执行时间，并利用实际完成时间更新执行成本。没有 Metal 后端时自动使用 CPU，强制 Metal 但缺少后端则明确报错。

调度器只给一个任务选择一条路径。音频层单独判断输出是否还可交付。即使模型算完时已经逾期，也不能随意丢弃它更新的历史。每个流或后台句柄最多保有一项在途计算，计算队列容量按两类最大句柄数之和预留。后台仍可能占用算力，配额隔离不保证实时期限。

当前可在线使用的是任务规模、内部队列和执行耗时反馈。TensorOps、Core ML、带宽压力探针仍是独立验证项。核心未宣称可以直接读取整机带宽，或按节点强制使用 ANE。

## 5. 验收与结果

验证仅在 M5 Pro Mac mini（24 GB，macOS 27.0）执行。没有启动 Agora 引擎、音频采集或网络回环。

- [纯 Runtime 测试](evidence/core-only.txt)通过 15 项。覆盖多延迟串联、变块长、短尾、非零样本起点、会话上限、重置、迟到、后台任务异常与析构、跟踪溢出等。[调度器测试](evidence/compute-only.txt)及[仅使用安装包的接入示例](evidence/standalone.txt)也已通过。
- [原有基础回归](evidence/regression.txt)通过 27 项、950 个检查。[流式回归](evidence/stream.json)和[真实权重内存检查](evidence/memory.txt)通过。
- [Hush 示例](../../../apps/voiceflow_demo.mm)已使用公开 `VoiceRuntime` 入口。两轮各包含三种场景，均核对逐帧时间线、实际后端、过期回退与最终交付音频。每组 1,037 个输出时刻、62 个后台批次，跟踪丢失为零。

| 场景 | 首轮 / 复跑回退帧 | 首轮 / 复跑 P99 | 走 Metal 的输出帧 |
| --- | ---: | ---: | ---: |
| 仅一条 CPU 队列 | 79 / 81 | 37.786 / 37.872 ms | 0 / 0 |
| 动态选路 | 6 / 10 | 29.622 / 29.723 ms | 60 / 60 |
| 动态选路加 40、80 ms 受控停顿 | 28 / 28 | 65.297 / 68.268 ms | 60 / 60 |

[首轮汇总](evidence/first.json) · [复跑汇总](evidence/second.json) · [首次逐帧记录](evidence/data-runs.json.gz) · [复跑逐帧记录](evidence/repeated-runs.json.gz)

固定合成输入按原速送入，交付预算 30 ms，前台与后台共用一条 CPU 队列。最大绝对样本差约 2.98 × 10⁻⁸。此结果只说明本次运行时集成对照，不能替代多线程基线、真实通话或主观质量验收。此前五轨页面是另一轮录制，保留其原始结果。

## 6. 构建与使用

仅构建核心、公开头文件、示例与契约测试。无需 Hush 权重、ONNX、网络 SDK、Metal 工具链或界面资源。

```bash
cmake -S . -B build-core -DVOICEFLOW_CORE_ONLY=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-core --parallel 4
cmake --install build-core --component VoiceFlowCore --prefix "$PWD/build-core/VoiceFlowCore"
```

已有 CMake 工程可在引入本项目后链接 `VoiceFlow::Core`。解压独立包后，在包内编译示例即可验证只使用公开头文件和静态库的接入方式。

```bash
clang++ -std=c++20 -O2 -Iinclude examples/voiceflow_core.cpp lib/libvoiceflow_core.a \
  -framework Foundation -o standalone_client
```

在指定 M5 Pro 上运行[核心验收脚本](../../../apps/run_runtime.sh)。单参数只跑核心，四参数增加 Hush 回归。后者使用完整构建目录，需要额外构建 `mini_runtime_tests`、`hush_memory_tests`、`voiceflow_tests` 和 `voiceflow_demo`，并准备 Python 3 标准库和本地权重。

```bash
bash apps/run_runtime.sh build-core/bin
bash apps/run_runtime.sh build-app/bin build-app/models/hush-real-model.tar.gz apps/resources new-runtime-results
```

本版仍限定线性 PCM 处理链，尚未覆盖任意采样率、多步长混合、分叉图与 VAD 事件输出。带模型的扩展需要链接 `mini_runtime`。历史 RTC 适配器如需单独使用，链接 `voiceflow_rtc_adapter`，不影响核心包。
