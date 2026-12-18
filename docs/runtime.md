# Hush 异步多流 API

在 Apple Silicon 上使用 C++20 链接 `mini_runtime`，包含 [hush_runtime.h](../include/runtime/hush_runtime.h)。调用方提供权重文件路径与每路 16 kHz 单声道 Float32 PCM。同一个调度器持续兼顾低延迟、低 CPU 与吞吐。能耗只作辅助观测。

```cpp
#include "runtime/hush_runtime.h"
using namespace runtime::voiceflow;

HushOptions options;
options.max_cpu_workers = 1;
options.max_batch_size = 32;
options.deadline = std::chrono::milliseconds(30);
HushRuntime engine(bundle_path, options);
auto stream = engine.openStream();
```

[可编译的双流示例](../examples/hush_stream.cpp)演示错峰输入和取帧。构建后运行 `build/bin/hush_stream build-app/models/hush-real-model.tar.gz`。此接口位于完整库。独立 VoiceFlowCore 只含不依赖模型的通用接口。

1. 每路由一个 I/O 所有者顺序调用。用 `push({start_sample, samples})` 提交连续样本，只有 `Accepted` 才推进位置。遇到 `Busy` 或 `Full`，重试未接收的原块。不要在声卡回调中自旋。断点应在控制线程用 `reset` 开启新代次。
2. `read(Clock::now(), packet)` 按输入样本位置和预算交付。未到期或发布竞争时返回 `Pending`，稍后再取。`finish()` 排尾，持续读到 `End`。仅消费 `packet.valid` 个样本。默认超时静音并计缺失，显式指定 `StreamOptions.late=LateAction::AlignedInput` 才回退到对应原声。
3. 无参开流继承运行时预算。传入 `StreamOptions` 时使用每流预算和起点。预算须长于 10 ms 分析延迟与保护余量之和，且放得进交付窗口。新入口始终考虑期限，不支持 fast_catch_up。析构、重置和 wait 会等待在途工作，应在控制线程执行。
4. `set_host_load({.gpu_busy=true})` 暂停新 GPU 提交，`set_host_load({})` 恢复。CPU 忙时优先卸载，内存忙时限制批量并停止主动等批。提示是全量替换。运行时还会观察队列、近期 CPU 与 GPU 墙钟时间和最早剩余预算。默认最多等批 800 µs，另留 1 ms 保护余量。该上限约束主动等批，系统唤醒和排队可能更久。
5. 每批先检查最早剩余预算。紧急时停止等待。若缩批能守住最早期限，就缩批并选择预计更快的设备。若连单路都赶不上，则保留可用 GPU 合批并推进旧状态。过期流占满整批时，最多用一半位置容纳本批仍预计能按时交付的其他流。两条路径都满足期限时优先减少工作线程 CPU 时间。按实际批量分别更新墙钟和线程 CPU 的平滑估计。启动值为成本预测，观测到相应批量后才有实测反馈。
6. `engine.metrics()` 中的 `catchup_batches`、`catchup_steps`、`catchup_gpu_batches` 分别统计成功处理的积压批次、模型步数和其中由 GPU 完成的批次。分类依据是调度时最早的一跳预计连单路都无法在预留保护时间后按时完成。一个积压批次可以含有仍可按时处理的行，计数包含首步和排尾。实际交付由每路的增强、回退、缺失计数衡量。见[过载恢复测试](heterogeneous/studies/overload.md)。
7. GPU 失败时先完成当批 CPU 接管。独立控制线程重建设备、核对数值，通过后才恢复新提交。
8. `metrics()` 提供设备状态、批次、执行步数、接管、拒收和恢复计数。`poll_trace()` 的 `route` 含批次号、批量、路径、决策原因及剩余时间。

在 M5 Pro 上，经过标定的实际批量可使用 FP32 TensorOps，调度器按剩余时间、成本与波动决定是否采用。默认最大批量为 32，覆盖 31、32 两档。更大的批量按宿主上限和标定表决定。查看 `Result.route.gpu_plan`、`gpu_us`、`batch_id` 和 `batch_size`，同一批内各流共享这些值，汇总时按批次去重。运行时的 `shader_batches`、`tensor_gru_batches`、`tensor_full_batches` 和 `tensor_recoveries` 分别统计实际提交和恢复。详见[GPU 计算分工](heterogeneous/studies/residency.md)。

**M5 Pro 的 GPU 执行范围**　运行时启动时先核对五层 GRU 的 Metal 输出，再校验完整路径。通过后，GPU 批次在一次提交中计算编码卷积、循环网络、解码卷积及频谱滤波。卷积、GRU 和滤波历史按流双缓冲驻留。通过 `engine.metrics().residency_batches[4]` 可读取完整路径成功执行的批次数，`gpu_batches` 统计所有成功 GPU 批次。其他设备或完整路径初始化未通过时保留五层 GRU 路径。详见[实测与复跑](heterogeneous/studies/residency.md)。

**迁移**　删除原 HushOptions 的 policy、prefer_low_cpu 和 allow_ane 设置。保留截止时间、工作线程、最大批量与 GPU 许可。`allow_gpu=false` 使用 CPU。ANE 继续留在独立诊断工具。错峰输入和设备故障的验证方法见[连续负载复测说明](../benchmarks/hush_system/README.md)。

# 接入 VoiceRuntime

[构建与测试](#构建与测试) · [最小示例](../examples/voiceflow_core.cpp) · [公开接口](../include/runtime/voice_runtime.h) · [流式契约](../include/runtime/voiceflow_stream.h)

## 一路音频的生命周期

通用入口默认采用 `RoutingPolicy::MinimizeCPU`，当两个设备都能满足期限且有 CPU 成本标定时，选择 CPU 开销较低的路径。只有 CPU 可用时直接执行。独立工程链接 `VoiceFlow::Core`。用一个 `VoiceRuntime` 共享工作线程和设备资源，用一个 `VoiceStream` 管理一条流。最小示例把 80、170 个样本送入半幅增益节点，正常排尾后得到有效长度为 160、90 的两帧。

1. **建流**。为每条流创建独立节点，输入为 16 kHz 单声道 Float32，每步 160 个样本。每个节点可声明零步或一步固有延迟。用同一单调时钟设置首帧起点和交付预算。
2. **输入**。同一流的 I/O 和控制操作串行执行。只有 `push` 返回 `Accepted` 才推进样本位置。遇到 `Busy` 或 `Full` 可在预算内重试原块。如果输入已经丢失，标记断点并重置，不能把新内容拼到旧时间位置。
3. **交付**。第 i 帧到期时间为首帧起点加 i × 10 ms 再加预算。调用 `read`，每个位置最多交付一次。默认超时静音并计缺失，显式选择 `AlignedInput` 才允许回退到原声。迟到增强结果不补播。
4. **停止或重置**。输入结束后调用 `finish`，继续读取直至 `End`，尾帧依据 `Packet.valid` 裁剪。`wait` 只等待工作线程。`reset` 为新片段分配新代次，隔离旧任务的写回。
5. **观测**。通过 `poll_trace` 和 `metrics` 区分结果就绪、实际取帧、回退与缺失。观测环满时计入 `trace_dropped`，出现丢记录时不据此声明全量验证成功。

## 模型与计算资源

[Hush 节点](../src/voiceflow_hush.cpp)依赖 `mini_runtime`。应用需保证只读模型的生命周期覆盖所有借用它的会话。每路独立保存两组卷积历史、五组 GRU 状态、频谱和合成历史。模型结构匹配时可使用 [HushPlan](../src/hush_plan.cpp)。切换后端时可在完整步长边界移交状态，重新进入匹配路径时恢复静态计划。

[计算调度器](../src/compute_scheduler.cpp)安排 CPU 与 Metal 任务。[投影调度器](../src/projection_router.cpp)在静态图内部为 DF 投影和 tanh 选择 CPU、Metal Shader、TensorOps 或 Core ML。设备忙或失败时可以只重算这段无状态子图。设备降级与音频回退分别计数。

[准入策略](../include/runtime/voice_admission.h)每 100 ms 读取预测成本、积压和前台结果。增减活跃 CPU 队列只影响新工作，旧队列继续排空。后台切片按可用余量选择 8、4、2 或 1 步，每片结束时重新让前台优先。`fast_catch_up` 默认关闭。输入完整且节点允许时，可裁剪已过期的输出分支，保留状态并修复末窗。

## 构建与测试

在 Apple Silicon Mac 上准备 CMake 3.20 或更新版本、支持 C++20 的 Xcode 工具链和 Python 3。在源码根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
cmake --build build --parallel 6
ctest --test-dir build --output-on-failure
python3 -B -m unittest discover -s tests -p 'test_*.py' -q
```

CMake 自动查找下方两个模型路径。缺少权重时只构建不依赖模型的目标。可按[模型来源](../apps/resources/THIRD_PARTY_NOTICES.md)准备权重，在配置时指定 `-DHUSH_MODEL_BUNDLE_PATH=/绝对路径/模型.tar.gz`。仅构建通用流式核心时使用 `-DVOICEFLOW_CORE_ONLY=ON`。

## 复现与打包

完成上述构建后，在 M5 Pro Mac mini 的源码根目录执行以下命令。用新的输出目录，避免覆盖已存证据。若配置了自定义模型路径，将 `model` 设为同一路径。

```sh
model="$PWD/build-app/models/hush-real-model.tar.gz"
if [ ! -f "$model" ]; then model="$PWD/../VoiceFlowStage.app/Contents/Resources/model.tar.gz"; fi
a=apps/resources/hush-demo-target.wav
b=apps/resources/hush-demo-background.wav
mkdir results
build/bin/voiceflow_routes "$model" "$a" "$b" > results/routes.json
python3 -B apps/voiceflow_routes_report.py results/routes.json > results/routes.html
build/bin/voiceflow_listen "$model" "$a" "$b" results/listen
build/bin/voiceflow_realtime "$model" "$a" "$b" --streams 2 --seconds 5 --scenario gap --energy --trace results/gap.jsonl > results/gap.json
python3 -B tests/verify_realtime.py results/gap.json results/gap.jsonl
app=build/bin/VoiceFlowStage.app/Contents/MacOS/VoiceFlowStage
"$app" --check-controls
"$app" --check-monitor-render "$PWD/results/audio"
"$app" --record-elastic > results/elastic.json
```

`--check-monitor-render` 使用软件时钟。用 `--check-monitor` 检查系统音频输出回调，用 `--check-mic` 检查合成音频经过采集会话和双轨解码的流程。

独立浏览器版以当前模型导出权重。最后三条命令使用 Node.js，浏览器交互测试另需 Playwright 和 Chrome。

```sh
build/bin/monitor_export "$model" "$a" "$b" results/graph
python3 -B apps/package_monitor.py results/graph results/VoiceFlow-Live.html
node tests/verify_monitor_graph.cjs results/graph
node tests/test_monitor_browser.cjs results/VoiceFlow-Live.html
node tests/test_showcase.cjs
```

构建 `VoiceFlowStage` 时，CMake 用[页面模板](../apps/voiceflow_showcase.html)、调度时间线、选路、诊断和实测报告生成 `build/showcase/index.html`，再将页面嵌入 App 并签名。只需离线回放时，可直接运行 `python3 -B apps/voiceflow_showcase.py --output build/showcase/index.html`，无需模型。完整交付通过 `bash apps/package_voiceflow_stage.sh build release` 生成。

## 1.5 的验收与复测

先看[过载恢复](heterogeneous/studies/overload.md)、[常驻推理与精度](heterogeneous/studies/residency.md)和[修复前官方执行器对照](heterogeneous/studies/apple-capacity.md)。以下命令保留独立的投影与设备实验，结果按各自条件解读。

[逐项报告](heterogeneous/gaps.html)保留原始 01～30 编号。历史结果来自 M5 Pro Mac mini。仓库保留演示页面、回放输入和关键结果。原始测量保存在实验机单独的输出目录。不同压力实验请分开计时。

### 接入四路径调度

在独立核心中包含 [device_scheduler.h](../include/runtime/device_scheduler.h)。按模型版本、输入布局、形状和精度注册工作负载，通过 `register_task` 获得句柄。成本表按 CPU、Metal Shader、TensorOps、Core ML 顺序提供，每项包含资格、服务时间和偏差，时间单位为微秒。每个会话自行维护 `DeviceCursor`，同一游标的调用需要串行。

`execute` 仅用于不同实现具有相同输入输出语义的无状态操作。回调返回前必须完成工作。失败时非 CPU 候选可以被隔离，重算只允许发生在尚未提交状态的子图内。Hush 在控制线程重新创建并验证失败设备。声流使用 [图分区检查](../src/graph_partition.cpp)识别受支持的投影与激活，不跨越有状态节点或具有多个数据消费者的边界。

### 复测关键实验

以下命令沿用本页前面的 model、a、b、app 和 results。额外的图分区和通用设备调度测试已加入 CTest。强制四条路径全部可用的测试需要支持 Metal 4 的设备。

```sh
cmake --build build --parallel 6 --target hush_transitions scheduler_cost
build/bin/hush_transitions "$model" "$a" "$b" > results/transitions.json
build/bin/scheduler_cost > results/scheduler-cost.json
build/bin/voiceflow_diagnostics "$model" "$a" "$b" > results/diagnostics.json
python3 -B apps/voiceflow_diagnostics.py results/diagnostics.json > results/diagnostics.html
"$app" --record-elastic > results/regular.json
"$app" --record-elastic --recovery-full > results/recovery-full.json
"$app" --record-elastic --recovery-fast > results/recovery-fast.json
"$app" --record-elastic --inject-gap > results/inject-gap.json
python3 -B tests/verify_dynamic_delivery.py results/regular.json results/recovery-full.json results/recovery-fast.json results/inject-gap.json
build/bin/voiceflow_realtime "$model" "$a" "$b" --streams 32 --seconds 3600 --precise-clock --energy > results/soak.json
python3 -B tests/verify_realtime.py results/soak.json
```

公开朗读音频来自 [LibriSpeech](https://www.openslr.org/12) 在 [librosa 示例数据](https://github.com/librosa/data/tree/main/audio)中的三段样本。按[清单](../benchmarks/hush_quality/corpus.json)中的来源与 SHA-256 准备同名 Ogg 文件。运行 `node benchmarks/hush_quality/decode_holdout.cjs speech` 会在 Chrome 断网解码成 16 kHz WAV，输出摘要。实际运行未把真人音轨加入交付包。

```sh
x=speech/5703-47212-0000.wav
y=speech/198-209-0000.wav
build/bin/voiceflow_holdout "$model" "$x" "$y" --seed 428763 --frames 240 --rounds 3 > results/holdout.json
python3 -B tests/verify_voiceflow_holdout.py results/holdout.json > results/holdout-summary.json
build/bin/voiceflow_pressure "$model" "$x" "$y" --frames 50 --rounds 3 > results/pressure.json
build/bin/voiceflow_energy "$model" "$a" "$b" --streams 32 --seconds 6 --rounds 2 > results/energy.json
build/bin/voiceflow_ane_batch "$model" "$a" "$b" --width 32 --seconds 3 --always-compensate > results/batch.json
```

第二组留出实验使用 3436 和 5703 两个样本，种子 87513，每轮 190 帧，两轮。对照使用相同标定，每轮重置各策略的在线学习值。压力子进程与前台单独计时。固定设备可能在另一轮发生抖动，因此配对误选代价是一项估计。

如需重录供电轨，先获得该机性能采样权限，再在另一个终端运行下列命令。待采样开始后再启动相应实验，采样必须覆盖整轮。CPU、GPU 和 ANE 的功耗是系统范围估计，进程能耗是另一个口径。功耗核验只选取完整落入测量区间且两端留有 120 ms 的样本。

```sh
sudo /usr/bin/powermetrics --samplers cpu_power,gpu_power,ane_power,thermal -b 0 -f plist -i 250 -n 570 | python3 -B benchmarks/hush_system/read_voiceflow_power.py --capture > results/energy.jsonl
python3 -B benchmarks/hush_system/read_voiceflow_power.py results/energy > results/energy-power.json
python3 -B tests/verify_device_energy.py results energy
```

可用 `python3 -B tests/verify_device_energy.py results energy` 复核已采集的同轮数据。验证 `batch` 和 `ane` 时，分别准备同名前缀的实验记录、`-power.json` 及 `.jsonl` 采样记录。用 `python3 -B apps/voiceflow_gap_report.py docs/heterogeneous/studies/gaps.md` 可将验收原文重新渲染为 HTML。

## 按需实验验收

日常测试和打包使用已发布的六个演示页面、调度回放和关键对照数据。运行 `python3 -B -m unittest discover -s tests -p 'test_*.py' -q` 不需要下载历史实验明细。需要复测时，把 Mac mini 的输出放在源码仓库外，保留每一轮独立目录。程序不会自动寻找以前的结果。

[验收脚本](../tests/run_acceptance.py)的第一个参数是本次采集的目录。投影选路使用根目录下的 `routes.json`，设备与音频专项使用 `gaps/` 下的文件。可以只验收新采集的一项。下面的示例使用前面生成的 `results/`。

```sh
python3 -B tests/run_acceptance.py results --only route_trace_and_exact_offline_replay
mkdir -p results/gaps
cp results/diagnostics.json results/transitions.json results/gaps/
python3 -B tests/run_acceptance.py results --only diagnostic_replay every_ordered_transition_and_requalification
python3 -B tests/run_acceptance.py --help
```

- 常用输入可用 `.json`、`.jsonl` 或同名 gzip 文件。行业对照需要同时提供 `industry.json` 汇总和 `industry.json.gz` 原始记录。
- 复核完整实验集时，省略 `--only`。额外加 `--check-pages` 会对比选路、逐帧诊断及行业对照的 HTML，仅适用于生成当前页面的同一轮记录。缺少指定输入、数据不一致或指标检查失败都会返回非零状态。
- 归档验收沿用原 M5 Pro 的实验条件。更换设备或改变负载参数时，可直接用上文的单项校验器检查本轮结果。TensorOps 协同实验默认使用内置选路表，只有[显式指定标定目录](../benchmarks/hush_system/README.md#tensorops-实验)时才校验原始标定数据。
