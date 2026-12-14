# 声流 Runtime · M5 Pro 原型验收

2026 年 12 月 15 日 · 赛前原型 · 基线 `8ce4557` · 分支 `codex/voiceflow-runtime`

[打开离线四轨回放](replay.html) · [查看实机截图](preview.png) · [报名与设计方案](../hackday.md) · [首轮数据](evidence/summary.json) · [复跑数据](evidence/repeat.json)

**这版可以展示的成果是实时语音链路的正确性、过载处理及可观测性。** 主链使用 Hush、独立增益节点和 CPU／Metal 计算路径。TensorOps 和 Core ML 以独立算子实验验证。本次全部测试与性能测量均在 Apple M5 Pro Mac mini（24 GB，macOS 27.0）运行。开发机编译了 ARM64 程序并打包。原型按实际开发时间归入赛前基础。

## 一分钟看懂演示

1. 在受控过载组选择“混合输入”，从开头播放，再切到“Hush 输出”和“主讲参考”。切换音轨保留当前位置。两位说话人均来自[已有合成素材](../../../apps/resources/README.md)，混合时背景目标电平为主讲的 −18 dB。
2. 点击“下一次停顿”，查看 40 ms 或 80 ms 注入点。此时声音继续按原速到达，处理线程积压。点“最终交付”听对应区间，橙色段是已经按时送出的原声。旧增强结果即使随后完成也不会补播。
3. 点击恢复点查看连续 10 帧按时增强的起始位置。在“固定 CPU”和“动态选路”间比较耗时、排队和实际路径。四轨始终来自过载组，另外两组切换的是测量记录。
4. 查看页尾自动验收和硬件诊断。结果包含一个保留的失败项，切勿将本次数据宣传为所有硬件均可无损互换。

## 实测与结论

前台按固定时钟每 10 ms 释放一帧，共 165,905 个样本、1,037 次交付，每次预算 30 ms。预算从该帧计划释放算起，包含 Hush 组窗的一帧延迟、排队、执行及结果交接，不含声卡和网络。中间约 60% 的时间同时提交第二个 Hush 会话的 8 帧批处理，三组都完成 62 项后台工作。每路实际使用独立历史。动态组和过载组允许使用 Metal，固定组和动态组使用相同的一条 CPU 工作队列。

| 场景 | 首轮回退 / 复跑回退 | 首轮按时增强率 | 首轮 P99 | 首轮走 Metal 的输出 | 首轮输入队列峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定 CPU | 73 / 73 | 92.960% | 37.795 ms | 0 | 3 / 12 |
| 动态 CPU／Metal | 8 / 10 | 99.229% | 29.866 ms | 60 | 2 / 12 |
| 动态选路加受控停顿 | 26 / 31 | 97.493% | 63.069 ms | 60 | 10 / 12 |

两轮均无缺失。首轮受控停顿发生在第 259 和 691 帧（从 0 编号），第 265 和 705 帧起恢复连续 10 帧准时。以注入帧结果就绪为观察起点，到首个稳定区间起始交付期限，分别为 23.0 和 66.6 ms。报告里的路径预测只覆盖所选计算任务，完整交付时间还包括组窗和调度交接。

**边界**　这是短时、固定 PCM、受控争用的实测，未采集麦克风、接入生产 RTC 或在同一链路运行 Whisper。单 CPU 对照有利于观察争用。此前[四工作线程的离线实验](../../compute-routing/README.md)中纯 CPU 更快，不能将这里的提升外推到所有负载。

**音质风险**　以合成主讲为参考，按固定时间对齐计算去均值 SI-SDR，首轮混合输入 17.86 dB，Hush 输出 1.92 dB，最终交付 1.34 dB。该样本中主讲保真下降。对主讲与 Hush 输出进行 ±400 样本的相关性排查，抽样相关峰在零偏移。单段结果不能代表所有客户场景。实际客户若不能接受回退时送出背景声，应禁用原声回退并明确缺失处置。

## 新增实现与验证范围

- [公共接口](../../../include/runtime/voiceflow.h)和[执行实现](../../../src/voiceflow.cpp)支持 16 kHz、单声道 Float32、样本位置、固定容量输入输出环形队列、每流独立线程与缓冲。每次成功提交后输入已复制。忙、容量不足、位置不连续和已关闭均明确返回。生产者不可在音频回调里循环等待。
- 第一个处理节点可声明一个步长的延迟。Hush 排空时额外推进一个零输入窗并裁齐有效样本。独立 DSP 节点使用单位增益或已知衰减。重置使旧代次失效，由同一工作线程安全地重建状态。音频线程通过有界接口取结果。演示程序为离线回放另存了完整轨迹，这部分随录音长度增长。
- [时钟驱动的 Mac 演示程序](../../../apps/voiceflow_demo.mm)真实执行 CPU 和 Metal，并使用原有计算调度器。过载时保留完整输入的顺序计算。T07 另用临时源码副本对照状态裁剪与合成窗修复，未把实验性裁剪混入主链。
- [框架用例](../../../tests/voiceflow_tests.cpp)和[恢复反例](../../../tests/voiceflow_recovery.cpp)检查变块长与排尾、增益、交错双流、在途重置、断流、队列溢出、禁用原声、内存与恢复首帧。T08 经过 12 轮预热和 96 轮重置，未见持续增长，仅代表短测。[实测用例](evidence/tests.json) · [恢复结果](evidence/recovery.json)
- [报告工具](../../../apps/voiceflow_report.py)核对每帧去向和四轨 PCM，生成自包含 HTML。标准 CPU 与混合路径的最大绝对样本差约为 3.73 × 10⁻⁸。旧版 27 项回归、950 个检查、调度器及真实模型内存测试均通过。[回归](evidence/regression.txt) · [调度器](evidence/scheduler.txt) · [内存](evidence/memory.txt) · [逐帧数据](evidence/runs.json.gz)
- [原生 Mac 查看器](../../../apps/voiceflow_player.mm)仅加载本地 HTML。内嵌报告随 App 打包，无需模型、网络或麦克风。M5 Pro 解包后通过本地签名检查及 WebKit 自检，四轨各解码出 165,905 个样本，三组切换和回退定位正常。自检不通过扬声器播放。[打包后自检](evidence/check-bundle.json)

## 硬件专项

**Metal 4。** [独立探针](../../../apps/voiceflow_metal.mm)在设备上编译普通 Shader 和 MPP TensorOps，使用 FP16 输入、FP32 输出，以扩展到 FP32 的 Accelerate 为参考。覆盖 128、384、448、512 和 1024 阶方阵、常驻共享缓冲与显式复制、空闲与两种后台工作集。首轮 1024 阶常驻 TensorOps 在三种条件下分别约为 302、305 和 359 微秒。没有专用硬件计数器证据，不能宣称 GPU Neural Accelerator 一定命中。

前三组校准后冻结选择，换随机输入，后三组比较只按尺寸与加入已知工作集、数据驻留方式的策略。30 个条件中首轮改变 7 次选择，复跑改变 2 次，改变选择时实测均更快。30 项中位数之和由 5,841.46 降至 5,469.63 微秒，复跑由 5,218.87 降至 5,179.71 微秒。总和是等权比较，未计入查表时间。实验预先给出后台类型，逻辑读写量不能当作 DRAM 带宽，尚不能证明对真实语音负载的带宽归因。[完整矩阵与压力数据](evidence/metal.json)

**Core ML。** [卷积探针](../../../apps/voiceflow_coreml.mm)使用 Hush 编码器的真实 1×1 权重与偏置、四组合成中间激活和双精度标量参考。单步三个配置均过门槛。32 步时 CPU 通过，允许 ANE 与系统自动配置各有 425 个重复测量输出元素超过预先设定的 `0.003 + 0.005 × |参考值|` 容差，最大绝对差约 0.00895。两种失败配置的计算计划偏好 Neural Engine，不代表已确认实际落点。保留失败、未放宽精度，禁止用于正式音频输出。[单步](evidence/coreml-1.json) · [32 步](evidence/coreml-32.json)

## 复现

打开回放无需构建。重新编译需要 macOS、支持 C++20 的 Apple clang、CMake、Core ML、Metal 与 WebKit SDK。编译可以在开发机完成。构建时使用仓库中已跟踪的 HTML，程序通过本地临时签名。

```bash
cmake -S . -B build-app -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHUSH_MODEL_BUNDLE_PATH="$PWD/build-app/models/hush-real-model.tar.gz"
cmake --build build-app --parallel 4 --target VoiceFlow voiceflow_demo voiceflow_coreml \
  voiceflow_metal voiceflow_recovery voiceflow_tests mini_runtime_tests compute_scheduler_tests hush_memory_tests
```

**仅在 M5 Pro 上运行以下验证。** 准备上述可执行程序及完整 App、[固定 Hush 模型](../../../README.md#构建带模型的完整-app-与工具)、两段 WAV、运行脚本和同目录下的报告模板与 Python 脚本。Python 只需要标准库。新输出目录须不存在。可通过环境变量 `PYTHON` 指定解释器。

```bash
bash apps/run_voiceflow.sh build-app/bin build-app/models/hush-real-model.tar.gz apps/resources voiceflow-run
```

完整脚本先保存诊断，再生成 `voiceflow-run/replay.html` 和截图。本次复跑在核心用例通过、Core ML 可选配置未通过时返回 2，便于自动化系统识别局限。返回 0 才代表所有配置通过。分支内仅归档合成语音、报告和测量记录，不包含模型权重、访问凭据或用户录音。
