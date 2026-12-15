# 声流 Runtime · 第二轮验收

> 当前重点为[独立 Runtime 的接口、生命周期和验收](../runtime/README.md)。本页归档前一轮应用与硬件实验。无需执行 RTC 相关用例即可构建和验证核心层。

2026 年 12 月 15 日 · 赛前原型 · M5 Pro Mac mini，24 GB，macOS 27.0 · 上一版 `61540d1`

[五轨试听与逐帧回放](replay.html) · [Mac 实机截图](preview.png) · [RTC 回调接入](rtc.md) · [首轮数据](evidence/summary.json) · [复跑数据](evidence/repeat.json)

本次聚焦主讲保真、Core ML 精度、GPU 硬件证据和 RTC 回调。**两轮均为 15 项检查中 14 项通过。** 原始 Core ML 的 32 步配置仍然超差，单列为 T10b 负例。新补偿实现 T10c 在相同门槛下通过。未把这两种配置放入默认语音处理路径。

## 先听声音

在回放页从同一处依次播放“混合输入”“原始 Hush”“主讲保护”“最终交付”。最后一轨的橙色片段为逾期回退，使用时间对齐的混合输入。播放中切到“主讲参考”，可检查主讲人是否失真。四个非参考音轨都与同一段合成主讲对齐。第一版的四轨和数据可从提交 `61540d1` 查看。

| 受控过载样本 | 混合输入 | 原始 Hush | Hush 加保护 | 最终交付 |
| --- | ---: | ---: | ---: | ---: |
| 对主讲参考的 SI-SDR | 17.86 dB | 1.92 dB | 18.00 dB | 17.99 dB |

[SpeechGuard](../../../src/voiceflow.cpp)在模型输出与延迟一个步长的原声之间做因果混合。用每帧能量、近期峰值和模型对输入的改变量限制处理强度，在响亮语音出现时快速保护，在较安静的段落逐步放宽。推理不读取干净参考，也不依赖未来帧。重置时清除上一帧与增益历史。基础 Hush 接口默认关闭保护，演示程序与本地 RTP 用例显式开启。

[十组保真检查](evidence/quality.json)覆盖两段合成语音互换主次、单人、背景相对主讲 −24、−18、−12 和 0 dB。保护后各组均优于原始 Hush。单人样本由约 2.4、2.6 dB 提升至约 39.8、35.6 dB。混音保护结果通常接近输入，等音量时仍难分开两个说话人。**改善主要来自避免过度处理，不宜宣称模型已能稳定分离目标说话人。** 回退和保护都会保留部分原声，有背景隐私要求时不能直接使用此模式。

[信号路径参考](https://github.com/pulp-vision/Hush/blob/9f6414e91461a8f4bdf9840c0cdcdcb7da986339/native/weya_nc_build/vendor/deep_filter/src/tract.rs)中有通过混入原声限制衰减的机制。本次在框架层实现按当前帧变化的保护，保留原模型及其单独输出，便于同位置复核。

## 流式运行与恢复

每组 165,905 个样本、1,037 个交付时刻。按 10 ms 释放 160 个样本，预算 30 ms。每组在相同时间表下完成第二个 Hush 会话的 62 次八帧批处理。一条 CPU 队列，动态策略还可选一条 Metal 混合执行队列。逐帧耗时包含等待组窗、排队、执行和交接，未计入声卡和外网。

| 场景 | 首轮 / 复跑回退帧 | 首轮按时增强率 | 首轮 P99 | 走 Metal 的帧 | 队列峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定 CPU | 77 / 91 | 92.575% | 37.910 ms | 0 | 3 / 12 |
| 动态选路 | 7 / 12 | 99.325% | 29.780 ms | 60 | 2 / 12 |
| 动态选路加停顿 | 27 / 27 | 97.396% | 66.485 ms | 60 | 9 / 12 |

各组均无缺失。首轮在第 259 和 691 帧人为暂停处理 40 和 80 ms，第 266 和 704 帧起恢复连续十帧准时。新主链以顺序处理保证历史完整，T07 的裁剪与末窗修复仍为独立对照。和固定 CPU 相比，切换计算路径后的最大绝对样本差为 2.98 × 10⁻⁸。此处前台与后台共同争用一个 CPU 工作者，结论只适用于该负载。[多 CPU 工作者基线](../../compute-routing/README.md)中，四条 CPU 队列单独运行曾更快。

[流式接口](../../../include/runtime/voiceflow.h) · [原型实现](../../../apps/voiceflow_demo.mm) · [逐帧原始数据](evidence/runs.json.gz) · [框架验收](evidence/tests.json) · [恢复反例](evidence/recovery.json) · [回归](evidence/regression.txt) · [调度器](evidence/scheduler.txt) · [内存](evidence/memory.txt)

## Core ML 数值与代价

[卷积探针](../../../apps/voiceflow_coreml.mm)从真实 Hush 编码器提取 1×1 卷积和偏置，使用四组合成激活，以 float64 标量卷积为参考。逐元素标准为绝对差不超过 `0.003 + 0.005 × |参考值|`，每个配置计时 100 次。补偿模式将输入和权重各拆成六组有符号十六进制分量，把分量积交给一次扩大形状的 Core ML 卷积，再由 CPU 重组和加偏置。计时含拆解、预测、回读和合并。

| 32 步卷积 | 超差元素计数 | 最大绝对误差 | 中位耗时 |
| --- | ---: | ---: | ---: |
| 原始 CPU-only | 0 | 1.72 × 10⁻⁶ | 17.54 μs |
| 原始允许 ANE | 425 | 8.95 × 10⁻³ | 154.13 μs |
| 补偿后允许 ANE | 0 | 2.42 × 10⁻⁶ | 411.63 μs |

425 是重复测量中的超差次数。补偿后单步和 32 步的三种配置均通过，但卷积乘加量增加至 36 倍，性能不合算。模型计划偏好 Neural Engine 不能证明实际硬件命中。默认链路保留已验证的 CPU 与 Metal。[单步对照](evidence/coreml-1.json) · [32 步对照](evidence/coreml-32.json)

## Metal 与硬件证据

[独立 Metal 4 探针](../../../apps/voiceflow_metal.mm)比较 Accelerate、普通 Shader 和 MPP TensorOps，使用 FP16 输入、FP32 输出，对照常驻与显式复制、不同后台工作集。首轮 1024 阶常驻 TensorOps 空闲、小工作集、大工作集约为 301、304、356 μs。30 个条件下，加入已知后台工作集和数据驻留状态后，首轮 6 次改变选路、复跑 2 次，改变选择时各自中位耗时均下降。后台类型由实验给出，无法替代实际 DRAM 带宽计数器。

M5 Pro 公开计数器枚举仅返回 GPUTimestamp。本轮分别采样了两类路径，另生成四个有标签的阶段。可确认 GPU 任务执行和数值正确，无法通过时间戳认定具体使用了 GPU Neural Accelerator。远端当前没有可用 Xcode Instruments 工具链。具备工具链后在同一台 M5 Pro 执行下列命令，核对 Metal System Trace 中的 Neural Accelerator Utilization 与四个阶段的时序。该证据仍待采集。

```sh
xcrun xctrace record --template 'Metal System Trace' --output "$PWD/vf.trace" \
  --target-stdout "$PWD/vf-phases.json" --launch -- "$PWD/voiceflow_metal" --trace
```

[公开计数器](evidence/counters.json) · [带标签的对照阶段](evidence/phases.json) · [矩阵与压力数据](evidence/metal.json)

## RTC 实际覆盖范围

新增[录音回调桥](../../../include/runtime/voiceflow_rtc.h)和[可选 Agora IAudioFrameObserver 适配器](../../../include/runtime/voiceflow_rtc_agora.h)。首轮使用实际 SDK 头文件和测试宿主，回调将音频原位替换为对齐结果。真实 UDP 两端仅使用 127.0.0.1，传输 RTP/L16。320 个源帧中 308 帧增强、12 帧回退，回调耗时 P99 为 0.0077 ms。另有 3 个启动静音包，主动不发送 2 包，发出和收到各 321 包，接收端识别两个缺口。30 ms 流水线和 60 ms 接收缓冲独立于回调执行时间。

未启动商业引擎、加入真实频道、调用麦克风或扬声器。本地验证能覆盖 SDK 回调契约、UDP 收发、乱序防护中的帧序检查、过载和丢包，不代表真实通话验收。[接入方法](rtc.md) · [接口测试](evidence/agora.json) · [桥测试](evidence/rtc-tests.json) · [逐包记录](evidence/rtc-frames.csv) · [统计](evidence/rtc-summary.json)

## 构建与复现

开发机可构建 ARM64 目标。使用匹配版本的 Agora C++ SDK 时设置 `AGORA_HEADERS` 指向包含 IAgoraMediaEngine.h 的目录。SDK 头文件未随项目分发。不带 SDK 时使用通用 PCM 桥，跳过可选目标。

```bash
cmake -S . -B build-app -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DVOICEFLOW_AGORA_HEADERS="${AGORA_HEADERS:-}" \
  -DHUSH_MODEL_BUNDLE_PATH="$PWD/build-app/models/hush-real-model.tar.gz"
cmake --build build-app --parallel 4 --target VoiceFlow voiceflow_demo voiceflow_coreml \
  voiceflow_metal voiceflow_recovery voiceflow_tests voiceflow_quality voiceflow_rtc \
  voiceflow_rtc_tests mini_runtime_tests compute_scheduler_tests hush_memory_tests
if [[ -n "${AGORA_HEADERS:-}" ]]; then cmake --build build-app --target voiceflow_rtc_agora; fi
```

将二进制、完整 App、[固定模型](../../../README.md#构建带模型的完整-app-与工具)、两段 WAV、脚本和 HTML 模板放到 M5 Pro。以下验证仅在该机执行，使用 Python 标准库，可以通过环境变量 PYTHON 指定解释器。新输出目录必须不存在。

```bash
bash apps/run_voiceflow.sh build-app/bin build-app/models/hush-real-model.tar.gz apps/resources voiceflow-run
```

脚本先保存结果，再对原始 Core ML 超差保留退出码 2。两次原始测试均出现相同失败，补偿结果与之分开验收。报告和 App 是离线回放，内含合成语音，无需模型和网络。打包后经 M5 Pro 验签，WebKit 自检通过五轨解码、三组切换和异常帧定位。[页面自检](evidence/ui.json) · [应用自检](evidence/check-bundle.json)
