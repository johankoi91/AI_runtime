# Hush 过载调度与积压恢复

2026 年 12 月 17 日，在 M5 Pro Mac mini、macOS 27.3 上以原生 arm64 Release 实测。

**三轮同机对照中，负载回落后恢复按时增强的时间中位数从 1,520 ms 降至 60 ms，缩短 96.1%。** 640 至 1,024 路持续 30 秒的测试均成功排空，后 20 秒全部按时。启动阶段仍有回退。

## 如何调度

- 按截止时间选取已就绪的流。同一路先提交前一步，再派发后一步。如果缩小批次能让最早一跳及时完成，保留原有缩批逻辑。
- 当单路最快路径都无法在预留余量内赶上时，停止主动等批。GPU 可用时保留已经就绪的批量，按顺序追赶模型历史。混合批次以仍有机会按时完成的最早前缀为约束。
- 当候选批已经全部过期，检查排在批次之外的流。最多一半位置可以交给预计仍能按时的流，最早积压的流也能持续推进。每批重新预测，恢复后无需宿主切换模式。
- GPU 忙、设备隔离和内存压力仍然生效。迟到音频不补播，卷积、GRU、滤波与主讲保护按原顺序继续更新。本轮软件就绪期限保持 30 ms。
- 每流预分配 8 KiB 的静态图临时工作区，允许按需扩展。设备历史分配从上次位置继续，复用空闲行，避免批量建流时反复改写已占用行的原子标记。

[调度实现](../../../src/hush_runtime.cpp) · [GPU 历史槽](../../../src/hush_df_metal.mm) · [监测指标](../../runtime.md) · [回归测试](../../../tests/hush_overload_tests.cpp)

## 同机对照

每轮持续 9 秒，分为各 3 秒的 128、768、128 路。峰值结束前 120 ms，宿主通过 `set_host_load` 声明 GPU 忙。回落时同时解除限制。该设置模拟宿主占用，未启动其他真实 GPU 工作。旧版和新版共用同一个驱动和输入，按旧新、新旧、旧新次序运行。

恢复时间从解除限制算到所有保留流开始连续 100 跳按时增强的时刻。以交付期限为基准，分辨率 10 ms，验证窗口长度 1 秒。恢复所需时间和排空全部历史的时间分别统计。

| 指标 | 旧版 | 新版 |
| --- | ---: | ---: |
| 三轮恢复时间 | 1,520 / 1,690 / 1,500 ms | 60 / 60 / 60 ms |
| 解除限制时待处理步数，含在途 | 7,146 / 7,233 / 7,217 | 7,091 / 7,126 / 7,067 |
| 单流最高积压步数 | 45 / 46 / 45 | 10 / 10 / 10 |
| 回落后输入的帧，三轮累计回退 | 58,831 | 842 |
| 全程累计回退，含 GPU 忙期间 | 87,477 | 29,361 |
| 进程 CPU 毫秒／音频秒，三轮中位数 | 1.264 | 0.832 |

另测每段 10 秒的 128 → 1,024 → 128 路。仅增减流时，整轮无回退。峰值最后 300 ms 额外声明 GPU 忙时，解除时有 25,651 步尚未完成，约 170 ms 后恢复。整轮回退 33,035 帧，回落后输入的帧中回退 1,698 帧，最后一秒全部按时。两组都没有音频缺失或乱序，首、中、尾三条保留流的推理输出与 CPU 参考逐样本比较，最大绝对差低于 1.42 × 10⁻⁶。

## 30 秒持续负载

每档一次，提前建立独立会话，均匀错开输入。CPU 时间以进程 CPU 毫秒／有效音频秒表示。延迟从计划释放算到结果就绪，包括迟到结果。最后两列按输入时刻分段。

| 同时活跃流 | 按时增强 | CPU | 就绪 P99 | 就绪 P99.9 | 前 10 秒回退 | 后 20 秒回退 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 99.7824% | 0.708 | 11.24 ms | 37.95 ms | 4,177 | 0 |
| 768 | 100% | 0.696 | 11.26 ms | 23.89 ms | 0 | 0 |
| 896 | 99.5989% | 0.646 | 11.31 ms | 61.40 ms | 10,782 | 0 |
| 1,024 | 99.4951% | 0.657 | 11.34 ms | 80.31 ms | 15,510 | 0 |

[旧版容量测试](apple-capacity.md)在 640 路只有 160 帧按时，768 路只有 400 帧按时。新版相同档位分别有 1,915,823 和 2,304,000 帧按时。启动结果存在波动，不能据此承诺 1,024 路全程无回退或数小时稳定容量。

统一使用随包的两段合成音频，16 kHz 单声道，每 10 ms 送入 160 个采样。单推理工作线程、批量上限 128，显式上调并发数及观测队列容量以留存全部滞后结果。正式接口仍默认最多 64 路，每批 32 路。[公开接口](../../runtime.md)默认在超时时输出静音并计为缺失。基准和[原生实时增强页](../../../apps/voiceflow_monitor.mm)显式启用对齐原声回退。回退计入已交付帧，单独统计，不计入按时增强。

## 复核

[对照汇总](../evidence/overload/summary.json) · [旧版](../evidence/overload/recovery-old.jsonl) · [新版](../evidence/overload/recovery-new.jsonl) · [1,024 路升降](../evidence/overload/spikes.jsonl) · [固定负载](../evidence/overload/capacity.jsonl) · [CTest](../evidence/overload/ctest.txt) · [单、双工作线程追赶回归](../evidence/overload/regression.txt)

```sh
python3 -B benchmarks/hush_system/verify_recovery.py docs/heterogeneous/evidence/overload --verify
cmake --build build --target hush_recovery hush_overload_tests hush_residency -j 8
ctest --test-dir build -R hush_overload_tests --output-on-failure
model=build-app/models/hush-real-model.tar.gz
if [ ! -f "$model" ]; then model=../VoiceFlowStage.app/Contents/Resources/model.tar.gz; fi
a=apps/resources/hush-demo-target.wav
b=apps/resources/hush-demo-background.wav
build/bin/hush_recovery "$model" "$a" "$b" 128 768 9 120 128
build/bin/hush_recovery "$model" "$a" "$b" 128 1024 30 300 128
build/bin/hush_residency --capacity "$model" "$a" "$b" 1024 3000 128
```

旧版数据由同一个 recovery.cpp 链接修复前的 mini_runtime 和配套头文件产生。新版本无须打开任何业务侧开关。
