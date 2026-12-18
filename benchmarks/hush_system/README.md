# M5 Pro 同步推理和资源实验

测试程序独立于 App。以下命令在含工作副本和已构建 Release 库的独立目录运行。设置 `HUSH_MODEL_BUNDLE`、`A`、`B` 指向原始模型包、主讲和背景 WAV。各组顺序运行，避免编译、识别或其他性能实验并行干扰。功耗采集用 macOS 系统工具，只读测量需要相应权限。

```bash
mkdir -p out
for name in synchronized pressure; do
  xcrun clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -Iapps -Iinclude \
    "benchmarks/hush_system/$name.mm" build/libmini_runtime.a -framework Foundation \
    -framework Accelerate -framework Metal -framework CoreML -lz -o "$name"
done
./synchronized "$HUSH_MODEL_BUNDLE" "$A" "$B" >out/switch.json
./pressure "$HUSH_MODEL_BUNDLE" "$A" "$B" >out/pressure.json
python3 benchmarks/hush_system/pressure_report.py out/pressure.json >out/pressure-summary.json
python3 benchmarks/hush_system/capacity.py build/bin/voiceflow_realtime out/final-capacity
python3 benchmarks/hush_system/capacity.py build/bin/voiceflow_realtime out/edge --edge
```

`pressure` 在独立程序中动态探测 IOReport 计数器。系统不提供有效字节读数时只解读工作负载写入量与复制吞吐。线程实际频率等于执行周期数除以活跃纳秒数。对比同轮、主要性能级与热状态相同、频率差不超过 5% 的配对，另留两轮核对预测。Mach、Metal 和分配器报告的字节可能重叠。

## 功耗

```bash
set -e
sudo -v
sudo -n powermetrics --samplers cpu_power,gpu_power,ane_power,thermal -i 200 -n 780 --format plist |
  python3 -u benchmarks/hush_system/read_voiceflow_power.py --capture >out/rails.jsonl &
sampler=$!
sleep 1
for n in 32 1 8; do
  ./synchronized "$HUSH_MODEL_BUNDLE" "$A" "$B" "$n" 4 3 >"out/sync$n.json"
done
build/bin/voiceflow_ane_batch "$HUSH_MODEL_BUNDLE" "$A" "$B" --width 32 --seconds 2 --rounds 2 --always-compensate >out/ane.json
wait "$sampler"
sudo -n powermetrics --samplers cpu_power,gpu_power,ane_power,thermal -i 200 -n 460 --format plist |
  python3 -u benchmarks/hush_system/read_voiceflow_power.py --capture >out/auto-rails.jsonl &
sampler=$!
sleep 1
for n in 1 8 32; do
  ./synchronized "$HUSH_MODEL_BUNDLE" "$A" "$B" "$n" 3 3 --auto >"out/auto$n.json"
done
wait "$sampler"
for base in sync1 sync8 sync32 ane auto1 auto8 auto32; do
  case "$base" in auto*) file=auto-rails.jsonl ;; *) file=rails.jsonl ;; esac
  ln -sf "$file" "out/$base.jsonl"
  python3 benchmarks/hush_system/read_voiceflow_power.py "out/$base" >"out/$base-power.json"
done
python3 benchmarks/hush_system/verify_energy.py out >out/report.json
```

三档固定策略轮换。第二次采样在向量化 CPU 和自动策略间交替。语音每 10 ms 到达，排空最后一帧后停止计时。每轮保护前后的 PCM 都对照独立通用 CPU。能耗按有效区间加权平均功率乘以整轮时长，再除以所有路的有效音频秒数。每段丢弃两端各 120 ms，功耗窗口不足会拒绝生成报告。

[同步实验摘要](../../docs/heterogeneous/evidence/gaps/synchronized.json)保留早期统计结果。复核新采集的数据时，向 `verify_energy.py` 传入本轮输出目录。容量复核使用 `capacity.py` 的 `--verify` 参数，自动识别与盲听另见 [语音评测](../hush_quality/README.md)。

## 低 CPU 对照

用同一编译方式生成 synchronized。按上面的功耗命令另开一组独立测量，使用 840 个采样窗口并保存到 cpu/rails.jsonl。按 1、8、32 路顺序运行以下四轮试验。每个档位 3 秒窗口，四种配置各占每一个顺序一次。

```bash
for n in 1 8 32; do
  ./synchronized "$HUSH_MODEL_BUNDLE" "$A" "$B" "$n" 3 4 --cpu-study >"cpu/trial$n.json"
done
# 等采样完成后对齐时间戳。
for n in 1 8 32; do
  ln -sf rails.jsonl "cpu/trial$n.jsonl"
  python3 benchmarks/hush_system/read_voiceflow_power.py "cpu/trial$n" >"cpu/trial$n-power.json"
done
python3 benchmarks/hush_system/verify_energy.py cpu --cpu-study
```

调用侧初始化 `PlannedCPU(nullptr, PlannedCPU::Transform::Fast)`，在控制线程构造 HushDFMetal 并调用 `enable_full()`，使用 `HushStreamSession::process_synchronized` 的 `BatchPolicy::MetalAllGRU`。会话之间不共享状态。

## 统一调度连续验收

在完整工程根目录使用同一 M5 Pro Release 静态库。默认运行连续 11 个阶段，每阶段 2 秒。CPU 对照禁用 GPU，故障只对统一调度注入。三轮使用相同的输入、相位和抖动种子。每次测量后离线打分，保存全部逐帧数据。

```bash
set -e
b=benchmarks/hush_system
mkdir -p series
xcrun clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -Iapps -Iinclude -Isrc \
    "$b/continuous.mm" build/libmini_runtime.a -framework Foundation \
    -framework Accelerate -framework Metal -framework CoreML -lz -o continuous
for r in 1 2 3; do
  modes="unified cpu"
  if [ "$r" = 2 ]; then modes="cpu unified"; fi
  for m in $modes; do
    flag=()
    if [ "$m" = cpu ]; then flag=(--cpu-only); fi
    ./continuous "$HUSH_MODEL_BUNDLE" "$A" "$B" 2000 "${flag[@]}" >"series/$r-$m.json"
    gzip -nf "series/$r-$m.json"
  done
  python3 "$b/verify_continuous.py" "series/$r-unified.json.gz" --compare "series/$r-cpu.json.gz"
done
python3 "$b/test_continuous_evidence.py" series/1-unified.json.gz
python3 "$b/continuous_report.py" series continuous.html
```

[连续负载摘要](../../docs/heterogeneous/evidence/milestones.json)保留三轮对照和 GPU 批量分布。重建逐阶段图表需要上述流程新生成的 `series/`。五个历史策略仅供内部测试，公开 HushOptions 不包含策略、设备故障注入或固定选路。

## TensorOps 实验

在 M5 Pro 上完成 Release 构建并启用测试后，从源码根目录执行。每次使用新的输出目录。协同实验默认使用源码中的[选路表](../../src/hush_m5_profile.inc)，直接比较自动选路与固定 Shader。

```sh
bash benchmarks/tensorops/run_cooperation.sh cooperation-results
```

如需重新标定，运行下列命令。可在第一条命令末尾追加前一节的 `series` 目录，统计实际 GPU 批量分布。第二条命令从 16 档 FP32 测量中生成候选表，保留源码中的原表。

```sh
bash benchmarks/tensorops/run.sh tensor-results
python3 -B benchmarks/tensorops/profile.py tensor-results > tensor-results/candidate.inc
diff -u src/hush_m5_profile.inc tensor-results/candidate.inc
```

如需在协同实验前严格核验选路表，传入标定目录作为第二个参数。脚本会重新生成候选表，逐字节比对源码中的表。目录错误、数据不完整或表中任一数值不同都会使实验提前退出。重新测量时耗时可能波动，建议先查看上面的差异。

```sh
bash benchmarks/tensorops/run_cooperation.sh verified-results tensor-results
```
