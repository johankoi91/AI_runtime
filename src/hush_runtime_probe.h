#pragma once
// Internal controls for reproducible comparisons. Not a deployment API.
#include "runtime/hush_runtime.h"
namespace runtime::voiceflow::detail {
enum class Experiment { Unified, Adaptive, LowLatency, LowCPU, LowPower, HighThroughput };
struct HushRuntimeProbe {
  static void residency(HushRuntime&,unsigned level);
  static void hold(HushRuntime&,bool); // gate new work in deterministic tests only
  static void baseline(HushRuntime&, Experiment); // before opening any streams
  static void shader_only(HushRuntime&); // comparison, before opening streams
  static void fail_next_tensor(HushRuntime&);
  static void fail_next_gpu(HushRuntime&);
  static RouteResult first_step(const HushStream&);
};
}
