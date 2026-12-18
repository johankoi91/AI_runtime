#pragma once
#include "runtime/device_scheduler.h"
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace runtime {
struct HushModel;
class SharedProjectionInput;
enum class ProjectionPath;
using ProjectionPolicy = DevicePolicy;
using ProjectionCursor = DeviceCursor;
enum class ProjectionLoad { Alone, Compute, Streaming };
struct ProjectionProfile {
  bool eligible = false;
  std::string reason, preference;
  double cold_us = 0, worst_error = 0;
  std::array<double,3> median_us{}, copied_us{};
  uint64_t shared_bytes = 0, copied_bytes = 0;
};
struct ProjectionRecord : DeviceDecision {
  double hardware_us = 0, handoff_us = 0;
  uint64_t copy_bytes = 0;
};
struct ProjectionTotals {
  std::array<uint64_t,4> routes{};
  uint64_t decisions = 0, switches = 0, degraded = 0, held = 0, copy_bytes = 0;
  double error_us = 0, decision_us = 0, execution_us = 0;
  ProjectionRecord last{};
};

// The DF projection and tanh form one stateless unit. The recurrent update
// preceding it is committed only once, even on a failed device execution.
// This router is shared by a model's sessions; each session owns its cursor.
class ProjectionRouter {
 public:
  explicit ProjectionRouter(const HushModel&, ProjectionPolicy = ProjectionPolicy::Automatic);
  ~ProjectionRouter();
  void set_policy(ProjectionPolicy);
  // Controlled traffic classification, never interpreted as a DRAM counter.
  void set_load(ProjectionLoad);
  void calibrate(ProjectionLoad); // control thread, before starting streams
  std::array<ProjectionProfile,4> profiles() const;
  ProjectionTotals totals() const;
  void clear_totals();
  void reset_learning();
  DeviceMemory scheduler_memory() const;
  // Rebuild and numerically recheck a failed device on the control thread.
  bool requalify(ProjectionPath path);
  void quarantine(ProjectionPath path);
  void execute(const float* x,const float* weights,float* scratch,const float* skip,
               float* out,ProjectionCursor& cursor,const SharedProjectionInput* shared=nullptr);
 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};
} // namespace runtime
