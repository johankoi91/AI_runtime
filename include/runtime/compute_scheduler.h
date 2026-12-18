#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace runtime {

enum class ComputePath { CPU, Metal };
enum class RoutingPolicy {
  CPUOnly, MetalOnly, FastestIsolated, RoundRobin, Weighted, EarliestFinish, Adaptive,
  MinimizeCPU
};

// An exact workload signature identifies a model, precision, and shape.
// Times must include all copies, device synchronization and output materialization.
struct ServiceCost {
  double cpu_us;    // elapsed time on CPU
  double metal_us;  // elapsed time on the Metal path
  // Isolated process CPU time on each path. Supply both or leave both zero.
  double cpu_process_us = 0;
  double metal_process_us = 0;
  // Register only accuracy- and state-validated paths. Set false to pin this
  // signature to the CPU reference, even under MetalOnly.
  bool metal_eligible = true;
};
using CostTable = std::unordered_map<std::string, ServiceCost>;

struct RouteResult {
  ComputePath path;
  std::size_t worker;    // CPU lane index, or cpu_workers for Metal
  ServiceCost service_us;
  ServiceCost backlog_us;
  double decision_us;
  double wait_us;       // time from enqueue to the start of the callback
  double execution_us;  // synchronous callback duration
  double total_us;      // submission to output ready
  std::optional<double> remaining_us;  // at route selection, after any guard
  std::size_t batch_size=1;
  std::uint64_t batch_id=0;
  const char* gpu_plan="none"; // immutable, actual plan of the completed hop
  double gpu_us=0;
  const char* reason="single";  // static lifetime; never holds user input
};

// One or more CPU workers plus one serial Metal worker. CPU callbacks can
// execute concurrently and must use private scratch space. A callback
// must finish all asynchronous device work before returning. Its captured
// resources must outlive the future's completion. Never wait on this scheduler
// from a callback. Stream ids identify mutable sessions, not CPU/GPU lanes.
class ComputeScheduler {
 public:
  // Opt in to robust online wall-time estimates for every policy, including
  // fixed routes. Otherwise only Adaptive and MinimizeCPU update their EWMA.
  ComputeScheduler(CostTable calibration, RoutingPolicy policy = RoutingPolicy::Adaptive,
                   std::size_t capacity = 64, std::size_t cpu_workers = 1,
                   bool online_costs = false);
  ~ComputeScheduler();
  ComputeScheduler(const ComputeScheduler&) = delete;
  ComputeScheduler& operator=(const ComputeScheduler&) = delete;

  // Initially all cpu_workers accept work. Change the eligible prefix for
  // future submissions, keeping queued work and the Metal lane index intact.
  // Thread-safe. Counts outside [1, cpu_workers] throw invalid_argument.
  void set_active_cpu_workers(std::size_t count);
  std::size_t active_cpu_workers() const;

  // Thread-safe snapshot. Process CPU costs remain the isolated calibration.
  // As for submit(), an unknown signature throws invalid_argument.
  ServiceCost estimate(const std::string& signature) const;

  // Reject unknown shapes and overlapping calls on the same stateful stream.
  // A failed callback is reported through the future and is never replayed.
  // MinimizeCPU selects the lower process CPU cost when both paths fit the
  // deadline. Otherwise it uses earliest finish, including for overdue work.
  // Each lane runs foreground ahead of queued background work, FIFO within
  // each priority. A running callback is never preempted.
  // Optional sample filter runs after successful work, outside the lock
  // and timed interval. False excludes only this observation from learning.
  std::future<RouteResult> submit(std::uint64_t stream, const std::string& signature,
                                  std::function<void(ComputePath)> work,
                                  std::optional<std::chrono::steady_clock::time_point> deadline = {},
                                  bool background = false,
                                  std::function<bool()> accept_timing = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace runtime
