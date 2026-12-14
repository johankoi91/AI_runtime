#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <unordered_map>

namespace runtime {

enum class ComputePath { CPU, Metal };
enum class RoutingPolicy {
  CPUOnly, MetalOnly, FastestIsolated, RoundRobin, Weighted, EarliestFinish, Adaptive
};

// An exact workload signature identifies a model, precision, and shape.
// Times must include all copies, device synchronization and output materialization.
struct ServiceCost {
  double cpu_us;
  double metal_us;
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
};

// One or more CPU workers plus one serial Metal worker. CPU callbacks can
// execute concurrently and must use private scratch space. A callback
// must finish all asynchronous device work before returning. Its captured
// resources must outlive the future's completion. Never wait on this scheduler
// from a callback. Stream ids identify mutable sessions, not CPU/GPU lanes.
class ComputeScheduler {
 public:
  ComputeScheduler(CostTable calibration, RoutingPolicy policy = RoutingPolicy::Adaptive,
                   std::size_t capacity = 64, std::size_t cpu_workers = 1);
  ~ComputeScheduler();
  ComputeScheduler(const ComputeScheduler&) = delete;
  ComputeScheduler& operator=(const ComputeScheduler&) = delete;

  // Reject unknown shapes and overlapping calls on the same stateful stream.
  // A failed callback is reported through the future and is never replayed.
  std::future<RouteResult> submit(std::uint64_t stream, const std::string& signature,
                                  std::function<void(ComputePath)> work);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace runtime
