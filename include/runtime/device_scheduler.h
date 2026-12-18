#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <functional>

namespace runtime {
// All timings in microseconds from the caller's monotonic clock.
// A CPU call uses the already assigned foreground worker. Both GPU paths
// share one reservation. Core ML device placement is determined by macOS.
enum class DevicePath : unsigned { CPU, Metal, TensorOps, CoreML };
enum class DevicePolicy { Automatic, CPU, Metal, TensorOps, CoreML, RoundRobin,
                          QueueOnly, PressureOnly, NoHysteresis, NoTransfer };
struct DeviceCost {
  bool eligible = false;
  double service = 0, deviation = 0;
};
using DeviceCosts = std::array<DeviceCost,4>;
struct DeviceDecision {
  unsigned requested=0,executed=0,load=0;
  std::array<double,4> forecast{};
  double decision_us=0,elapsed_us=0,transition_us=0;
  bool degraded=false,held=false;
};
struct DeviceCursor {
  unsigned previous=0;
  std::uint64_t steps=0;
};
struct DeviceBudget {
  double remaining_us=0; // zero means no deadline
  unsigned pressure=0;
  DevicePolicy policy=DevicePolicy::Automatic;
  // A workload can keep a device available for qualification experiments
  // while excluding it from normal service.
  unsigned allowed_paths=0xf;
};
// Carries a stream's absolute deadline only during a synchronous callback.
// Scopes nest and are isolated between CPU workers.
class DeviceDeadline {
  using Time=std::chrono::steady_clock::time_point;
  inline static thread_local std::optional<Time> current_;
  std::optional<Time> old_;
 public:
  explicit DeviceDeadline(std::optional<Time> d) : old_(current_) { current_=d; }
  ~DeviceDeadline(){current_=old_;}
  DeviceDeadline(const DeviceDeadline&)=delete;
  static double remaining_us(){
    if(!current_)return 0.;
    const double t=std::chrono::duration<double,std::micro>(*current_-std::chrono::steady_clock::now()).count();
    return t>0?t:-1.;
  }
};
struct DeviceMemory {
  std::size_t scheduler_bytes=0, signature_bytes=0, profiles=0;
};
// Register a workload before streaming. All four callbacks must represent
// the same stateless operation. A false return discards the candidate output,
// invalidates the candidate for this signature and retries only on CPU.
class DeviceScheduler {
 public:
  using Handle=std::size_t;
  using Work=std::function<bool(DevicePath)>;
  DeviceScheduler();
  ~DeviceScheduler();
  DeviceScheduler(const DeviceScheduler&)=delete;
  Handle register_task(std::string signature, const DeviceCosts&);
  void calibrate(Handle, unsigned pressure, const DeviceCosts&);
  void set_transition(Handle, DevicePath from, DevicePath to, double extra_us);
  void reset_learning(Handle);
  void quarantine(Handle,DevicePath);
  bool requalify(Handle,DevicePath,const std::function<bool()>& probe);
  bool eligible(Handle,DevicePath) const;
  DeviceMemory memory() const;
  DeviceDecision execute(Handle, DeviceCursor&, DeviceBudget, const Work&);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace runtime
