#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "runtime/voiceflow_stream.h"

namespace runtime::voiceflow {

// The factory creates fresh mutable state for each stream. Capture any shared
// immutable weights by value (e.g. shared_ptr). Its lifetime covers the chain.
struct Pipeline {
  std::string signature;
  std::function<Chain(const Backend&)> create;
};

struct RuntimeOptions {
  RoutingPolicy policy = RoutingPolicy::MinimizeCPU;
  std::size_t cpu_workers = 1;  // Fixed pool capacity, initially all active.
  std::size_t max_streams = 8;
  std::size_t max_background = 2;
  // Leave time for jitter and publishing results under MinimizeCPU.
  // This does not change the consumer's delivery clock.
  std::chrono::microseconds deadline_guard{1000};
  // Learn wall time even on pinned routes. Process CPU costs stay calibrated.
  bool online_costs = false;
};

enum class LateAction { Silence, AlignedInput };
struct StreamOptions {
  Time first_release{};  // planned release of first complete step; zero means now
  std::uint64_t first_sample = 0;
  std::chrono::milliseconds budget{30};
  std::size_t capacity = 12;
  LateAction late = LateAction::Silence;
  // Opt-in pruning for a one-hop processor that supports history-only steps.
  // Never relaxes the delivery clock or skips input. Disabled by default.
  bool fast_catch_up = false;
  // Independent bounded completion and trace buffers. This never changes
  // the number of input or delivery slots, nor a frame's deadline.
  bool route_deadlines = false;
  std::size_t observation_capacity = 0; // zero inherits capacity
};

struct Packet {
  Key key{};
  std::size_t valid = 0;
  Time deadline{};
  Delivery delivery{};
};
enum class Read { Pending, Ready, End };
struct StreamMetrics {
  Statistics processing{};
  std::uint64_t epoch = 0;
  std::size_t submitted_samples = 0, delivered = 0, enhanced = 0, fallback = 0, missing = 0;
  std::size_t late_results = 0, trace_dropped = 0, window_full = 0;
};

class VoiceRuntime;

// A single I/O owner serializes push/read/poll_trace. No locks are held while
// processing nodes. Finish/reset/wait/destruction are control-thread operations.
class VoiceStream {
 public:
  ~VoiceStream();
  VoiceStream(const VoiceStream&) = delete;
  VoiceStream& operator=(const VoiceStream&) = delete;
  std::uint64_t id() const;
  PipelinePlan plan() const;
  Push push(AudioBlock block);
  Push finish();  // no new input once accepted; drain through read() until End
  Read read(Time now, Packet& output);
  bool poll_trace(Result& result);  // completed work, including late results
  bool wait(std::chrono::milliseconds timeout);  // worker idle, not an audio clock
  void reset(Time first_release, std::uint64_t first_sample = 0);
  StreamMetrics metrics() const;  // control path, quiesce I/O before calling

 private:
  friend class VoiceRuntime;
  struct Impl;
  explicit VoiceStream(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Each signature must denote a distinct, CPU-pinned, state-equivalent
// implementation for 1, 2, 4 or 8 steps, in this order.
struct BackgroundBatch {
  std::array<std::string, 4> signatures;
  std::size_t steps = 8;
  std::chrono::microseconds quantum{10000};
};
struct BackgroundSlice {
  std::size_t offset, steps;
  double budget_us;  // quantum minus foreground reserve and guard, floored at 0
};
using RouteObserver = std::function<void(const RouteResult&)>;

// One independently ordered background sequence with at most one job in flight.
// Handle destruction waits for its outstanding task before releasing the lane.
class BackgroundLane {
 public:
  ~BackgroundLane();
  BackgroundLane(const BackgroundLane&) = delete;
  BackgroundLane& operator=(const BackgroundLane&) = delete;
  // The optional observer runs on retirement (wait or the next submission).
  bool try_submit(const std::string& signature, std::function<void(const Backend&)> work,
                  RouteObserver observe = {});
  // The same mutable state must be advanced once, in increasing offset order.
  // Each slice yields the lane. The observer runs on the coordinator after
  // each completed slice. Neither callback may re-enter this handle.
  bool try_submit_sliced(BackgroundBatch batch,
                         std::function<void(const Backend&, BackgroundSlice)> work,
                         RouteObserver observe = {});
  void wait();
  std::size_t completed() const;
 private:
  friend class VoiceRuntime;
  struct Impl;
  explicit BackgroundLane(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

class VoiceRuntime {
 public:
  VoiceRuntime(std::shared_ptr<const Backend> cpu, std::shared_ptr<const Backend> metal,
               CostTable costs, RuntimeOptions options = {});
  std::unique_ptr<VoiceStream> open(Pipeline pipeline, StreamOptions options = {}) const;
  std::unique_ptr<BackgroundLane> background() const;
  ServiceCost estimate(const std::string& signature) const;
  // Thread-safe. Changes admission and the next background slice budget
  // across all handles sharing this runtime. Existing tasks stay in place.
  void set_active_cpu_workers(std::size_t count);
  std::size_t active_cpu_workers() const;
 private:
  struct Resources;
  std::shared_ptr<Resources> resources_;
  friend class VoiceStream;
  friend class BackgroundLane;
};

}  // namespace runtime::voiceflow
