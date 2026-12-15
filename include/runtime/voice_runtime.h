#pragma once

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
  RoutingPolicy policy = RoutingPolicy::Adaptive;
  std::size_t cpu_workers = 1;
  std::size_t max_streams = 8;
  std::size_t max_background = 2;
};

enum class LateAction { Silence, AlignedInput };
struct StreamOptions {
  Time first_release{};  // planned release of first complete step; zero means now
  std::uint64_t first_sample = 0;
  std::chrono::milliseconds budget{30};
  std::size_t capacity = 12;
  LateAction late = LateAction::Silence;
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

// One independently ordered background sequence with at most one job in flight.
// Handle destruction waits for its outstanding task before releasing the lane.
class BackgroundLane {
 public:
  ~BackgroundLane();
  BackgroundLane(const BackgroundLane&) = delete;
  BackgroundLane& operator=(const BackgroundLane&) = delete;
  bool try_submit(const std::string& signature, std::function<void(const Backend&)> work);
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
 private:
  struct Resources;
  std::shared_ptr<Resources> resources_;
  friend class VoiceStream;
  friend class BackgroundLane;
};

}  // namespace runtime::voiceflow
