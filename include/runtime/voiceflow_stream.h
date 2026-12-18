#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "runtime/audio.h"
#include "runtime/backend.h"
#include "runtime/compute_scheduler.h"

namespace runtime::voiceflow {

using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
constexpr std::size_t hop = 160;
constexpr auto hop_period = std::chrono::milliseconds(10);
using PCM = std::array<float, hop>;

struct AudioBlock {
  std::uint64_t start_sample;
  std::span<const float> samples;  // copied on successful submission
  AudioFormat format{16000, 1};
};

struct StreamSpec {
  AudioFormat format{16000, 1};
  std::size_t step = hop;
  std::size_t delay_steps = 0;
};

// A node's spec is stable for its lifetime. A one-step node buffers the first
// input, returns the previous step on each later call, and emits its last
// pending step through finish(). No DSP state is shared by streams.
class Processor {
 public:
  virtual ~Processor() = default;
  virtual StreamSpec spec() const = 0;
  virtual void prepare() {}
  virtual void process(PCM& pcm, const Backend& backend, MemoryPool& pool) = 0;
  // Called only for a leading one-hop delay when both its current output
  // and the following overlap repair have expired. False must not advance
  // state. True consumes this input exactly once without producing audio.
  virtual bool advance_expired(const PCM&, const Backend&) { return false; }
  virtual bool finish(PCM&, const Backend&, MemoryPool&) { return false; }
  virtual void reset() = 0;
};

class Gain final : public Processor {
 public:
  explicit Gain(float multiplier);
  StreamSpec spec() const override { return {}; }
  void process(PCM&, const Backend&, MemoryPool&) override;
  void reset() override {}
 private:
  float multiplier_;
};

using Chain = std::vector<std::unique_ptr<Processor>>;

inline constexpr std::size_t max_pipeline_nodes = 64;
struct PipelinePlan {
  std::size_t delay_steps = 0;
  std::size_t node_count = 0;
};

// Inspects metadata only. Throws invalid_argument for an empty/oversized chain,
// a null node, or a spec other than 16 kHz mono, 160 samples, 0 or 1 step delay.
PipelinePlan compile_plan(const Chain& nodes);

struct Key {
  std::uint64_t stream, epoch, sample;
  bool operator==(const Key&) const = default;
};

struct Result {
  Key key{};
  std::size_t valid = 0;
  PCM samples{};
  Time enqueued{}, started{}, ready{};
  std::size_t depth = 0, pool_bytes = 0;
  RouteResult route{};
  // Both are diagnostic records. Neither contains deliverable audio.
  bool state_only = false, window_repaired = false;
};

struct Statistics {
  std::size_t high_water = 0, input_full = 0, output_full = 0, stale = 0;
  std::size_t queued = 0, workspace_peak = 0;
  bool active = false;
  std::size_t state_only = 0, window_repairs = 0;
};

enum class Push { Accepted, Busy, Full, OutOfOrder, Closed };

// Only submit() and poll() belong on the I/O path. They never wait for the
// model or allocate queue space. Retry an unaccepted block with the same
// position, or reset at a discontinuity. Each stream needs a unique id.
// Model, backends and scheduler must outlive the stream.
class StreamSession {
 public:
  StreamSession(std::uint64_t id, Chain nodes, ComputeScheduler& scheduler,
                const Backend& cpu, const Backend& metal, std::string signature,
                std::size_t capacity = 12, std::uint64_t first_sample = 0,
                std::size_t completion_capacity = 0);
  ~StreamSession();
  StreamSession(const StreamSession&) = delete;
  StreamSession& operator=(const StreamSession&) = delete;

  // Optional routing deadline of the step containing block.start_sample.
  // Further steps advance by hop_period, including across partial blocks.
  // Supply expiration only when the caller opts into pruning. It is the
  // hard output deadline, independent of prediction guards and queue delay.
  Push submit(AudioBlock block, std::optional<Time> first_deadline = {},
              std::optional<Time> expiration = {});
  bool poll(Result& output);
  Push flush();  // enqueue a tail marker, then drain with poll() or wait()
  std::uint64_t reset(std::uint64_t next_sample = 0);
  bool wait(std::chrono::milliseconds timeout);
  Statistics stats() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

enum class Outcome { Enhanced, Fallback, Missing };
struct Delivery {
  Outcome outcome = Outcome::Missing;
  PCM samples{};
};

// Call exactly once per audio interval at the consumer deadline. A result
// from a previous epoch or another sample interval cannot be replayed.
Delivery deliver(Key expected, Time deadline, const Result* output, const PCM* aligned_raw);

}  // namespace runtime::voiceflow
