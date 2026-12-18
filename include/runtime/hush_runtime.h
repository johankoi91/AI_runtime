#pragma once
#include "runtime/voice_runtime.h"
#include <filesystem>
#include <array>

namespace runtime::voiceflow {
#ifdef __APPLE__
// Standalone Hush runtime for independent, asynchronous 16 kHz mono streams.
namespace detail { struct HushRuntimeProbe; }
struct HushOptions {
  std::size_t max_cpu_workers=1, max_streams=64, max_batch_size=32;
  std::chrono::milliseconds deadline{30};
  std::chrono::microseconds max_batch_wait{800}, deadline_guard{1000};
  bool allow_gpu=true;
  bool protect=true;
};
struct HostLoad {
  bool cpu_busy=false, gpu_busy=false, memory_busy=false;
};
struct HushMetrics {
  // Successful GPU batches: original, GRU states, + encoder, + decoder, full.
  std::array<std::uint64_t,5> residency_batches{};
  std::size_t streams=0, max_batch=0;
  std::uint64_t cpu_batches=0, gpu_batches=0, cpu_steps=0, gpu_steps=0;
  std::uint64_t deadline_dispatches=0, gpu_failures=0;
  std::uint64_t gpu_recoveries=0, gpu_takeovers=0, rejected_steps=0;
  std::uint64_t shader_batches=0, tensor_gru_batches=0, tensor_full_batches=0;
  std::uint64_t tensor_failures=0, tensor_recoveries=0;
  // A catch-up dispatch starts with a hop that even the fastest single
  // lane cannot finish inside its guarded budget. Counts include flushes.
  std::uint64_t catchup_batches=0, catchup_steps=0, catchup_gpu_batches=0;
  bool tensor_available=false;
  std::string tensor_status;
  bool gpu_available=false;
  std::string gpu_status;
};
class HushStream;
class HushRuntime {
 public:
  explicit HushRuntime(const std::filesystem::path& bundle, HushOptions options={});
  HushRuntime(const HushRuntime&)=delete;
  HushRuntime& operator=(const HushRuntime&)=delete;
  // The no-argument overload uses the runtime deadline and silences late output.
  std::unique_ptr<HushStream> openStream() const;
  std::unique_ptr<HushStream> openStream(StreamOptions options) const;
  void set_host_load(HostLoad load);
  HushMetrics metrics() const;
 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
  friend class HushStream;
  friend struct detail::HushRuntimeProbe;
};
class HushStream {
 public:
  HushStream(const HushStream&)=delete;
  HushStream& operator=(const HushStream&)=delete;
  ~HushStream();
  std::uint64_t id() const;
  // One serialized I/O owner per stream. Retry Busy/Full without advancing.
  Push push(AudioBlock block);
  Push finish();
  Read read(Time now, Packet& output);
  bool poll_trace(Result& result);
  bool wait(std::chrono::milliseconds timeout);
  void reset(Time first_release={}, std::uint64_t first_sample=0);
  StreamMetrics metrics() const;
 private:
  struct State;
  std::shared_ptr<HushRuntime::Impl> owner_;
  std::unique_ptr<State> state_;
  HushStream(std::shared_ptr<HushRuntime::Impl>, StreamOptions);
  friend class HushRuntime;
  friend struct detail::HushRuntimeProbe;
};
#endif
} // namespace runtime::voiceflow
