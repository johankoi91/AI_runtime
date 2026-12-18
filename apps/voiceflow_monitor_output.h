#pragma once

#include "runtime/voiceflow_stream.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace runtime::voiceflow {

// One control thread owns the handle and serializes all public calls. Each
// push offers exactly 10 ms of mono 16 kHz Float32. Preloading is supported.
// The device callback is the sole consumer. Stop is final and idempotent.
class MonitorOutput {
 public:
  explicit MonitorOutput(bool muted, bool render_check=false);
  ~MonitorOutput();
  MonitorOutput(const MonitorOutput&) = delete;
  MonitorOutput& operator=(const MonitorOutput&) = delete;

  bool push(const PCM& samples);  // false if all 12 slots are occupied or stopped
  void start();
  void stop();
  std::uint64_t consumed() const;  // valid frames past the output queue clock
  std::uint64_t underruns() const; // silence buffers inserted due to starvation
  std::size_t queued() const;      // accepted frames, including device buffers
  void check() const;              // report setup, device and callback errors
  const std::vector<float>& rendered_samples() const; // software check only, after stop()

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace runtime::voiceflow
