#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>

namespace runtime::voiceflow {

// Single worker owns the object and serializes all calls. The UI must obtain
// microphone permission before start(). Construction does not touch Core Audio.
class MicCapture {
 public:
  MicCapture();
  ~MicCapture();
  MicCapture(const MicCapture&) = delete;
  MicCapture& operator=(const MicCapture&) = delete;

  void start();
  // Immediately return up to dst.size() mono 16 kHz Float32 samples. Zero
  // means no samples yet. Preserve short reads when assembling 160-sample hops.
  // Device changes, stalls and overflows throw instead of concealing an audio gap.
  std::size_t read(std::span<float> dst);
  void stop();  // synchronous, idempotent, discards pending audio
  std::string device() const;
  double input_rate() const;  // device rate before sample-rate conversion

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace runtime::voiceflow
