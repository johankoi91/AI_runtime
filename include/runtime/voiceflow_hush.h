#pragma once

#include <functional>
#include <optional>

#include "runtime/hush_session.h"
#include "runtime/voiceflow_stream.h"

namespace runtime::voiceflow {

// Causal dry/wet limiter for near-field speech. Never enable it where the
// original mixture must not reach the listener (e.g. background privacy).
class SpeechGuard {
 public:
  void apply(const PCM& aligned_input, PCM& wet);
  void reset() { *this = {}; }
 private:
  float peak_ = 0;
  float mix_ = 0;
};

class Hush final : public Processor {
 public:
  Hush(const HushModel& model, const Backend& initial, bool protect = false,
       std::function<void(const PCM&)> observe_model = {});
  StreamSpec spec() const override { return {{16000, 1}, hop, 1}; }
  void process(PCM&, const Backend&, MemoryPool&) override;
  bool advance_expired(const PCM&, const Backend&) override;
  bool finish(PCM&, const Backend&, MemoryPool&) override;
  void reset() override;
 private:
  HushStreamSession session_;
  bool pending_ = false;
  bool protect_;
  PCM previous_{};
  SpeechGuard guard_;
  std::function<void(const PCM&)> observe_model_;
};

Chain hush_chain(const HushModel&, const Backend&, std::optional<float> gain = 1.0f);

}  // namespace runtime::voiceflow
