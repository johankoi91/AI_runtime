#include "runtime/voiceflow_hush.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace runtime::voiceflow {

void SpeechGuard::apply(const PCM& dry, PCM& wet) {
  double power = 0, residual = 0;
  for (std::size_t i = 0; i < hop; ++i) {
    power += double(dry[i]) * dry[i];
    const double diff = double(wet[i]) - dry[i];
    residual += diff * diff;
  }
  // A slowly decaying speech level sets the scale for quieter intervals.
  // Bound the RMS change made to strong speech. Quiet gaps allow a larger
  // suppression. No clean reference or future frame is used by the limiter.
  const float rms = std::sqrt(power / hop);
  peak_ = std::max(peak_ * .995f, rms);
  const float ratio = rms / std::max(peak_, 1e-6f);
  const float quiet = std::clamp((.16f - ratio)/.10f, 0.f, 1.f);
  const float limit = .035f + .80f * quiet;
  const float change = std::sqrt(residual / (power + 1e-14));
  const float target = std::min(.90f, limit / std::max(change, 1e-6f));
  // Cap the change immediately on speech onset, then release gradually.
  const float end = target < mix_ ? target : mix_ + .45f * (target - mix_);
  const float start = std::min(mix_, target);
  for (std::size_t i = 0; i < hop; ++i) {
    const float blend = start + (end - start) * (i + 1) / hop;
    wet[i] = dry[i] + blend * (wet[i] - dry[i]);
  }
  mix_ = end;
}

Hush::Hush(const HushModel& model, const Backend& initial, bool protect,
           std::function<void(const PCM&)> observe_model)
    : session_(model, initial), protect_(protect), observe_model_(std::move(observe_model)) {
  if (model.config.hop_size != hop || model.config.fft_size != 2 * hop ||
      model.config.sample_rate != 16000)
    throw std::invalid_argument("VoiceFlow requires 16kHz 320/160 Hush");
}

void Hush::process(PCM& samples, const Backend& backend, MemoryPool& pool) {
  const PCM current = samples;
  session_.set_backend(backend);
  const auto result = session_.process_audio(
      AudioFrame::mono_16k({samples.begin(), samples.end()}), "feat_erb", "feat_spec",
      "m", backend, pool);
  if (result.sample_count() != hop) throw std::runtime_error("invalid Hush output size");
  std::copy_n(result.samples().begin(), hop, samples.begin());
  if (pending_ && observe_model_) observe_model_(samples);
  if (pending_ && protect_) guard_.apply(previous_, samples);
  previous_ = current;
  pending_ = true;
}

bool Hush::advance_expired(const PCM& samples, const Backend& backend) {
#ifdef __APPLE__
  // Both the speech guard and a recorder need the actual synthesized audio.
  if (!pending_ || protect_ || observe_model_) return false;
  session_.set_backend(backend);
  if (!session_.uses_static_plan()) return false;
  session_.advance_history(AudioFrame::mono_16k({samples.begin(), samples.end()}));
  ++session_.frame_index_;
  previous_ = samples;
  return true;
#else
  (void)samples;
  (void)backend;
  return false;
#endif
}

bool Hush::finish(PCM& samples, const Backend& backend, MemoryPool& pool) {
  if (!pending_) return false;
  samples.fill(0);
  process(samples, backend, pool);
  pending_ = false;
  return true;
}

void Hush::reset() {
  session_.reset();
  guard_.reset();
  previous_.fill(0);
  pending_ = false;
}

Chain hush_chain(const HushModel& model, const Backend& initial, std::optional<float> gain) {
  Chain nodes;
  nodes.emplace_back(std::make_unique<Hush>(model, initial));
  if (gain) nodes.emplace_back(std::make_unique<Gain>(*gain));
  return nodes;
}

}  // namespace runtime::voiceflow
