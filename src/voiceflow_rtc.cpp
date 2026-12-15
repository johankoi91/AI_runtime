#include "runtime/voiceflow_rtc.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace runtime::voiceflow::rtc {
namespace {
Receipt silence(std::span<std::int16_t> pcm, Sent reason) noexcept {
  std::fill(pcm.begin(), pcm.end(), 0);
  return {reason, {}};
}
} // namespace

CaptureBridge::CaptureBridge(StreamSession& session, std::uint64_t stream,
                             std::size_t ticks, OnLate on_late)
    : session_(session), id_(stream), delay_(ticks), policy_(on_late) {
  if (ticks < 2 || ticks >= capacity) throw std::invalid_argument("RTC delay must be 2..15 ticks");
}

std::uint64_t CaptureBridge::start() {
  epoch_ = session_.reset();
  sent_ = submitted_ = clock_ = 0;
  counters_ = {};
  gap_ = draining_ = false;
  running_ = true;
  return epoch_;
}

void CaptureBridge::stop() {
  running_ = false;
  epoch_ = session_.reset();
}

Push CaptureBridge::offer() noexcept {
  // A transient try_lock miss never advances the model's sample clock. Retry
  // the original data on the next callback, never wait here for the worker.
  if (gap_) return Push::Closed;
  for (std::size_t n = 0; n < capacity && submitted_ < counters_.captured; ++n) {
    const auto& item = slots_[submitted_ % capacity];
    PCM input{};
    for (std::size_t j = 0; j < hop; ++j) input[j] = item.raw[j] / 32768.0f;
    const auto status = session_.submit({item.key.sample, input});
    if (status == Push::Busy) ++counters_.busy;
    if (status == Push::Closed || status == Push::OutOfOrder) gap_ = true;
    if (status != Push::Accepted) return status;
    ++submitted_;
  }
  return Push::Accepted;
}

Push CaptureBridge::finish() {
  if (!running_) return Push::Closed;
  draining_ = true;
  const auto accepted = offer();
  return accepted == Push::Accepted ? session_.flush() : accepted;
}

Receipt CaptureBridge::advance(std::span<std::int16_t> pcm) noexcept {
  // All work is bounded by a fixed ring. poll() only attempts a try_lock.
  Result result;
  for (std::size_t n = 0; n < capacity && session_.poll(result); ++n) {
    const auto tick = result.key.sample / hop;
    auto& slot = slots_[tick % capacity];
    if (tick < sent_ || tick >= counters_.captured || result.key != slot.key ||
        result.valid != hop || result.ready > slot.deadline) {
      ++counters_.stale;
      continue;
    }
    slot.result = result;
    slot.available = true;
  }
  if (clock_++ < delay_) return silence(pcm, Sent::Priming);
  if (sent_ >= counters_.captured) return silence(pcm, Sent::End);
  const auto& slot = slots_[sent_++ % capacity];
  if (slot.available) {
    for (std::size_t j = 0; j < hop; ++j) {
      const float x = std::clamp(slot.result.samples[j], -1.f, 32767.f / 32768.f);
      pcm[j] = static_cast<std::int16_t>(std::lround(x * 32768.f));
    }
    ++counters_.enhanced;
    return {Sent::Enhanced, slot.key};
  }
  if (policy_ == OnLate::AlignedInput) {
    std::copy(slot.raw.begin(), slot.raw.end(), pcm.begin());
    ++counters_.fallback;
    return {Sent::Fallback, slot.key};
  }
  std::fill(pcm.begin(), pcm.end(), 0);
  ++counters_.muted;
  return {Sent::Muted, slot.key};
}

Receipt CaptureBridge::capture(std::span<std::int16_t> pcm, Time release) noexcept {
  if (!running_ || draining_) return silence(pcm, Sent::Stopped);
  if (pcm.size() != hop) {
    gap_ = true;
    auto r = silence(pcm, Sent::Invalid);
    r.needs_reset = true;
    return r;
  }
  // Save raw PCM before replacing the SDK-owned buffer. The playback delay is
  // shorter than the ring, so this cannot overwrite the next due sample.
  const auto tick = counters_.captured++;
  if (tick - submitted_ >= capacity) gap_ = true;
  auto& slot = slots_[tick % capacity];
  slot.key = {id_, epoch_, tick * hop};
  slot.deadline = release + std::chrono::milliseconds(10 * delay_);
  slot.available = false;
  std::copy_n(pcm.begin(), hop, slot.raw.begin());
  auto receipt = advance(pcm);
  offer();
  if (gap_) counters_.skipped = counters_.captured - submitted_;
  receipt.needs_reset = gap_;
  return receipt;
}

Receipt CaptureBridge::drain(std::span<std::int16_t> pcm) noexcept {
  if (!running_ || !draining_) return silence(pcm, Sent::Stopped);
  if (pcm.size() != hop) return silence(pcm, Sent::Invalid);
  if (sent_ == counters_.captured) return silence(pcm, Sent::End);
  auto receipt = advance(pcm);
  receipt.needs_reset = gap_;
  return receipt;
}
} // namespace runtime::voiceflow::rtc
