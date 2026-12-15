#pragma once

#include "runtime/voiceflow.h"

namespace runtime::voiceflow::rtc {

using Block = std::array<std::int16_t, hop>;
enum class OnLate { Silence, AlignedInput };
enum class Sent { Priming, Enhanced, Fallback, Muted, Stopped, Invalid, End };
struct Receipt {
  Sent sent = Sent::Stopped;
  Key source{}; // meaningful for Enhanced, Fallback and Muted
  bool needs_reset = false;
  bool output() const noexcept {
    return sent == Sent::Enhanced || sent == Sent::Fallback || sent == Sent::Muted;
  }
};
struct Counters {
  std::size_t captured = 0, enhanced = 0, fallback = 0, muted = 0;
  std::size_t stale = 0, busy = 0, skipped = 0;
};

// Single serialized, writable 16 kHz mono s16 callback. The session must
// belong exclusively to this adapter and outlive it. No concurrent control
// calls: first unregister/quiesce the callback, then start, finish or stop.
// The model may still be in flight. StreamSession fences it with an epoch.
class CaptureBridge final {
 public:
  CaptureBridge(StreamSession& session, std::uint64_t stream, std::size_t delay_ticks = 3,
                OnLate on_late = OnLate::Silence);
  CaptureBridge(const CaptureBridge&) = delete;
  CaptureBridge& operator=(const CaptureBridge&) = delete;

  // Control thread. start is also a discontinuity/reset, discarding old slots.
  std::uint64_t start();
  void stop();
  // Close input and enqueue the delayed model tail. If Busy or Full, retry
  // off the callback. drain remains usable even if a flush could not fit.
  Push finish();

  // Replace the current capture block in place with an earlier block or silence.
  // release is the planned arrival of this input on the same monotonic clock.
  // Each function consumes exactly one 10 ms callback slot on success.
  Receipt capture(std::span<std::int16_t> pcm, Time release) noexcept;
  Receipt drain(std::span<std::int16_t> pcm) noexcept;
  std::size_t delay_samples() const noexcept { return delay_ * hop; }
  Counters counters() const noexcept { return counters_; } // same thread or quiescent

 private:
  struct Slot {
    Key key{};
    Time deadline{};
    Block raw{};
    Result result{};
    bool available = false;
  };
  StreamSession& session_;
  const std::uint64_t id_;
  const std::size_t delay_;
  const OnLate policy_;
  static constexpr std::size_t capacity = 16;
  std::array<Slot, capacity> slots_{};
  std::uint64_t epoch_ = 0;
  std::size_t sent_ = 0, submitted_ = 0, clock_ = 0;
  bool running_ = false, draining_ = false, gap_ = false;
  Counters counters_;
  Push offer() noexcept;
  Receipt advance(std::span<std::int16_t> pcm) noexcept;
};
} // namespace runtime::voiceflow::rtc
