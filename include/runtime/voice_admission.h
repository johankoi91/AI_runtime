#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace runtime::voiceflow {

// Control-plane policy evaluated every 100 ms. Never evict an accepted stream
// just because a slow window or a new calibration reduced the current budget.
struct AdmissionDecision {
  int admitted, deferred, workers;
  bool constrained;
};

class VoiceAdmission {
 public:
  // Limits are an explicit host policy, not a hardware capacity prediction.
  VoiceAdmission(int workers, int streams, int steps_per_worker = 8)
      : maximum_(workers), slots_(streams), per_worker_(steps_per_worker) {
    if (workers < 1 || workers > 128 || streams < 1 || streams > 4096 ||
        steps_per_worker < 1 || steps_per_worker > 4096)
      throw std::invalid_argument("invalid admission limits");
  }

  AdmissionDecision update(int requested, double forecast_us, double p99_ms,
                           int backlog, bool missed) {
    if (requested<0 || !std::isfinite(forecast_us) || forecast_us<=0 ||
        !std::isfinite(p99_ms) || p99_ms<0 || backlog<0)
      throw std::invalid_argument("invalid admission observation");
    // Leave 30% of a ten-millisecond period to scheduling, jitter and other work.
    const int fit = static_cast<int>(std::clamp(7000. / forecast_us, 1., double(per_worker_)));
    const bool busy = missed || p99_ms>25 || backlog>=3;
    cooldown_ = busy ? 3 : std::max(0,cooldown_-1);
    const int ceiling = forecast_us>7000 ? 0 : std::min(slots_,fit*maximum_);
    const int target = std::min(requested,ceiling);
    current_ = std::min(current_,requested);
    if (!cooldown_ && current_<target) current_ = std::min(target,current_+4);
    int needed = std::clamp((current_+fit-1)/fit,1,maximum_);
    if (cooldown_) needed = maximum_;
    if (needed >= active_) {
      active_ = needed;
      quiet_ = 0;
    } else if (++quiet_ >= 5) {
      --active_;
      quiet_ = 0;
    }
    return {current_, requested-current_, active_, cooldown_>0 || current_>ceiling};
  }
 private:
  int maximum_, slots_, per_worker_;
  int current_ = 0, active_ = 1, quiet_ = 0, cooldown_ = 0;
};
}  // namespace runtime::voiceflow
