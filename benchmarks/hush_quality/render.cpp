// All external ASR and listening-test logic stays outside the runtime.
#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace runtime;
using namespace runtime::voiceflow;

extern "C" int render_hush(const char* archive, const float* x, std::size_t count,
                           float* unprotected, float* protected_pcm) noexcept {
  try {
    if (!archive || !x || !unprotected || !protected_pcm || !count || count > 30 * 16000)
      throw std::invalid_argument("expected 0 < duration <= 30 s");
    const auto model = HushModel::load(archive);
    PlannedCPU cpu;
    HushStreamSession session(model, cpu);
    if (!session.uses_static_plan()) throw std::runtime_error("expected HushPlan");
    MemoryPool pool;
    SpeechGuard guard;
    PCM prior{};
    for (std::size_t i = 0; i <= (count + hop - 1) / hop; ++i) {
      PCM frame{};
      const auto start = i * hop;
      if (start < count) std::copy_n(x + start, std::min(hop, count - start), frame.begin());
      pool.reset();
      auto out = session.process_audio(AudioFrame::mono_16k({frame.begin(), frame.end()}),
                                       "feat_erb", "feat_spec", "m", cpu, pool);
      if (out.sample_count() != hop) throw std::runtime_error("invalid frame length");
      if (i) {
        // Lookahead of one hop. Retain the last partial frame, discard only padding.
        const auto offset = start - hop, n = std::min(hop, count - offset);
        PCM wet{};
        std::copy_n(out.samples().data(), hop, wet.data());
        std::copy_n(wet.begin(), n, unprotected + offset);
        guard.apply(prior, wet);
        std::copy_n(wet.begin(), n, protected_pcm + offset);
      }
      prior = frame;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
  } catch (...) {
    std::cerr << "unknown render error\n";
  }
  return -1;
}
