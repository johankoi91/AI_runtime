// Verify the CPU background session can yield between pieces of an eight-hop job.
// Compare every returned sample, then probe retained state with a common suffix.
#include "runtime/cpu_backend.h"
#include "runtime/hush_session.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace runtime;
using Audio = std::vector<float>;
using Frames = std::vector<AudioFrame>;
using Schedule = std::vector<std::vector<int>>;
constexpr int hop = 160, jobs = 62, body = jobs * 8, tail = 32;
constexpr double tolerance = 5e-5;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

Audio replay(const HushModel& model, const Frames& frames, const Schedule& schedule) {
  CPUBackend cpu;
  HushStreamSession session(model, cpu);
  MemoryPool pool;
  Audio out;
  int pos = 0;
  auto run = [&](int length) {
    Frames input(frames.begin() + pos, frames.begin() + pos + length);
    pool.reset();
    auto output = session.process_audio_batch(input, "feat_erb", "feat_spec", "m", cpu, pool);
    check(output.size() == input.size(), "wrong frame count");
    for (const auto& f : output) {
      check(f.sample_count() == hop, "short frame");
      for (float v : f.samples()) check(std::isfinite(v), "non-finite sample");
      out.insert(out.end(), f.samples().begin(), f.samples().end());
    }
    pos += length;
  };
  if (schedule.empty()) {
    // Negative control: the suffix must distinguish a fresh session.
    pos = body;
  } else {
    for (int job = 0; job < jobs; ++job) {
      int end = (job + 1) * 8;
      for (int length : schedule[job % schedule.size()]) {
        check(length > 0 && pos + length <= end, "invalid partition");
        run(length);
      }
      check(pos == end, "incomplete partition");
    }
  }
  while (pos < body + tail) run(1);
  check(out.size() == (schedule.empty() ? tail : body + tail) * hop, "sample count mismatch");
  return out;
}

double max_error(const float* a, const float* b, int frames) {
  double worst = 0;
  for (int i = 0; i < frames * hop; ++i) worst = std::max(worst, std::abs(double(a[i]) - b[i]));
  return worst;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 4, "usage: voiceflow_slice_equivalence MODEL MAIN.wav BACKGROUND.wav");
    const auto model = HushModel::load(argv[1]);
    const auto speech = read_wav_mono16(argv[2]), background = read_wav_mono16(argv[3]);
    check(background.size() >= hop * 8 && speech.size() >= hop * (body + tail), "insufficient audio");
    struct Trial { const char* name; Schedule schedule; };
    const Trial trials[] = {
        {"4+4", {{4, 4}}}, {"2x4", {{2, 2, 2, 2}}}, {"1x8", {{1, 1, 1, 1, 1, 1, 1, 1}}},
        {"mixed", {{4, 2, 1, 1}, {2, 4, 2}, {1, 2, 4, 1}, {8}}}};
    bool pass = true;
    for (bool repeated : {true, false}) {
      Frames frames;
      for (int i = 0; i < body + tail; ++i) {
        auto first = repeated && i < body ? background.begin() + hop * (i % 8) : speech.begin() + hop * i;
        frames.push_back(AudioFrame::mono_16k({first, first + hop}));
      }
      const auto reference = replay(model, frames, {{8}});
      const float* suffix = reference.data() + body * hop;
      const auto cold = replay(model, frames, {});
      const double reset_error = max_error(suffix, cold.data(), tail);
      check(reset_error > tolerance, "suffix insensitive to missing history");
      for (const auto& trial : trials) {
        const auto candidate = replay(model, frames, trial.schedule);
        const double samples = max_error(reference.data(), candidate.data(), body);
        const double future = max_error(suffix, candidate.data() + body * hop, tail);
        pass = pass && samples <= tolerance && future <= tolerance;
        std::cout << (repeated ? "repeated" : "continuous") << " slice=" << trial.name
                  << " max_abs=" << samples << " next_32_max_abs=" << future
                  << " cold_start_max_abs=" << reset_error << '\n';
      }
    }
    return pass ? 0 : 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
