// Software release/deadline test for the bundle pinned in reproduce.sh.
// The consumer is modeled by comparing each completion to an absolute deadline.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "runtime/audio.h"
#include "runtime/cpu_backend.h"
#include "runtime/hush_session.h"

#ifdef HOLDOUT
#include POLICY_FILE
#endif
using namespace runtime;
using namespace std::chrono;
using Clock = steady_clock;
using Frames = std::vector<AudioFrame>;
constexpr int window = 20;
constexpr int warm = 16;
constexpr auto period = milliseconds(10);

int main(int argc, char** argv) {
  if (argc != 3) throw std::runtime_error("usage: deadline bundle wav");
  const auto model = HushModel::load(argv[1]);
  const auto pcm = read_wav_mono16(argv[2]);
  if (pcm.size() < 160 * 100) throw std::runtime_error("short WAV");
  CPUBackend backend;
  MemoryPool pool;
  HushStreamSession session(model, backend);
  Frames source;
  for (size_t start = 0; start + 160 <= pcm.size(); start += 160)
    source.emplace_back(AudioFrame::mono_16k({pcm.begin() + start, pcm.begin() + start + 160}));
  auto run = [&](int start, int n, int mode = 0) {
    session.expired_mode = mode;
    auto result = session.process_audio_batch(
        Frames(source.begin() + start, source.begin() + start + n),
        "feat_erb", "feat_spec", "m", backend, pool);
    pool.reset();
    return result;
  };
#ifdef HOLDOUT
  std::mt19937 generator(742913);
#else
  std::mt19937 generator(20261215);
#endif
  std::vector<std::pair<int,int>> events;
  for (int k : {2,4,8,12,16})
    for (int p = 0; p < 10; ++p) events.emplace_back(k, p);
  std::shuffle(events.begin(), events.end(), generator);
  std::cout << "k phase_us start method extra_misses stable_index max_abs_error ready_us_0_to_19\n";
  for (auto [k, p] : events) {
#ifdef HOLDOUT
    const int offset = (k * 131 + p * 59 + 233) % (source.size() - warm - k - window);
#else
    const int offset = (k * 97 + p * 53) % (source.size() - warm - k - window);
#endif
    const int start = offset + warm;
    auto prepare = [&]() {
      session.reset();
      run(offset, warm);
    };
    prepare();
    for (int i=0; i<k; ++i) run(start+i, 1);
    Frames ref;
    for (int i=0; i<window; ++i) ref.push_back(run(start+k+i, 1).at(0));
#ifdef HOLDOUT
    std::array<std::string,5> methods{"full", "slice", "split", "size", "phase"};
#else
    std::array<std::string,3> methods{"full", "slice", "split"};
#endif
    std::shuffle(methods.begin(), methods.end(), generator);
    for (const auto& policy : methods) {
      prepare();
      std::array<Clock::time_point,window> ready;
      Frames outputs;
      outputs.reserve(window);
#ifdef HOLDOUT
      const auto phase = microseconds(1000*p + (p%2 ? 750 : 250));
      const auto t0 = Clock::now();
      const std::string method = (policy=="phase" || policy=="size") ?
          select_plan(k, phase.count()/1000, policy=="phase") : policy;
#else
      const auto phase = microseconds(500 + 1000 * p);
      const auto t0 = Clock::now();
      const auto& method = policy;
#endif
      // At t0 exactly k outputs are overdue. The first live input arrived at t0-phase.
      // There are no later inputs available to the first invocation.
      if (method == "full") {
        auto result = run(start, k+1, 6);  // one call, last two synthesis windows only
        outputs.push_back(std::move(result.at(1)));
      } else {
        run(start, k-1, 2);
        if (method == "slice") {
          auto result = run(start+k-1, 2);
          outputs.push_back(std::move(result.at(1)));
        } else {
          run(start+k-1, 1);
          outputs.push_back(run(start+k, 1).at(0));
        }
      }
      ready[0] = Clock::now();
      for (int i=1; i<window; ++i) {
        const auto release = t0 - phase + i * period;
        if (Clock::now() < release) std::this_thread::sleep_until(release);
        outputs.push_back(run(start+k+i, 1).at(0));
        ready[i] = Clock::now();
      }
      int misses=0, streak=0, stable=-1;
      double error=0;
      for (int i=0; i<window; ++i) {
        const auto deadline = t0 - phase + (i+1) * period;
        if (ready[i] > deadline) { ++misses; streak=0; }
        else if (++streak == 10 && stable<0) stable=i-9;
        if (outputs[i].sample_count()!=160 || ref[i].sample_count()!=160)
          throw std::runtime_error("length");
        for (int j=0; j<160; ++j) {
          const double diff=std::abs(double(outputs[i].samples()[j])-ref[i].samples()[j]);
          if (!std::isfinite(diff)) throw std::runtime_error("non-finite sample");
          error=std::max(error, diff);
        }
      }
      std::cout << k << ' ' << phase.count() << ' ' << offset << ' ' << policy << ' '
                << misses << ' ' << stable << ' ' << error;
      for (auto t:ready) std::cout << ' ' << duration_cast<microseconds>(t-t0).count();
      std::cout << std::endl;
    }
  }
}
