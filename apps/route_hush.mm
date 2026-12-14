#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
#include <vector>

#include "runtime/compute_scheduler.h"
#include "runtime/cpu_backend.h"
#include "runtime/hush_session.h"
#include "runtime/metal_backend.h"

namespace {
using namespace runtime;
using Clock = std::chrono::steady_clock;
using Frames = std::vector<AudioFrame>;
constexpr int streams = 10;
constexpr int repetitions = 4;
constexpr double tolerance = 5e-5;

struct Strategy {
  const char* name;
  RoutingPolicy mode;
  std::size_t workers = 1;
};

std::string signature(std::size_t frames) {
  return "hush-fp32-16k/" + std::to_string(frames);
}

struct Request {
  int stream;
  Frames input;
  Frames expected;
};

using Wave = std::vector<Request>;

// Independently arriving streams. Release each wave together, and wait for all
// its outputs before continuing. This is a burst test, not an audio I/O clock.
std::vector<Wave> workload(const std::vector<float>& a, const std::vector<float>& b) {
  std::array<std::size_t, streams> sample{};
  std::vector<Wave> waves;
  std::mt19937 rng(20261215);
  for (int repeat = 0; repeat < 3; ++repeat) {
    for (std::vector<int> sizes : {
        std::vector<int>{1}, {4}, {8}, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {4, 4, 4, 4, 4, 4, 4, 4}, {1, 8, 1, 4, 1, 8, 1, 4, 1, 1},
        {8, 4, 1, 1, 8, 4, 1, 4, 1, 1}}) {
      std::shuffle(sizes.begin(), sizes.end(), rng);
      Wave wave;
      for (int j = 0; j < static_cast<int>(sizes.size()); ++j) {
        const int stream = (j + repeat * 3) % streams;
        Request req{stream, {}, {}};
        for (int t = 0; t < sizes[j]; ++t) {
          std::vector<float> pcm(160);
          for (auto& x : pcm) {
            const auto i = sample[stream]++;
            x = 0.80f * a[(i + 997 * stream) % a.size()] +
                0.12f * b[(i + 419 * stream) % b.size()];
          }
          req.input.push_back(AudioFrame::mono_16k(std::move(pcm)));
        }
        wave.push_back(std::move(req));
      }
      waves.push_back(std::move(wave));
    }
  }
  return waves;
}

using Session = std::unique_ptr<HushStreamSession>;
struct Engine {
  CPUBackend cpu;
  MetalBackend metal;
  std::array<Session, streams> sessions;

  explicit Engine(const HushModel& model) {
    for (auto& s : sessions) s = std::make_unique<HushStreamSession>(model, cpu);
  }

  void reset() {
    for (auto& s : sessions) s->reset();
  }

  Frames execute(const Request& req, ComputePath lane) {
    @autoreleasepool {
      const Backend* target = &cpu;
      if (lane == ComputePath::Metal) target = &metal;
      thread_local MemoryPool memory;
      auto& session = *sessions[req.stream];
      session.set_backend(*target);
      memory.reset();
      return session.process_audio_batch(req.input, "feat_erb", "feat_spec", "m", *target, memory);
    }
  }
};

double check(const Frames& reference, const Frames& output) {
  if (output.size() != reference.size()) throw std::runtime_error("wrong frame count");
  double error = 0;
  for (std::size_t i = 0; i < output.size(); ++i) {
    if (output[i].sample_count() != 160 || reference[i].sample_count() != 160)
      throw std::runtime_error("wrong audio shape");
    for (int j = 0; j < 160; ++j) {
      const double delta = std::abs(double(reference[i].samples()[j]) - output[i].samples()[j]);
      if (!std::isfinite(delta)) throw std::runtime_error("invalid sample");
      error = std::max(error, delta);
    }
  }
  if (error > tolerance)
    throw std::runtime_error("CPU reference mismatch: " + std::to_string(error));
  return error;
}

CostTable calibrate(Engine& engine, const std::vector<Wave>& waves) {
  CostTable table;
  // Use a separate sequence for service-time sampling. All paths return PCM.
  for (int index : {0, 1, 2}) {
    Request req = waves[index].front();
    for (auto& frame : req.input)
      for (auto& sample : frame.samples()) sample *= 0.65f;
    auto measure = [&](ComputePath path) {
      engine.reset();
      std::vector<double> times;
      for (int i = 0; i < 11; ++i) {
        auto start = Clock::now();
        auto output = engine.execute(req, path);
        const double elapsed = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
        if (output.size()!=req.input.size()) throw std::runtime_error("incomplete calibration");
        if (i >= 4) times.push_back(elapsed);
      }
      std::sort(times.begin(), times.end());
      return times[times.size()/2];
    };
    const double cpu = measure(ComputePath::CPU);
    const double metal = measure(ComputePath::Metal);
    table.emplace(signature(req.input.size()), ServiceCost{cpu, metal});
    std::cerr << "steps=" << req.input.size() << " cpu_us=" << cpu << " metal_us=" << metal << '\n';
  }
  return table;
}

void replay(Engine& engine, const CostTable& calibration, const std::vector<Wave>& waves,
            const Strategy& strategy, int trial) {
  engine.reset();
  std::array<int, streams> previous;
  previous.fill(-1);
  // Each slot owns its input history, and is not reused before the wave completes.
  std::vector<Frames> outputs(streams);
  std::array<double, streams> completed{};
  ComputeScheduler scheduler(calibration, strategy.mode, streams, strategy.workers);
  for (std::size_t w = 0; w < waves.size(); ++w) {
    const auto& wave = waves[w];
    std::vector<std::future<RouteResult>> jobs;
    jobs.reserve(wave.size());
    const auto release = Clock::now();
    for (std::size_t i = 0; i < wave.size(); ++i) {
      const Request& req = wave[i];
      jobs.emplace_back(scheduler.submit(req.stream, signature(req.input.size()),
          [&, i, release, batch = &wave](ComputePath lane) {
            outputs[i] = engine.execute((*batch)[i], lane);
            completed[i] = std::chrono::duration<double, std::micro>(Clock::now()-release).count();
          }));
    }
    for (auto& result : jobs) result.wait();
    for (std::size_t i = 0; i < wave.size(); ++i) {
      const auto stats = jobs[i].get();
      const auto& req = wave[i];
      const double error = check(req.expected, outputs[i]);
      const int lane = stats.path == ComputePath::Metal;
      const bool switched = previous[req.stream] != -1 && lane != previous[req.stream];
      previous[req.stream] = lane;
      std::cout << strategy.name << ' ' << trial << ' ' << w << ' ' << wave.size() << ' '
                << req.stream << ' ' << req.input.size() << ' '
                << (lane ? "metal" : "cpu") << ' '
                << switched << ' ' << stats.service_us.cpu_us << ' ' << stats.service_us.metal_us << ' '
                << stats.backlog_us.cpu_us << ' ' << stats.backlog_us.metal_us << ' '
                << stats.decision_us << ' ' << stats.wait_us << ' ' << stats.execution_us << ' '
                << completed[i] << ' ' << stats.worker << ' ' << error << '\n';
    }
  }
}

int benchmark(const char* bundle, const char* audio_a, const char* audio_b) {
  char device[256]{};
  std::size_t length = sizeof(device);
  if (sysctlbyname("machdep.cpu.brand_string", device, &length, nullptr, 0) != 0 ||
      std::string(device) != "Apple M5 Pro")
    throw std::runtime_error("this benchmark is configured for Apple M5 Pro");
  auto a = read_wav_mono16(audio_a);
  auto b = read_wav_mono16(audio_b);
  if (a.empty() || b.empty()) throw std::runtime_error("empty audio");
  const auto model = HushModel::load(bundle);
  auto waves = workload(a,b);
  Engine engine(model);
  auto costs = calibrate(engine, waves);
  engine.reset();
  for (auto& wave : waves)
    for (auto& req : wave) req.expected = engine.execute(req, ComputePath::CPU);
  // Check explicit switches, including a switch back and a session reset.
  for (int pass = 0; pass < 2; ++pass) {
    engine.reset();
    std::array<int, streams> count{};
    for (const auto& wave : waves) {
      for (const auto& req : wave) {
        auto lane = (count[req.stream]++ + pass) % 2 ? ComputePath::Metal : ComputePath::CPU;
        check(req.expected, engine.execute(req, lane));
      }
    }
  }
  std::cerr << "switch/reset validation passed\n";
  std::vector<Strategy> strategies{
      {"cpu", RoutingPolicy::CPUOnly}, {"metal", RoutingPolicy::MetalOnly},
      {"shape", RoutingPolicy::FastestIsolated}, {"rr", RoutingPolicy::RoundRobin},
      {"weighted", RoutingPolicy::Weighted}, {"queue", RoutingPolicy::EarliestFinish},
      {"adaptive", RoutingPolicy::Adaptive}, {"two_cpu", RoutingPolicy::CPUOnly, 2},
      {"two_hybrid", RoutingPolicy::Adaptive, 2}, {"four_cpu", RoutingPolicy::CPUOnly, 4},
      {"four_hybrid", RoutingPolicy::Adaptive, 4}};
  std::mt19937 rng(4212);
  std::cout << std::setprecision(10)
            << "policy trial wave width stream steps path switch cpu_us second_us cpu_q_us second_q_us "
               "decision_us wait_us exec_us completion_us worker max_abs_error\n";
  for (int i = 1; i <= repetitions; ++i) {
    if (i % 2) std::shuffle(strategies.begin(), strategies.end(), rng);
    else std::reverse(strategies.begin(), strategies.end());
    for (const auto& strategy : strategies) {
      replay(engine, costs, waves, strategy, i);
      std::cerr << "trial=" << i << " " << strategy.name << " passed\n";
    }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (argc != 4) throw std::invalid_argument("usage: route_hush BUNDLE WAV_A WAV_B");
      return benchmark(argv[1], argv[2], argv[3]);
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
}
