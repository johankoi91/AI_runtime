// Resident histories must follow the stream across batch permutations, CPU
// detours and failed command buffers. Check raw FP32 data before SpeechGuard.
#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"
#include "../src/hush_runtime_probe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Probe = runtime::voiceflow::detail::HushRuntimeProbe;
using Session = HushStreamSession;
using Plan = HushGPUPlan;
constexpr auto all_gru = Session::BatchPolicy::MetalAllGRU;
constexpr std::size_t capacity = 128;
constexpr std::size_t live_streams = capacity + 7;

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

struct Audio {
  std::vector<float> target, background;
  PCM mix(std::size_t stream, std::size_t step, std::size_t count = hop) const {
    PCM samples{};
    for (std::size_t k = 0; k < count; ++k) {
      const auto i = step * hop + k;
      samples[k] = .59f * target[(i + 7013 * stream) % target.size()]
                 + .19f * background[(i + 3931 * stream) % background.size()];
    }
    return samples;
  }
};

void compare(double& worst, const float* actual, const float* oracle, std::size_t n) {
  for (std::size_t k = 0; k < n; ++k) {
    const double err = std::abs(double(actual[k]) - oracle[k]);
    check(std::isfinite(err), "non-finite output");
    worst = std::max(worst, err);
  }
}

struct Errors {
  double windows = 0, gru = 0, mask = 0, coefs = 0, encoded = 0, projected = 0, pcm = 0;
  std::size_t rows = 0, cpu_rows = 0;

  void report(unsigned level, bool tensor) const {
    std::cout << "level=" << level << " tensor=" << tensor << " gpu_rows=" << rows
              << " cpu_rows=" << cpu_rows << " samples=" << (rows + cpu_rows) * hop
              << " windows=" << windows << " gru=" << gru << " mask=" << mask
              << " coefs=" << coefs << " encoded=" << encoded << " projected=" << projected
              << " pcm=" << pcm << std::endl;
    check(windows == 0, "convolution windows do not match");
    check(std::max({gru, mask, coefs, encoded, projected}) <= 2e-4, "model FP32 tolerance");
    check(pcm <= 5e-5, "audio tolerance");
  }
};

// Independent CPU oracle for the stored histories and decoder outputs.
// Export intermittently so that the intervening steps must retain live state.
void compare_plan(const HushModel& model, HushDFMetal& metal, const Audio& audio, Errors& e) {
  auto plan = HushPlan::compile(model), cpu = HushPlan::compile(model);
  check(plan && cpu, "invalid model");
  HushFrontend frontend(model.config);
  for (int t = 0; t < 40; ++t) {
    const auto pcm = audio.mix(9, t);
    const auto f = frontend.process_planned(AudioFrame::mono_16k({pcm.begin(), pcm.end()}), true, true);
    std::array<float, 32> mask{}, ref_mask{};
    std::array<float, 640> coefs{}, ref_coefs{};
    HushPlan::Lane lane{plan.get(), f.erb.data<float>(), f.df.data<float>(), mask.data(), coefs.data()};
    cpu->run(lane.erb, lane.spec, ref_mask.data(), ref_coefs.data());
    check(HushPlan::run_synchronized({&lane, 1}, metal, true), "unexpected CPU recovery in plan");
    compare(e.mask, mask.data(), ref_mask.data(), mask.size());
    compare(e.coefs, coefs.data(), ref_coefs.data(), coefs.size());
    if (t % 8 != 7) continue;
    OnnxStreamState actual[3], reference[3];
    plan->export_state(actual[0], actual[1], actual[2]);
    cpu->export_state(reference[0], reference[1], reference[2]);
    for (int g = 0; g < 3; ++g) {
      for (const auto& [name, value] : reference[g].padding)
        compare(e.windows, actual[g].padding.at(name).data<float>(), value.data<float>(), value.numel());
      for (const auto& [name, value] : reference[g].recurrent)
        compare(e.gru, actual[g].recurrent.at(name).data<float>(), value.data<float>(), value.numel());
    }
  }
}

struct Stream {
  Session mixed, reference;
  MemoryPool pool{16384}, ref_pool{16384};
  AudioFrame frame;
  Stream(const HushPlan& plan, const PlannedCPU& cpu) : mixed(plan, cpu), reference(plan, cpu) {}
};

// Both lanes see identical spectra. Reading only one lane's state must leave
// its four preceding input spectra available for the next deep-filter step.
void check_export(const HushModel& model, HushDFMetal& metal, const Audio& audio) {
  auto inspected = HushPlan::compile(model), untouched = HushPlan::compile(model);
  check(inspected && untouched, "invalid model");
  HushFrontend frontend(model.config);
  std::vector<float> history[2];
  std::array<float, 32> mask[2]{};
  std::array<float, 640> coefs[2]{};
  std::array<float, 322> filtered[2]{};
  double worst = 0;
  for (int t = 0; t < 24; ++t) {
    auto pcm = audio.mix(5, t);
    for (std::size_t i = 0; i < hop; ++i)
      pcm[i] += .08f * std::sin(.11f * (t * hop + i));
    const auto f = frontend.process_planned(AudioFrame::mono_16k({pcm.begin(), pcm.end()}), true, true);
    HushPlan::Lane lanes[2]{};
    for (int i = 0; i < 2; ++i) {
      filtered[i].fill(std::numeric_limits<float>::quiet_NaN());
      lanes[i] = {i ? untouched.get() : inspected.get(), f.erb.data<float>(), f.df.data<float>(),
                  mask[i].data(), coefs[i].data(), f.spectrum.data<float>(), filtered[i].data(), &history[i]};
    }
    check(HushPlan::run_synchronized(lanes, metal, true), "resident filter unavailable");
    compare(worst, filtered[0].data(), filtered[1].data(), filtered[0].size());
    if (t == 6 || t == 11 || t == 17) {
      OnnxStreamState enc, erb, df;
      inspected->export_state(enc, erb, df);
      check(enc.padding.size() == 2 && enc.recurrent.size() == 1 &&
            erb.recurrent.size() == 1 && df.recurrent.size() == 3, "incomplete snapshot");
    }
  }
  std::cout << "level=4 exports=3 max_spectrum_error=" << worst << std::endl;
  check(worst <= 2e-6, "state export changed deep-filter output");
}

void exercise(const HushModel& model, const Audio& audio, unsigned level) {
  HushDFMetal metal(model, capacity), oracle(model, capacity);
  metal.enable_full();
  oracle.enable_full();
  metal.enable_residency(level, live_streams);
  check(metal.residency() == level && !oracle.residency(), "wrong residency configuration");
  if (metal.tensor_supported()) metal.enable_tensor();
  Errors errors;
  compare_plan(model, metal, audio, errors);
  if (level == 4) check_export(model, metal, audio);
  const PlannedCPU cpu(nullptr, PlannedCPU::Transform::Fast);
  auto plan = HushPlan::compile(model);
  check(bool(plan), "invalid model");

  // Keep more live histories than the physical batch capacity. Exercise
  // reentry while measuring against the original level-zero Shader.
  std::vector<std::unique_ptr<Stream>> streams;
  for (std::size_t i = 0; i < live_streams; ++i)
    streams.push_back(std::make_unique<Stream>(*plan, cpu));
  std::vector<std::size_t> ids(streams.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::mt19937 rng(417);
  auto step = [&](std::size_t n, Plan mode, bool use_cpu, bool reorder, bool flush) {
    std::vector<Session::Lane> mixed(n), reference(n);
    for (std::size_t i = 0; i < n; ++i) {
      auto& s = *streams[ids[i]];
      const auto samples = audio.mix(ids[i], s.reference.frame_index(), flush ? 0 : hop);
      s.frame = AudioFrame::mono_16k({samples.begin(), samples.end()});
      s.pool.reset();
      s.ref_pool.reset();
      reference[i] = {&s.reference, &s.frame, &s.ref_pool};
    }
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    if (reorder) std::shuffle(order.begin(), order.end(), rng);
    for (std::size_t j = 0; j < n; ++j) {
      auto& s = *streams[ids[order[j]]];
      mixed[j] = {&s.mixed, &s.frame, &s.pool};
    }
    std::vector<AudioFrame> actual, expected;
    check(Session::process_synchronized(reference, oracle, expected, all_gru), "Shader oracle failed");
    if (use_cpu) {
      for (const auto& l : mixed)
        actual.push_back(l.session->process_audio(*l.input, "feat_erb", "feat_spec", "m", cpu, *l.pool));
      errors.cpu_rows += n;
    } else {
      if (!metal.tensor_enabled()) mode = Plan::Shader;
      check(Session::process_synchronized(mixed, metal, actual, all_gru, mode)
            && metal.last_plan() == mode, "unexpected Metal plan");
      errors.rows += n;
    }
    check(actual.size() == n && expected.size() == n, "bad batch size");
    for (std::size_t j = 0; j < n; ++j) {
      auto i = order[j];
      check(mixed[j].session->frame_index() == reference[i].session->frame_index(),
            "state advanced incorrectly");
      check(actual[j].sample_count() == hop && expected[i].sample_count() == hop, "bad hop");
      compare(errors.pcm, actual[j].samples().data(), expected[i].samples().data(), hop);
      if (use_cpu) continue;
      compare(errors.encoded, metal.encoded() + j*128, oracle.encoded() + i*128, 128);
      compare(errors.gru, metal.extra_next() + j*512, oracle.extra_next() + i*512, 512);
      compare(errors.gru, metal.next() + j*768, oracle.next() + i*768, 768);
      compare(errors.projected, metal.erb_projection() + j*128, oracle.erb_projection() + i*128, 128);
      compare(errors.projected, metal.projection() + j*640, oracle.projection() + i*640, 640);
    }
  };
  for (std::size_t n : {1, 8, 15, 31, 32, 33, 64, 96, 128, 1, 128}) {
    const auto mode = n >= 96 ? Plan::TensorFull : n >= 31 && n != 33 ? Plan::TensorGRU : Plan::Shader;
    for (int t = 0; t < 7; ++t) step(n, mode, false, false, false);
    step(n, Plan::Shader, false, true, false);
    step((n+1)/2, Plan::Shader, true, true, false);
    step(n, mode, false, true, false);
    streams[ids[0]] = std::make_unique<Stream>(*plan, cpu);
    if (n > 1) {
      streams[ids[1]]->mixed.reset();
      streams[ids[1]]->reference.reset();
    }
    step(n, mode, false, true, false);
    std::shuffle(ids.begin(), ids.end(), rng);
  }
  step(capacity, Plan::Shader, false, true, true);
  errors.report(level, metal.tensor_enabled());
}

// Exercise a failed completion on a warm stream. Keep another stream dormant
// across device replacement, then resume both with their own prior histories.
void recovery(const char* bundle, const HushModel& model, const Audio& audio, unsigned level) {
  HushOptions options;
  options.protect = false;
  options.max_batch_size = 1;
  HushRuntime engine(bundle, options);
  Probe::residency(engine, level);
  engine.set_host_load({.cpu_busy=true});
  StreamOptions opts;
  opts.capacity = 48;
  opts.first_release = Clock::now() + 10s;  // Numerical test with virtual playout.
  const PlannedCPU cpu(nullptr, PlannedCPU::Transform::Fast);
  std::unique_ptr<HushStream> streams[]{engine.openStream(opts), engine.openStream(opts)};
  std::size_t count[2]{};
  auto feed = [&](int id, std::size_t valid = hop) {
    auto data = audio.mix(17 + id, count[id], valid);
    auto& stream = *streams[id];
    const auto limit = Clock::now() + 2s;
    while (true) {
      const auto result = stream.push({count[id] * hop, {data.data(), valid}});
      if (result == Push::Accepted) break;
      check(result == Push::Busy && Clock::now() < limit, "input rejected");
      std::this_thread::yield();
    }
    ++count[id];
    check(stream.wait(3s), "worker stalled");
  };
  for (int i = 0; i < 8; ++i) {
    feed(0);
    feed(1);
  }
  check(engine.metrics().residency_batches[level] == 16, "incorrect warmup residency");
  Probe::fail_next_gpu(engine);
  feed(0);
  const auto failed = engine.metrics();
  check(failed.gpu_failures == 1 && failed.gpu_takeovers == 1, "missing GPU takeover");
  const auto limit = Clock::now() + 6s;
  while (!engine.metrics().gpu_available && Clock::now() < limit)
    std::this_thread::sleep_for(2ms);
  check(engine.metrics().gpu_recoveries == 1, "GPU did not recover");
  double worst = 0;
  std::size_t takeovers = 0;
  for (int id : {1, 0}) {
    for (int k = 0; k < 8; ++k) feed(id);
    const std::size_t tail = 13 + id;
    feed(id, tail);
    auto& stream = *streams[id];
    check(stream.finish() == Push::Accepted && stream.wait(3s), "flush failed");
    Hush reference(model, cpu, false);
    MemoryPool pool;
    for (std::size_t t = 0; t <= count[id]; ++t) {
      PCM y{};
      pool.reset();
      if (t == count[id]) check(reference.finish(y, cpu, pool), "oracle flush failed");
      else {
        y = audio.mix(17 + id, t, t + 1 == count[id] ? tail : hop);
        reference.process(y, cpu, pool);
      }
      if (!t) continue;
      Packet p;
      Result r;
      const auto valid = t == count[id] ? tail : hop;
      check(stream.poll_trace(r) && stream.read(Time::max(), p) == Read::Ready &&
            p.key == Key{stream.id(), 1, (t-1)*hop} && r.key == p.key &&
            p.valid == valid && p.delivery.outcome == Outcome::Enhanced, "delivery mismatch");
      if (std::string_view(r.route.reason) == "gpu_takeover") {
        check(id == 0 && t == 8 && r.route.path == ComputePath::CPU, "wrong takeover step");
        ++takeovers;
      } else check(r.route.path == ComputePath::Metal, "GPU route lost");
      compare(worst, p.delivery.samples.data(), y.data(), valid);
      for (std::size_t i = valid; i < hop; ++i)
        check(p.delivery.samples[i] == 0, "tail padding leak");
    }
    Packet end;
    check(stream.read(Time::max(), end) == Read::End && stream.metrics().enhanced == count[id],
          "duplicate or dropped output");
  }
  check(takeovers == 1 && worst <= 5e-5, "recovered audio tolerance or takeover accounting");
  const auto m = engine.metrics();
  check(m.gpu_available && m.gpu_failures == 1 && m.gpu_recoveries == 1 &&
        m.gpu_takeovers == takeovers && m.cpu_steps == takeovers &&
        m.gpu_batches == m.gpu_steps && m.gpu_steps + m.cpu_steps == count[0] + count[1] + 2,
        "recovery accounting mismatch");
  check(m.residency_batches[level] == m.gpu_batches, "residency level changed after recovery");
  std::cout << "level=" << level << " gpu_failures=" << m.gpu_failures
            << " takeovers=" << takeovers << " recoveries=" << m.gpu_recoveries
            << " resident_batches=" << m.residency_batches[level] << " pcm_vs_cpu=" << worst << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 4, "usage: hush_residency_tests MODEL TARGET.wav BACKGROUND.wav");
    auto model = HushModel::load(argv[1]);
    const Audio audio{read_wav_mono16(argv[2]), read_wav_mono16(argv[3])};
    check(!audio.target.empty() && !audio.background.empty(), "empty audio");
    for (unsigned level = 1; level <= 4; ++level) exercise(model, audio, level);
    for (unsigned level = 1; level <= 4; ++level) recovery(argv[1], model, audio, level);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    if (std::string_view(e.what()) == "cannot create DF Metal queue") return 77;
    return 1;
  }
}
