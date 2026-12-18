// Deterministic overdue bursts. Hold admission while filling the per-stream
// queues, then check the actual dispatch ledger, state and playout separately.
#include "runtime/hush_runtime.h"
#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"
#include "../src/hush_runtime_probe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Probe = runtime::voiceflow::detail::HushRuntimeProbe;
using Audio = std::vector<float>;
constexpr std::size_t streams = 16, cap = 8, wave = 12;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

struct Lane {
  std::unique_ptr<HushStream> stream;
  Audio input;
  Time start;
  std::uint64_t offset = 0, batch = 0;
  std::size_t delivered = 0;
};

void feed(Lane& l, std::size_t pos, std::size_t length) {
  const auto stop = Clock::now() + 5s;
  for (;;) {
    auto status = l.stream->push({l.offset + pos, {l.input.data() + pos, length}});
    if (status == Push::Accepted) return;
    check(status == Push::Busy && Clock::now() < stop, "burst rejected");
    std::this_thread::yield();
  }
}

void playout(Lane& l, std::size_t frames, bool dry) {
  auto& s = *l.stream;
  Packet p;
  for (; l.delivered < frames; ++l.delivered) {
    auto pos = l.delivered * hop;
    auto due = l.start + 30ms + hop_period * int(l.delivered);
    check(s.read(due - 1us, p) == Read::Pending, "early playout");
    check(s.read(due, p) == Read::Ready && p.deadline == due &&
          p.key == Key{s.id(), 1, l.offset + pos} &&
          p.valid == std::min(hop, l.input.size() - pos), "stale key or tail");
    check(p.delivery.outcome == (dry ? Outcome::Fallback : Outcome::Missing),
          "late enhancement reached playout");
    for (std::size_t k = 0; k < p.valid; ++k)
      check(p.delivery.samples[k] == (dry ? l.input[pos + k] : 0.f), "wrong fallback sample");
  }
}

struct Batch {
  std::size_t width = 0, rows = 0;
  ComputePath path{};
};

void observe(std::map<std::uint64_t, Batch>& batches, Lane& l, const RouteResult& route,
             std::size_t maximum) {
  check(route.batch_id > l.batch && route.batch_size && route.batch_size <= maximum,
        "reordered steps or invalid recovery width");
  l.batch = route.batch_id;
  auto& b = batches[l.batch];
  if (!b.rows) {
    b.width = route.batch_size;
    b.path = route.path;
  }
  check(b.width == route.batch_size && b.path == route.path, "inconsistent batch ledger");
  ++b.rows;
}

double exercise(const char* path, const HushModel& model, const Audio& a, const Audio& b,
                unsigned workers) {
  HushOptions cfg;
  cfg.max_streams = streams;
  cfg.max_batch_size = cap;
  cfg.max_cpu_workers = workers;
  cfg.max_batch_wait = 0us;
  HushRuntime engine(path, cfg);
  const bool metal = engine.metrics().gpu_available;
  std::array<Lane, streams> lanes;
  const auto past = Clock::now() - 60s;
  for (std::size_t j = 0; j < streams; ++j) {
    auto& l = lanes[j];
    l.start = past - std::chrono::microseconds(100 * j); // reverse ID priority
    l.offset = 17 + j * 100000;
    l.input.resize(4 * wave * hop + 9 + j);
    for (std::size_t i = 0; i < l.input.size(); ++i)
      l.input[i] = .57f * a[(i + j * 7013) % a.size()] + .21f * b[(i + j * 3931) % b.size()];
    StreamOptions o;
    o.capacity = 64;
    o.first_sample = l.offset;
    o.first_release = l.start;
    o.late = j % 2 ? LateAction::AlignedInput : LateAction::Silence;
    l.stream = engine.openStream(o);
  }

  // Keep each stream alive across regular catch-up, memory pressure, a GPU
  // reservation by the host and a failed completion. No window may advance twice.
  for (int phase = 0; phase < 4; ++phase) {
    Probe::hold(engine, true);
    engine.set_host_load({.gpu_busy = phase == 2, .memory_busy = phase == 1});
    const auto before = engine.metrics();
    if (phase == 3 && metal) Probe::fail_next_gpu(engine);
    for (auto& l : lanes) feed(l, phase * wave * hop, wave * hop);
    // These packets are consumed before a single model step can complete.
    for (std::size_t j = 0; j < streams; ++j)
      playout(lanes[j], phase * wave + wave / 2, j % 2);
    Probe::hold(engine, false);
    for (auto& l : lanes) check(l.stream->wait(10s), "backlog did not drain");
    const auto after = engine.metrics();
    check(after.catchup_steps - before.catchup_steps == wave * streams,
          "overdue work lost or counted twice");
    if (phase == 0 && metal && workers == 1) {
      check(after.catchup_gpu_batches > 0 && after.max_batch == cap,
            "GPU backlog collapsed into single steps");
      for (std::size_t j = 0; j < streams; ++j) {
        const auto route = Probe::first_step(*lanes[j].stream);
        check((route.batch_id == 1) == (j >= streams - cap), "EDF picked a later stream");
        if (route.batch_id == 1)
          check(route.path == ComputePath::Metal && route.batch_size == cap,
                "first overdue GPU batch was fragmented");
      }
    }
    if (phase == 2)
      check(after.gpu_steps == before.gpu_steps, "ignored host GPU reservation");
    if (phase == 3 && metal) {
      check(after.gpu_failures == 1 && after.gpu_takeovers > 0, "overdue takeover not exercised");
      auto timeout = Clock::now() + 10s;
      while (!engine.metrics().gpu_available && Clock::now() < timeout)
        std::this_thread::sleep_for(5ms);
      check(engine.metrics().gpu_recoveries == 1, "GPU recovery failed");
    }
    for (std::size_t j = 0; j < streams; ++j)
      playout(lanes[j], (phase + 1) * wave, j % 2);
  }

  Probe::hold(engine, true);
  for (auto& l : lanes) {
    feed(l, 4 * wave * hop, l.input.size() - 4 * wave * hop);
    check(l.stream->finish() == Push::Accepted, "tail rejected");
  }
  Probe::hold(engine, false);
  for (auto& l : lanes) check(l.stream->wait(10s), "tail stalled");
  const auto totals = engine.metrics();
  const PlannedCPU cpu(nullptr, PlannedCPU::Transform::Fast);
  std::map<std::uint64_t, Batch> batches;
  double worst = 0;
  constexpr std::size_t frames = wave * 4 + 1;
  for (std::size_t j = 0; j < streams; ++j) {
    auto& l = lanes[j];
    auto& s = *l.stream;
    playout(l, frames, j % 2);
    Packet end;
    check(s.read(Time::max(), end) == Read::End, "late PCM replayed");
    const auto m = s.metrics();
    check(m.delivered == frames && m.late_results == frames && !m.enhanced &&
          m.fallback == (j % 2 ? frames : 0) && m.missing == (j % 2 ? 0 : frames) &&
          !m.trace_dropped && !m.processing.queued, "incorrect overdue accounting");
    Hush ref(model, cpu, true);
    MemoryPool pool;
    Result r;
    observe(batches, l, Probe::first_step(s), cap);
    for (std::size_t t = 0; t <= frames; ++t) {
      PCM y{};
      pool.reset();
      if (t == frames) check(ref.finish(y, cpu, pool), "reference tail");
      else {
        std::copy_n(l.input.data() + t * hop, std::min(hop, l.input.size() - t * hop), y.begin());
        ref.process(y, cpu, pool);
      }
      if (t == 0) continue;
      const auto pos = (t - 1) * hop;
      check(s.poll_trace(r) && r.key == Key{s.id(), 1, l.offset + pos} &&
            r.valid == std::min(hop, l.input.size() - pos) && !r.state_only, "missing late trace");
      observe(batches, l, r.route, t >= wave && t < 2 * wave ? 4 : cap);
      if (t >= 2 * wave && t < 3 * wave)
        check(r.route.path == ComputePath::CPU, "host GPU busy step used Metal");
      for (std::size_t k = 0; k < r.valid; ++k) {
        const auto delta = std::abs(double(y[k]) - r.samples[k]);
        check(std::isfinite(delta) && delta <= 5e-5, "recovery changed model history");
        worst = std::max(worst, delta);
      }
    }
    check(!s.poll_trace(r), "duplicate late trace");
  }
  std::size_t gpu_batches = 0;
  for (const auto& [id, batch] : batches) {
    check(id && batch.rows == batch.width, "incomplete batch");
    gpu_batches += batch.path == ComputePath::Metal;
  }
  check(totals.catchup_batches == batches.size() && totals.catchup_gpu_batches == gpu_batches &&
        totals.catchup_steps == (frames + 1) * streams, "catch-up metrics disagree with traces");

  // A new epoch with generous slack must immediately return to regular dispatch.
  engine.set_host_load({.cpu_busy = true});
  auto& l = lanes.front();
  auto& s = *l.stream;
  s.reset(Clock::now() + 60s, l.offset);
  feed(l, 0, 2 * hop);
  check(s.finish() == Push::Accepted && s.wait(5s), "reset failed to drain");
  Packet p;
  for (std::size_t i = 0; i < 2; ++i)
    check(s.read(Time::max(), p) == Read::Ready && p.key == Key{s.id(), 2, l.offset + i * hop} &&
          p.delivery.outcome == Outcome::Enhanced, "stale recovery after reset");
  check(s.read(Time::max(), p) == Read::End &&
        engine.metrics().catchup_steps == totals.catchup_steps, "recovery persisted after reset");
  if (metal) check(engine.metrics().gpu_steps > totals.gpu_steps, "GPU never resumed");
  std::cout << "workers=" << workers << " catchup_batches=" << totals.catchup_batches
            << " gpu=" << gpu_batches << " steps=" << totals.catchup_steps
            << " max_width=" << totals.max_batch << " max_abs=" << worst << '\n';
  return worst;
}
// Expired traffic must keep advancing without hiding a live stream behind
// more than a full batch of overdue stream heads.
void mixed(const char* path) {
  HushOptions o;
  o.max_streams=2*cap+1; o.max_batch_size=cap;
  HushRuntime rt(path,o);
  if(!rt.metrics().gpu_available)return;
  Probe::hold(rt,true);
  std::vector<std::unique_ptr<HushStream>> calls;
  std::array<float,2*hop> frame{};
  auto now=Clock::now();
  for(size_t j=0;j<o.max_streams;++j){
    StreamOptions s;
    s.first_release=j==o.max_streams-1?now+5s:now-5s;
    auto& stream=calls.emplace_back(rt.openStream(s));
    check(stream->push({0,frame})==Push::Accepted,"mixed input");
    check(stream->finish()==Push::Accepted,"mixed finish");
  }
  Probe::hold(rt,false);
  for(auto& stream:calls)check(stream->wait(5s),"mixed stream stalled");
  check(Probe::first_step(*calls.front()).batch_id==1,"oldest stream starved");
  check(Probe::first_step(*calls.back()).batch_id==1,"live stream starved");
  Packet p;
  check(calls.back()->read(Time::max(),p)==Read::Ready &&
        p.delivery.outcome==Outcome::Enhanced,"mixed delivery");
}
} // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 4, "usage: hush_overload_tests MODEL TARGET.wav BACKGROUND.wav");
    auto model = HushModel::load(argv[1]);
    auto a = read_wav_mono16(argv[2]), b = read_wav_mono16(argv[3]);
    check(!a.empty() && !b.empty(), "empty input");
    mixed(argv[1]);
    for (unsigned workers : {1, 2}) exercise(argv[1], model, a, b, workers);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
