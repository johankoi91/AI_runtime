// Model-free end-to-end tests through the public VoiceRuntime handles.
#include "runtime/cpu_backend.h"
#include "runtime/voice_admission.h"
#include "runtime/voice_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Samples = std::span<const float>;
using Audio = std::vector<float>;
constexpr char signature[] = "pcm/gain/160";

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

template <class Error, class F>
void rejects(F fn, const char* why) {
  try { fn(); }
  catch (const Error&) { return; }
  throw std::runtime_error(why);
}

void admission_ramp() {
  VoiceAdmission policy(4, 32);
  const auto idle = policy.update(0, 500, 0, 0, false);
  check(!idle.admitted && !idle.deferred && idle.workers == 1 && !idle.constrained,
        "idle policy must retain one worker");
  // Exactly the threshold is healthy. Exceeding the slot limit alone is
  // recorded in deferred, independently of a congestion or overload signal.
  for (int i = 1; i <= 10; ++i) {
    const auto r = policy.update(48, 500, 25, 2, false);
    const int expected = std::min(4 * i, 32);
    check(r.admitted == expected && r.deferred == 48 - expected &&
          r.workers == (expected + 7) / 8 && !r.constrained,
          "wrong ramp rate, 32-stream limit or worker count");
  }
  const auto slower = policy.update(48, 3500, 0, 0, false);
  check(slower.admitted == 32 && slower.deferred == 16 && slower.workers == 4 &&
        slower.constrained, "slower forecast evicted an accepted stream");
  const auto released = policy.update(7, 3500, 0, 0, false);
  check(released.admitted == 7 && !released.deferred && !released.constrained,
        "did not release withdrawn requests immediately");

  VoiceAdmission custom(3, 11, 3);
  for (int expected : {4, 8, 9, 9}) {
    const auto r = custom.update(12, 1, 0, 0, false);
    check(r.admitted == expected && r.workers == (expected + 2) / 3 &&
          r.deferred == 12 - expected, "ignored configured per-worker ceiling");
  }
  VoiceAdmission slots(4, 7);
  slots.update(48, 500, 0, 0, false);
  check(slots.update(48, 500, 0, 0, false).admitted == 7, "exceeded a partial slot limit");
}

void admission_budget() {
  VoiceAdmission policy(4, 32);
  auto r = policy.update(8, 7000.01, 0, 0, false);
  check(!r.admitted && r.deferred == 8 && !r.constrained,
        "admitted a new stream above the seven-millisecond budget");
  r = policy.update(8, 7000, 0, 0, false);
  check(r.admitted == 4 && r.workers == 4 && !r.constrained,
        "exactly one step per worker should fit at the budget boundary");
  r = policy.update(8, 7001, 0, 0, false);
  check(r.admitted == 4 && r.deferred == 4 && r.constrained,
        "zero forecast capacity should preserve existing streams only");
  r = policy.update(24, 2000, 0, 0, false);
  check(r.admitted == 8 && !r.constrained, "did not resume growth as forecast recovered");
  for (int i = 0; i < 2; ++i) {
    r = policy.update(24, 2000, 0, 0, false);
    check(r.admitted == 12 && r.deferred == 12, "fractional steps rounded up");
  }
}

void admission_hysteresis() {
  VoiceAdmission policy(4, 32);
  for (int i = 0; i < 8; ++i) policy.update(32, 500, 0, 0, false);
  for (int i = 0; i < 4; ++i) {
    auto r = policy.update(1, 500, 0, 0, false);
    check(r.admitted == 1 && r.workers == 4, "demand or worker shrink applied too early");
  }
  // Four newly admitted streams each need one worker. Reaching current
  // capacity interrupts the quiet streak and must restart the five-window hold.
  check(policy.update(4, 7000, 0, 0, false).workers == 4, "failed to reset quiet streak");
  for (int i = 1; i <= 16; ++i) {
    auto r = policy.update(0, 500, 0, 0, false);
    check(!r.admitted && !r.deferred && r.workers == std::max(1, 4 - i / 5),
          "worker shrink did not wait five consecutive windows per step");
  }
  check(policy.update(4, 7000, 0, 0, false).workers == 4,
        "worker growth incorrectly used shrink hysteresis");
}

void admission_congestion() {
  for (int trigger = 0; trigger < 3; ++trigger) {
    VoiceAdmission policy(4, 32);
    policy.update(16, 500, 0, 0, false);
    auto busy = [&] {
      const auto r = policy.update(16, 500, trigger == 0 ? 25.01 : 0,
                                   trigger == 1 ? 3 : 0, trigger == 2);
      check(r.admitted == 4 && r.deferred == 12 && r.workers == 4 && r.constrained,
            "congestion failed to freeze growth and restore all workers");
    };
    auto frozen = [&] {
      const auto r = policy.update(16, 500, 25, 2, false);
      check(r.admitted == 4 && r.workers == 4 && r.constrained, "cooldown expired too soon");
    };
    busy();
    frozen();
    busy();  // A second incident restarts the three-window cooldown.
    frozen();
    frozen();
    const auto resumed = policy.update(16, 500, 25, 2, false);
    check(resumed.admitted == 8 && resumed.deferred == 8 && !resumed.constrained &&
          resumed.workers == 4, "growth did not resume on the third healthy window");
    const auto withdrawn = policy.update(2, 500, 0, 0, true);
    check(withdrawn.admitted == 2 && !withdrawn.deferred && withdrawn.constrained,
          "cooldown prevented explicit demand reduction");
  }
}

void admission_validation() {
  for (int n : {-1, 0, 129})
    rejects<std::invalid_argument>([&] { VoiceAdmission invalid(n, 1); }, "invalid worker limit");
  for (int n : {-1, 0, 4097}) {
    rejects<std::invalid_argument>([&] { VoiceAdmission invalid(1, n); }, "invalid stream limit");
    rejects<std::invalid_argument>([&] { VoiceAdmission invalid(1, 1, n); }, "invalid step limit");
  }
  VoiceAdmission policy(128, 4096, 4096);
  rejects<std::invalid_argument>([&] { policy.update(-1, 1, 0, 0, false); }, "negative demand");
  rejects<std::invalid_argument>([&] { policy.update(8, 1, 0, -1, false); }, "negative backlog");
  rejects<std::invalid_argument>([&] { policy.update(8, 0, 0, 0, false); }, "zero forecast");
  for (double v : {-1., std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    rejects<std::invalid_argument>([&] { policy.update(8, v, 0, 0, true); }, "invalid forecast");
    rejects<std::invalid_argument>([&] { policy.update(8, 1, v, 0, true); }, "invalid P99");
  }
  const auto r = policy.update(8, 1, 0, 0, false);
  check(r.admitted == 4 && r.deferred == 4 && r.workers == 1 && !r.constrained,
        "rejected observation modified admission state");
}

// An intentionally cheaper unavailable device exposes accidental Metal routes.
VoiceRuntime make_runtime(RuntimeOptions options = {}) {
  return VoiceRuntime(std::make_shared<CPUBackend>(), nullptr, {{signature, {100, 1}}}, options);
}

StreamOptions schedule() {
  StreamOptions options;
  options.first_release = Clock::now() + 100ms;
  options.first_sample = 10007;  // Nonzero, deliberately not a multiple of hop.
  return options;
}

Audio signal(std::size_t n, int seed = 0) {
  Audio result(n);
  for (std::size_t i = 0; i < n; ++i)
    result[i] = static_cast<float>((i + seed) % 251 + 1) / 512.f;
  return result;
}

class Delay final : public Processor {
  std::optional<PCM> pending;
 public:
  StreamSpec spec() const override { return {{16000, 1}, hop, 1}; }
  void process(PCM& pcm, const Backend&, MemoryPool&) override {
    auto old = std::exchange(pending, pcm);
    if (old) pcm = *old;
    else pcm.fill(-7.f);  // An unprimed output must not enter the next node.
  }
  bool finish(PCM& pcm, const Backend&, MemoryPool&) override {
    if (!pending) return false;
    pcm = *pending;
    pending.reset();
    return true;
  }
  void reset() override { pending.reset(); }
};

Pipeline gain_pipeline() {
  return {signature, [](const Backend&) {
    Chain nodes;
    nodes.emplace_back(std::make_unique<Gain>(0.5f));
    return nodes;
  }};
}

Pipeline delayed_pipeline() {
  return {signature, [](const Backend&) {
    Chain nodes;
    nodes.emplace_back(std::make_unique<Gain>(0.5f));
    nodes.emplace_back(std::make_unique<Delay>());
    nodes.emplace_back(std::make_unique<Gain>(0.25f));
    nodes.emplace_back(std::make_unique<Delay>());
    return nodes;
  }};
}

Push push(VoiceStream& s, std::uint64_t start, Samples x) {
  const auto until = Clock::now() + 2s;
  do {
    const auto status = s.push({start, x});
    if (status != Push::Busy) return status;
    std::this_thread::yield();
  } while (Clock::now() < until);
  throw std::runtime_error("push stayed busy");
}

void send(VoiceStream& s, std::uint64_t start, Samples x) {
  check(push(s, start, x) == Push::Accepted, "input was not accepted");
}

void idle(VoiceStream& s) {
  check(s.wait(3s), "processing did not become idle");
}

void finish(VoiceStream& s) {
  idle(s);  // Flush needs room for both a possible partial step and its marker.
  check(s.finish() == Push::Accepted, "finish rejected");
  idle(s);
}

Time deadline(const StreamOptions& o, std::size_t index) {
  return o.first_release + o.budget + 10ms * static_cast<int>(index);
}

void read_step(VoiceStream& s, const StreamOptions& o, std::size_t index, Samples expected,
               float gain, std::uint64_t epoch = 1, Outcome outcome = Outcome::Enhanced) {
  Packet packet;
  const auto due = deadline(o, index);
  check(s.read(due - Clock::duration{1}, packet) == Read::Pending, "packet available before its deadline");
  check(s.read(due, packet) == Read::Ready, "packet absent at its deadline");
  check(packet.key == Key{s.id(), epoch, o.first_sample + index * hop}, "wrong stream, epoch or sample");
  check(packet.deadline == due && packet.valid == expected.size(), "wrong deadline or valid length");
  check(packet.delivery.outcome == outcome, "wrong delivery disposition");
  for (std::size_t j = 0; j < hop; ++j) {
    const float value = j < expected.size() ? gain * expected[j] : 0.f;
    check(packet.delivery.samples[j] == value, "wrong gain, sample alignment or tail padding");
  }
}

void end(VoiceStream& s, const StreamOptions& o) {
  Packet packet;
  check(s.read(o.first_release + 10s, packet) == Read::End, "missing End or replayed output");
}

void check_delay(std::size_t length) {
  auto rt = make_runtime();
  const auto o = schedule();
  auto s = rt.open(delayed_pipeline(), o);
  check(s->plan().node_count == 4 && s->plan().delay_steps == 2, "delay plan not cumulative");
  const Audio x = signal(length);
  constexpr std::size_t chunks[] = {80, 240, 127, 320, 1, 159};
  std::size_t part = 0;
  for (std::size_t pos = 0; pos < length;) {
    const auto n = std::min(length - pos, chunks[part++ % std::size(chunks)]);
    Audio owned(x.begin() + pos, x.begin() + pos + n);
    send(*s, o.first_sample + pos, owned);
    std::fill(owned.begin(), owned.end(), -1.f);
    pos += n;
  }
  finish(*s);
  check(push(*s, o.first_sample + length, signal(1)) == Push::Closed, "push after finish");
  const auto count = (length + hop - 1) / hop;
  for (std::size_t i = 0; i < count; ++i)
    read_step(*s, o, i, Samples(x).subspan(i * hop, std::min(hop, length - i * hop)), 0.125f);
  end(*s, o);
  const auto m = s->metrics();
  check(m.submitted_samples == length && m.delivered == count && m.enhanced == count &&
        !m.missing && !m.fallback && !m.trace_dropped, "delay chain accounting mismatch");
  Result trace;
  for (std::size_t i = 0; i < count; ++i) {
    check(s->poll_trace(trace), "missing execution trace");
    check(trace.key == Key{s->id(), 1, o.first_sample + i * hop} &&
          trace.valid == std::min(hop, length - i * hop), "trace on wrong timeline");
    check(trace.route.path == ComputePath::CPU, "used unavailable Metal path");
  }
  check(!s->poll_trace(trace), "extra trace for padding or finish");
}

void window_limit() {
  auto rt = make_runtime();
  auto o = schedule();
  o.capacity = 2;
  o.budget = 20ms;
  auto s = rt.open(gain_pipeline(), o);
  const auto x = signal(3 * hop);
  for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    auto pcm = signal(hop+1);
    pcm.back() = invalid;
    rejects<std::invalid_argument>([&] { send(*s,o.first_sample,pcm); }, "invalid raw PCM accepted");
    check(s->metrics().submitted_samples==0,"partial input retained on PCM rejection");
  }
  send(*s, o.first_sample, Samples(x).first(2 * hop));
  idle(*s);
  // The worker has completed. Outstanding delivery slots still limit admission.
  check(push(*s, o.first_sample + 2 * hop, Samples(x).last(1)) == Push::Full,
        "one extra sample escaped the delivery window");
  check(s->metrics().submitted_samples == 2 * hop && s->metrics().window_full == 1,
        "failed push advanced timeline or omitted rejection");
  read_step(*s, o, 0, Samples(x).first(hop), 0.5f);
  send(*s, o.first_sample + 2 * hop, Samples(x).last(hop));
  finish(*s);
  read_step(*s, o, 1, Samples(x).subspan(hop, hop), 0.5f);
  read_step(*s, o, 2, Samples(x).last(hop), 0.5f);
  end(*s, o);
  check(s->metrics().delivered == 3, "reused delivery slot lost a step");
}

void invalid_options() {
  auto rt = make_runtime();
  auto bad = gain_pipeline();
  bad.signature = "unknown";
  rejects<std::invalid_argument>([&] { rt.open(bad); }, "uncalibrated stream accepted");
  rejects<std::invalid_argument>([&] { rt.open({signature, {}}); }, "empty factory accepted");
  for (std::size_t n : {0, 1, 4097}) {
    auto options = schedule();
    options.capacity = n;
    rejects<std::invalid_argument>([&] { rt.open(gain_pipeline(), options); }, "invalid capacity accepted");
  }
  auto o = schedule();
  o.capacity = 2;
  o.budget = 20ms;
  rejects<std::invalid_argument>([&] { rt.open(delayed_pipeline(), o); }, "capacity did not exceed delay");
  o.capacity = 3;
  o.budget = 20ms;
  rejects<std::invalid_argument>([&] { rt.open(delayed_pipeline(), o); }, "budget equal to delay accepted");
  o.budget = 21ms;
  auto good = rt.open(delayed_pipeline(), o);
  check(good->plan().delay_steps == 2, "minimum legal delay configuration rejected");
}

void stream_limit() {
  RuntimeOptions options;
  options.max_streams = 2;
  auto rt = make_runtime(options);
  auto a = rt.open(gain_pipeline(), schedule());
  auto b = rt.open(gain_pipeline(), schedule());
  check(a->id() != b->id(), "duplicate stream id");
  rejects<std::length_error>([&] { rt.open(gain_pipeline()); }, "stream limit ignored");
  a.reset();
  auto c = rt.open(gain_pipeline(), schedule());
  check(c->id() != b->id(), "active id reused");
}

// Hold the callback until a specific API operation has happened. Timeouts are
// guards against broken synchronization, never the signal to advance a test.
struct Gate {
  std::promise<void> started, release;
  std::atomic<bool> timed_out{false};
  void hold() {
    started.set_value();
    if (release.get_future().wait_for(5s) != std::future_status::ready) {
      timed_out = true;
      throw std::runtime_error("worker gate timed out");
    }
  }
  void await() {
    check(started.get_future().wait_for(3s) == std::future_status::ready, "callback did not start");
  }
};

class HoldFirst final : public Processor {
  std::shared_ptr<Gate> gate;
  bool first = true;
 public:
  explicit HoldFirst(std::shared_ptr<Gate> g) : gate(std::move(g)) {}
  StreamSpec spec() const override { return {}; }
  void reset() override {}  // One test barrier for the entire handle lifetime.
  void process(PCM&, const Backend&, MemoryPool&) override {
    if (std::exchange(first, false)) gate->hold();
  }
};

Pipeline gated(const std::shared_ptr<Gate>& gate, bool delay = false) {
  return {signature, [gate, delay](const Backend&) {
    Chain nodes;
    if (delay) nodes.emplace_back(std::make_unique<Delay>());
    nodes.emplace_back(std::make_unique<HoldFirst>(gate));
    nodes.emplace_back(std::make_unique<Gain>(0.5f));
    return nodes;
  }};
}

void reset_in_flight() {
  auto rt = make_runtime();
  auto o = schedule();
  auto gate = std::make_shared<Gate>();
  auto s = rt.open(gated(gate, true), o);
  const auto old = signal(3 * hop + 11);
  send(*s, o.first_sample, old);
  gate->await();
  check(s->metrics().processing.active, "reset had no in-flight work");
  read_step(*s, o, 0, Samples(old).first(hop), 0.f, 1, Outcome::Missing);
  o.first_release = Clock::now() + 100ms;
  o.first_sample = 8675309;
  s->reset(o.first_release, o.first_sample);
  auto m = s->metrics();
  check(m.epoch == 2 && m.delivered == 0 && m.submitted_samples == 0 && m.missing == 0,
        "epoch counters not reset");
  const auto fresh = signal(2 * hop + 37, 60);
  check(push(*s, o.first_sample + 1, fresh) == Push::OutOfOrder, "accepted a discontinuity");
  send(*s, o.first_sample, fresh);
  gate->release.set_value();
  finish(*s);
  for (std::size_t i = 0; i < 3; ++i)
    read_step(*s, o, i, Samples(fresh).subspan(i * hop, i == 2 ? 37 : hop), 0.5f, 2);
  end(*s, o);
  m = s->metrics();
  check(!gate->timed_out && m.processing.stale == 1 && m.delivered == 3 && m.enhanced == 3 &&
        m.submitted_samples == fresh.size() && !m.fallback && !m.missing, "stale work affected new epoch");
  Result trace;
  while (s->poll_trace(trace)) check(trace.key.epoch == 2, "published stale completion");
}

void late_delivery(LateAction action) {
  auto rt = make_runtime();
  auto o = schedule();
  if (action == LateAction::AlignedInput) o.late = action;  // Also verify the default.
  auto gate = std::make_shared<Gate>();
  auto s = rt.open(gated(gate), o);
  const auto original = signal(hop);
  auto mutable_input = original;
  send(*s, o.first_sample, mutable_input);
  gate->await();
  std::fill(mutable_input.begin(), mutable_input.end(), -1.f);
  const bool raw = action == LateAction::AlignedInput;
  read_step(*s, o, 0, original, raw ? 1.f : 0.f, 1, raw ? Outcome::Fallback : Outcome::Missing);
  gate->release.set_value();
  idle(*s);
  const auto second = signal(hop, 94);
  send(*s, o.first_sample + hop, second);
  finish(*s);
  read_step(*s, o, 1, second, 0.5f);
  end(*s, o);
  const auto m = s->metrics();
  check(!gate->timed_out && m.delivered == 2 && m.enhanced == 1 && m.late_results == 1 &&
        m.fallback == (raw ? 1u : 0u) && m.missing == (raw ? 0u : 1u), "late output accounting mismatch");
  Result trace;
  check(s->poll_trace(trace) && trace.key.sample == o.first_sample, "late completion missing from trace");
  check(s->poll_trace(trace) && trace.key.sample == o.first_sample + hop && !s->poll_trace(trace),
        "late result replayed or trace reordered");
}

void child_lifetime() {
  std::weak_ptr<const Backend> weak;
  std::weak_ptr<int> pipeline_state;
  std::unique_ptr<VoiceStream> s;
  std::unique_ptr<BackgroundLane> lane;
  auto o = schedule();
  {
    auto cpu = std::make_shared<CPUBackend>();
    weak = cpu;
    VoiceRuntime rt(cpu, nullptr, {{signature, {100, 1}}});
    auto token = std::make_shared<int>(42);
    pipeline_state = token;
    s = rt.open({signature, [token](const Backend& backend) {
      check(*token == 42, "factory lost shared state");
      return gain_pipeline().create(backend);
    }}, o);
    lane = rt.background();
  }
  check(!weak.expired() && !pipeline_state.expired(), "runtime facade destroyed live resources");
  auto x = signal(hop);
  send(*s, o.first_sample, x);
  finish(*s);
  read_step(*s, o, 0, x, 0.5f);
  end(*s, o);
  s.reset();
  check(pipeline_state.expired() && !weak.expired(), "stream and runtime leases not independent");
  check(lane->try_submit(signature, [weak](const Backend& b) {
    check(weak.lock().get() == &b, "background lane invoked wrong backend");
  }), "orphaned background handle rejected work");
  lane->wait();
  check(lane->completed() == 1, "orphaned lane completion lost");
  lane.reset();
  check(weak.expired(), "last child failed to release runtime resources");
}

void background() {
  RuntimeOptions limits;
  limits.max_streams = 1;
  limits.max_background = 1;
  auto rt = make_runtime(limits);
  auto lane = rt.background();
  rejects<std::length_error>([&] { rt.background(); }, "background limit ignored");
  rejects<std::invalid_argument>([&] { lane->try_submit("unknown", [](const Backend&) {}); },
                                 "unknown background signature accepted");
  rejects<std::invalid_argument>([&] { lane->try_submit(signature, {}); }, "accepted empty task");
  auto gate = std::make_shared<Gate>();
  check(lane->try_submit(signature, [gate](const Backend&) { gate->hold(); }), "first task rejected");
  gate->await();
  check(!lane->try_submit(signature, [](const Backend&) {}), "overlapping work on same lane accepted");
  const auto o = schedule();
  auto s = rt.open(gain_pipeline(), o);
  auto x = signal(hop);
  send(*s, o.first_sample, x);
  gate->release.set_value();
  lane->wait();
  lane->wait();
  check(!gate->timed_out && lane->completed() == 1, "background double-counted or timed out");
  finish(*s);
  read_step(*s, o, 0, x, 0.5f);
  end(*s, o);
  check(lane->try_submit(signature, [](const Backend&) { throw std::domain_error("expected"); }),
        "completed lane could not be reused");
  rejects<std::domain_error>([&] { lane->wait(); }, "background failure swallowed");
  check(lane->completed() == 1, "failed job counted as completed");
  auto completed = std::make_shared<std::atomic<bool>>(false);
  check(lane->try_submit(signature, [completed](const Backend&) { *completed = true; }),
        "failed job stranded the lane");
  lane.reset();
  check(*completed, "lane destruction did not drain callback");
  auto replacement = rt.background();
  check(!replacement->completed(), "completion count leaked across lanes");
}

const BackgroundBatch slices{{"bg/1", "bg/2", "bg/4", "bg/8"}, 15, 9ms};
constexpr auto no_work = [](const Backend&, BackgroundSlice) {};

CostTable slice_costs() {
  CostTable costs{{signature, {4000, 100}}};
  double us = 1000;
  for (const auto& name : slices.signatures) {
    costs.emplace(name, ServiceCost{us, 1, 500, 100, false});
    us *= 2;
  }
  return costs;
}

void ordinary_background_priority() {
  // A running job occupies the CPU worker. An ordinary pending background
  // task must not inflate foreground backlog or make it switch to Metal.
  auto cpu = std::make_shared<CPUBackend>();
  auto gpu = std::make_shared<CPUBackend>();
  VoiceRuntime rt(cpu, gpu, {{"hold", {1, 1, 0, 0, false}},
                             {"large", {1e9, 1e9, 0, 0, false}}, {signature, {100, 200}}});
  auto running = rt.background();
  auto queued = rt.background();
  auto gate = std::make_shared<Gate>();
  check(running->try_submit("hold", [gate](const Backend&) { gate->hold(); }), "hold failed");
  gate->await();
  check(queued->try_submit("large", [](const Backend&) {}), "ordinary background rejected");
  auto options = schedule();
  auto stream = rt.open(gain_pipeline(), options);
  send(*stream, options.first_sample, signal(hop));
  // With the wrong priority the only eligible fast route would be idle Metal.
  const bool escaped = stream->wait(50ms);
  gate->release.set_value();
  running->wait();
  queued->wait();
  idle(*stream);
  Result r;
  check(!escaped && stream->poll_trace(r) && r.route.path == ComputePath::CPU &&
        r.route.backlog_us.cpu_us <= 1 && queued->completed() == 1,
        "ordinary background was included in the foreground queue");
}

void sliced_validation() {
  RuntimeOptions options;
  options.policy = RoutingPolicy::MetalOnly;
  auto cpu = std::make_shared<CPUBackend>();
  VoiceRuntime rt(cpu, std::make_shared<CPUBackend>(), slice_costs(), options);
  auto lane = rt.background();
  rejects<std::invalid_argument>([&] { rt.estimate("unknown"); }, "unknown cost estimate");
  rejects<std::invalid_argument>([&] { lane->try_submit_sliced(slices, {}); }, "empty sliced work");
  auto invalid = [&](BackgroundBatch batch) {
    rejects<std::invalid_argument>([&] { lane->try_submit_sliced(batch, no_work); },
                                   "invalid slice plan accepted");
  };
  auto plan = slices;
  plan.steps = 0;
  invalid(plan);
  plan = slices;
  plan.quantum = 0us;
  invalid(plan);
  for (const char* bad : {"unknown", "bg/2", signature}) {
    plan = slices;
    plan.signatures[0] = bad;
    invalid(plan);
  }
  std::size_t offset = 0, retired = 0;
  check(lane->try_submit_sliced(slices, [&](const Backend& backend, BackgroundSlice slice) {
    check(&backend == cpu.get() && slice.offset == offset && slice.budget_us == 8000,
          "wrong pinned backend, offset or guard");
    check(retired < 4 && slice.steps == (8u >> retired), "incorrect non-power-of-two tail");
    offset += slice.steps;
  }, [&](const RouteResult& route) {
    check(route.path == ComputePath::CPU && route.service_us.cpu_us == (8000u >> retired),
          "wrong slice profile or route");
    ++retired;
  }), "valid batch rejected");
  lane->wait();
  lane->wait();
  check(offset == 15 && retired == 4 && lane->completed() == 1,
        "slices counted as separate batches or retired twice");
}

void sliced_load_change() {
  VoiceRuntime rt(std::make_shared<CPUBackend>(), nullptr, slice_costs());
  std::unique_ptr<VoiceStream> first, second;
  auto plan = slices;
  plan.steps = 21;
  std::vector<std::size_t> sizes;
  std::vector<double> budgets;
  auto lane = rt.background();
  // Change the reservation *between* consecutive slices of the same batch.
  check(lane->try_submit_sliced(plan, [&](const Backend&, BackgroundSlice slice) {
    sizes.push_back(slice.steps);
    budgets.push_back(slice.budget_us);
  }, [&](const RouteResult&) {
    if (sizes.size() == 1) first = rt.open(gain_pipeline());
    if (sizes.size() == 2) second = rt.open(gain_pipeline());
    if (sizes.size() == 3) { first.reset(); second.reset(); }
  }), "load-change batch rejected");
  lane->wait();
  check(sizes == std::vector<std::size_t>{8, 4, 1, 8} &&
        budgets == std::vector<double>{8000, 4000, 0, 8000},
        "did not refresh foreground reserve, make one-step progress, or reclaim released time");
}

void sliced_worker_change() {
  RuntimeOptions options;
  options.cpu_workers = 2;
  VoiceRuntime rt(std::make_shared<CPUBackend>(), nullptr, slice_costs(), options);
  auto first = rt.open(gain_pipeline());
  auto second = rt.open(gain_pipeline());
  check(rt.active_cpu_workers() == 2, "wrong initial CPU count");
  rejects<std::invalid_argument>([&] { rt.set_active_cpu_workers(0); }, "accepted zero workers");
  rejects<std::invalid_argument>([&] { rt.set_active_cpu_workers(3); }, "exceeded pool size");
  auto batch = slices;
  batch.steps = 9;
  std::vector<double> budgets;
  std::vector<std::size_t> sizes;
  auto lane = rt.background();
  // Two open 4 ms streams reserve 4 ms with two workers, 8 ms with one.
  // Resize on the coordinator between slices without replacing any handle.
  check(lane->try_submit_sliced(batch, [&](const Backend&, BackgroundSlice slice) {
    budgets.push_back(slice.budget_us);
    sizes.push_back(slice.steps);
  }, [&](const RouteResult& route) {
    if (sizes.size() == 1) rt.set_active_cpu_workers(1);
    if (sizes.size() == 2) {
      check(route.worker == 0 && rt.active_cpu_workers() == 1, "inactive worker took a slice");
      rt.set_active_cpu_workers(2);
    }
  }), "resize batch rejected");
  lane->wait();
  check(budgets == std::vector<double>{4000, 0, 4000} &&
        sizes == std::vector<std::size_t>{4, 1, 4} && lane->completed() == 1 &&
        rt.active_cpu_workers() == 2, "slicer ignored live CPU capacity");
}

void sliced_learning() {
  auto costs = slice_costs();
  costs.at("bg/8").cpu_us = 1e8;  // A no-op reliably falls below the lower clamp.
  RuntimeOptions options;
  options.policy = RoutingPolicy::CPUOnly;
  options.online_costs = true;
  VoiceRuntime rt(std::make_shared<CPUBackend>(), nullptr, costs, options);
  auto lane = rt.background();
  auto run = [&](std::chrono::microseconds quantum) {
    auto batch = slices;
    batch.steps = 8;
    batch.quantum = quantum;
    std::vector<std::size_t> sizes;
    check(lane->try_submit_sliced(batch, [&](const Backend&, BackgroundSlice slice) {
      sizes.push_back(slice.steps);
    }), "learning batch rejected");
    lane->wait();
    return sizes;
  };
  check(run(90s) == std::vector<std::size_t>{4, 4}, "ignored initial calibration");
  for (int i = 0; i < 2; ++i)
    check(run(101s) == std::vector<std::size_t>{8}, "failed to measure full batch");
  const auto cost = rt.estimate("bg/8");
  check(cost.cpu_us < 89e6 && cost.metal_us == 1 && cost.cpu_process_us == 500 &&
        cost.metal_process_us == 100 && !cost.metal_eligible,
        "runtime failed to learn pinned elapsed time independently");
  check(run(90s) == std::vector<std::size_t>{8}, "slicer reused stale cost from a previous batch");
}

void sliced_lifetime() {
  std::unique_ptr<BackgroundLane> lane;
  {
    VoiceRuntime rt(std::make_shared<CPUBackend>(), nullptr, slice_costs());
    lane = rt.background();
  }
  auto gate = std::make_shared<Gate>();
  check(lane->try_submit_sliced(slices, [gate](const Backend&, BackgroundSlice slice) {
    if (!slice.offset) gate->hold();
  }), "first sliced job rejected");
  gate->await();
  check(!lane->try_submit_sliced(slices, no_work) && !lane->try_submit("bg/1", [](const Backend&) {}),
        "accepted overlapping work during a slice");
  gate->release.set_value();
  lane->wait();

  auto regular = std::make_shared<Gate>();
  std::size_t observed = 0;
  check(lane->try_submit("bg/1", [regular](const Backend&) { regular->hold(); },
                         [&](const RouteResult&) { ++observed; }), "ordinary job rejected");
  regular->await();
  check(!lane->try_submit_sliced(slices, no_work), "slices overlapped ordinary work");
  regular->release.set_value();
  std::size_t attempts = 0;
  const auto until = Clock::now() + 3s;
  while (!lane->try_submit_sliced(slices, [&](const Backend&, BackgroundSlice slice) {
    ++attempts;
    if (slice.offset) throw std::domain_error("second slice failed");
  }, [&](const RouteResult&) { ++observed; })) {
    check(Clock::now() < until, "ordinary work did not retire on next submission");
    std::this_thread::yield();
  }
  rejects<std::domain_error>([&] { lane->wait(); }, "slice exception swallowed");
  lane->wait();
  check(attempts == 2 && observed == 2 && lane->completed() == 2,
        "failed slice retried, observed as successful, or counted as a batch");
  auto drained = std::make_shared<std::atomic<std::size_t>>(0);
  check(lane->try_submit_sliced(slices, [drained](const Backend&, BackgroundSlice slice) {
    *drained += slice.steps;
  }), "failed slice stranded the lane");
  lane.reset();
  check(*drained == slices.steps, "destructor failed to drain the entire batch");
}

void backend_validation() {
  rejects<std::invalid_argument>([] {
    VoiceRuntime invalid(nullptr, nullptr, {{signature, {1, 2}}});
  }, "missing CPU backend accepted");
  RuntimeOptions limits;
  limits.policy = RoutingPolicy::MetalOnly;
  rejects<std::invalid_argument>([&] { make_runtime(limits); }, "Metal-only selected without Metal backend");
  limits.policy = RoutingPolicy::FastestIsolated;
  limits.max_background = 0;
  auto rt = make_runtime(limits);
  rejects<std::length_error>([&] { rt.background(); }, "disabled background lane created");
  auto o = schedule();
  auto s = rt.open(gain_pipeline(), o);
  const auto x = signal(hop);
  send(*s, o.first_sample, x);
  finish(*s);
  read_step(*s, o, 0, x, 0.5f);
  Result trace;
  check(s->poll_trace(trace) && trace.route.path == ComputePath::CPU, "cheaper missing backend selected");
}

void routing_deadlines() {
  RuntimeOptions limits;
  limits.policy = RoutingPolicy::MinimizeCPU;
  limits.deadline_guard = -1us;
  rejects<std::invalid_argument>([&] { make_runtime(limits); }, "negative route guard accepted");
  limits.deadline_guard = 4ms;
  // Distinct CPU objects exercise the routing protocol without real hardware.
  auto host = std::make_shared<CPUBackend>();
  auto gpu = std::make_shared<CPUBackend>();
  VoiceRuntime rt(host, gpu, {{signature, {100, 20000, 90, 50}},
                              {"background", {200, 100, 0, 0, false}}}, limits);
  auto o = schedule();
  o.budget = 24ms;
  rejects<std::invalid_argument>([&] { rt.open(delayed_pipeline(), o); },
                                 "guard and delays exhausted entire budget");
  o.budget = 30ms;
  o.first_release = Clock::now() + 5s;
  auto s = rt.open(delayed_pipeline(), o);
  const auto x = signal(4 * hop + 19);
  send(*s, o.first_sample, Samples(x).first(71));
  send(*s, o.first_sample + 71, Samples(x).subspan(71));
  finish(*s);
  for (std::size_t i = 0; i < 5; ++i) {
    Result result;
    check(s->poll_trace(result) && result.route.path == ComputePath::Metal &&
          result.route.remaining_us, "missing deadline on delayed stream or tail");
    // The decision instant is bounded by the source enqueue and callback.
    auto due = deadline(o, i) - limits.deadline_guard;
    using Micros = std::chrono::duration<double, std::micro>;
    check(*result.route.remaining_us >= Micros(due - result.started).count() &&
          *result.route.remaining_us <= Micros(due - result.enqueued).count(),
          "routing deadline did not follow the delayed output position");
    read_step(*s, o, i, Samples(x).subspan(i * hop, i == 4 ? 19 : hop), 0.125f);
  }
  end(*s, o);
  o.first_release = Clock::now() - 5s;
  o.first_sample = 23;
  s->reset(o.first_release, o.first_sample);
  send(*s, o.first_sample, Samples(x).first(19));
  finish(*s);
  Result result;
  check(s->poll_trace(result) && result.route.path == ComputePath::CPU &&
        result.route.remaining_us && *result.route.remaining_us < 0,
        "reset reused the old deadline during a short-stream flush");
  read_step(*s, o, 0, Samples(x).first(19), 0.f, 2, Outcome::Missing);
  auto lane = rt.background();
  check(lane->try_submit("background", [&](const Backend& b) {
    check(&b == host.get(), "pinned background task reached Metal");
  }), "background task rejected");
  lane->wait();
  check(lane->completed() == 1, "pinned background task did not complete");
}

void partial_and_trace() {
  auto rt = make_runtime();
  auto o = schedule();
  o.capacity = 2;
  o.budget = 20ms;
  auto s = rt.open(gain_pipeline(), o);
  const auto x = signal(4 * hop + 17);
  for (std::size_t i = 0; i < 4; ++i) {
    const auto chunk = Samples(x).subspan(i * hop, hop);
    send(*s, o.first_sample + i * hop, chunk);
    idle(*s);
    read_step(*s, o, i, chunk, 0.5f);
  }
  const auto tail = Samples(x).last(17);
  send(*s, o.first_sample + 4 * hop, tail);
  Packet p;
  check(s->read(deadline(o, 4), p) == Read::Pending, "unsealed partial block was delivered");
  finish(*s);
  check(s->read(deadline(o, 4), p) == Read::Ready && p.valid == 17 && p.key.sample == o.first_sample + 4 * hop &&
        p.delivery.outcome == Outcome::Enhanced, "sealed partial block did not arrive");
  for (std::size_t i = 0; i < hop; ++i)
    check(p.delivery.samples[i] == (i < 17 ? tail[i] * 0.5f : 0.f), "reused slot contaminated tail");
  end(*s, o);
  const auto stats = s->metrics();
  check(stats.delivered == 5 && stats.enhanced == 5 && stats.trace_dropped == 3,
        "slow trace reader affected audio or trace accounting");
  Result r;
  check(s->poll_trace(r) && r.key.sample == o.first_sample + 3 * hop, "trace ring lost penultimate step");
  check(s->poll_trace(r) && r.key.sample == o.first_sample + 4 * hop && !s->poll_trace(r),
        "trace ring did not keep exactly its last two results");
}
}  // namespace

int main() {
  // Also bound error paths involving a regressed blocking destructor or wait().
  std::promise<void> done;
  std::thread watchdog([finished = done.get_future()] {
    if (finished.wait_for(45s) != std::future_status::ready) {
      std::cerr << "[TIMEOUT] VoiceRuntime tests exceeded 45s\n";
      std::_Exit(1);
    }
  });
  int passed = 0, failed = 0;
  const auto test = [&](const char* name, auto fn) {
    try {
      fn();
      ++passed;
      std::cout << "[PASS] " << name << std::endl;
    } catch (const std::exception& e) {
      ++failed;
      std::cerr << "[FAIL] " << name << " - " << e.what() << std::endl;
    } catch (...) {
      ++failed;
      std::cerr << "[FAIL] " << name << " - unknown exception" << std::endl;
    }
  };
  test("admission ramp, slot and worker bounds", admission_ramp);
  test("admission forecast and retained sessions", admission_budget);
  test("admission worker shrink hysteresis", admission_hysteresis);
  test("admission congestion, cooldown and recovery", admission_congestion);
  test("admission limits and invalid observations", admission_validation);
  test("two delays / empty finish", [] { check_delay(0); });
  test("two delays / sub-hop input", [] { check_delay(37); });
  test("two delays / single full step", [] { check_delay(hop); });
  test("two delays / exact multiple", [] { check_delay(4 * hop); });
  test("two delays / variable blocks and tail", [] { check_delay(8 * hop + 73); });
  test("bounded unconsumed window and retry", window_limit);
  test("invalid configurations and signatures", invalid_options);
  test("stream limit and reservation release", stream_limit);
  test("reset with old callback in flight", reset_in_flight);
  test("default silence and late completion", [] { late_delivery(LateAction::Silence); });
  test("opt-in aligned fallback and late completion", [] { late_delivery(LateAction::AlignedInput); });
  test("stream and background outlive runtime facade", child_lifetime);
  test("background admission, failure and drain", background);
  test("ordinary background yields to pending foreground", ordinary_background_priority);
  test("slice validation, CPU pinning and uneven tail", sliced_validation);
  test("slice budgets follow foreground handles", sliced_load_change);
  test("slice budgets follow active CPU workers", sliced_worker_change);
  test("slice sizes follow online costs across batches", sliced_learning);
  test("mixed background admission, exceptions and drain", sliced_lifetime);
  test("backend validation and CPU fallback", backend_validation);
  test("CPU-aware deadlines, delay, tail and reset", routing_deadlines);
  test("partial input and independent trace overflow", partial_and_trace);
  done.set_value();
  watchdog.join();
  std::cout << "VoiceRuntime tests: " << passed << " passed, " << failed << " failed\n";
  return failed ? 1 : 0;
}
