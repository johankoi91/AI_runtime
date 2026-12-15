// Model-free end-to-end tests through the public VoiceRuntime handles.
#include "runtime/cpu_backend.h"
#include "runtime/voice_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <iterator>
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
  test("backend validation and CPU fallback", backend_validation);
  test("partial input and independent trace overflow", partial_and_trace);
  done.set_value();
  watchdog.join();
  std::cout << "VoiceRuntime tests: " << passed << " passed, " << failed << " failed\n";
  return failed ? 1 : 0;
}
