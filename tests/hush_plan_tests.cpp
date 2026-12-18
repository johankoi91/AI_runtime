// Compare static and generic Hush execution on real PCM, including state handoff.
// No timing or external inference engine is involved in these checks.
#include "runtime/hush_plan.h"
#include "runtime/hush_session.h"
#include "runtime/metal_backend.h"
#include "runtime/voice_runtime.h"
#include "runtime/voiceflow_hush.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace runtime;
using Audio = std::vector<float>;
using Frames = std::vector<AudioFrame>;
using Input = std::span<const AudioFrame>;
constexpr std::size_t hop = 160;
constexpr double tolerance = 5e-5;

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

double difference(std::span<const float> a, std::span<const float> b) {
  check(a.size() == b.size() && !a.empty(), "output length changed");
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double delta = std::abs(double(a[i]) - b[i]);
    if (!std::isfinite(delta)) throw std::runtime_error("non-finite output");
    worst = std::max(worst, delta);
  }
  return worst;
}

double compare(std::span<const float> actual, std::span<const float> expected,
               const std::string& label) {
  const auto error = difference(actual, expected);
  check(error <= tolerance, label + " max_abs=" + std::to_string(error));
  return error;
}

Frames read_frames(const char* path) {
  auto samples = read_wav_mono16(path);
  check(samples.size() >= 96 * hop, "need at least 96 hops of speech");
  samples.resize((samples.size() + hop - 1) / hop * hop, 0.f);
  Frames frames;
  for (auto p = samples.begin(); p != samples.end(); p += hop)
    frames.push_back(AudioFrame::mono_16k({p, p + hop}));
  // Include a trailing silent step so the overlap-add tail participates too.
  frames.push_back(AudioFrame::mono_16k(Audio(hop, 0.f)));
  return frames;
}

// A plan returns both model outputs before spectral synthesis, and exports the
// two padding windows plus five independent GRU states for the generic executor.
void graph_outputs(const HushModel& model, Input input) {
  auto plan = HushPlan::compile(model);
  check(plan && plan->workspace_bytes() > 0, "reference layout did not compile");
  const auto bytes = plan->workspace_bytes();
  AcceleratedCPU cpu;
  HushStreamSession generic(model, cpu);
  HushFrontend frontend(model.config);
  OnnxStreamState enc, erb, df;
  MemoryPool pool;
  std::array<float, 32> mask{}, first_mask{};
  std::array<float, 640> coefs{}, first_coefs{};
  double mask_error = 0, coef_error = 0, state_error = 0;
  auto check_state = [&](const auto& actual, const auto& expected) {
    check(actual.size() == expected.size(), "exported state count changed");
    for (const auto& [name, ref] : expected) {
      const auto& got = actual.at(name);
      check(got.shape() == ref.shape() && got.is_contiguous() && ref.is_contiguous(),
            name + " state layout changed");
      state_error = std::max(state_error, compare({got.template data<float>(), got.numel()},
                                                 {ref.template data<float>(), ref.numel()}, name));
    }
  };
  for (std::size_t i = 0; i < input.size(); ++i) {
    auto features = frontend.process(input[i]);
    const float *x = features.erb.data<float>(), *y = features.df.data<float>();
    plan->run(x, y, mask.data(), coefs.data());
    pool.reset();
    auto encoded = generic.process_encoder({
        {"feat_erb", Tensor::from_vector({1, 1, 1, 32}, {x, x + 32})},
        {"feat_spec", Tensor::from_vector({1, 2, 1, 64}, {y, y + 128})}}, pool, &enc);
    auto decoded = generic.process_decoders(encoded, {}, {}, pool, &erb, &df);
    const auto& m = decoded.erb.at("m");
    const auto& c = decoded.df.at("coefs");
    mask_error = std::max(mask_error, compare(mask, {m.data<float>(), m.numel()}, "mask"));
    coef_error = std::max(coef_error, compare(coefs, {c.data<float>(), c.numel()}, "coefficients"));
    if (!i) {
      first_mask = mask;
      first_coefs = coefs;
    }
    OnnxStreamState a, b, d;
    plan->export_state(a, b, d);
    check_state(a.padding, enc.padding);
    check_state(a.recurrent, enc.recurrent);
    check_state(b.recurrent, erb.recurrent);
    check_state(d.recurrent, df.recurrent);
    if (i == 3) {
      // Reject malformed imports atomically, including an error in the last
      // hidden tensor after the two padding windows have been inspected.
      auto malformed = df;
      malformed.recurrent.at("/df_gru/gru/GRU_2") = Tensor::zeros({1, 1, 256});
      malformed.recurrent.at("/df_gru/gru/GRU_2").data<float>()[255] =
          std::numeric_limits<float>::quiet_NaN();
      bool rejected = false;
      try { plan->import_state(enc, erb, malformed); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected, "accepted a non-finite recurrent state");
      for (std::size_t offset : {std::size_t{0}, std::size_t{1}}) {
        rejected = false;
        try {
          malformed.recurrent.at("/df_gru/gru/GRU_2") =
              Tensor(DType::Float32, {1, 1, 256}, Buffer{}, {}, offset);
          plan->import_state(enc, erb, malformed);
        } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "accepted an unbacked state tensor");
      }
      OnnxStreamState unchanged, u, v;
      plan->export_state(unchanged, u, v);
      check_state(unchanged.padding, a.padding);
      check_state(unchanged.recurrent, a.recurrent);
      check_state(u.recurrent, b.recurrent);
      check_state(v.recurrent, d.recurrent);
    }
    if (i % 7 == 4) {
      plan->reset();
      plan->import_state(enc, erb, df);
    }
  }
  check(enc.padding.size() == 2 && enc.recurrent.size() == 1 && erb.recurrent.size() == 1 &&
        df.recurrent.size() == 3, "expected two causal windows and five hidden states");
  plan->reset();
  frontend.reset();
  const auto first = frontend.process(input.front());
  plan->run(first.erb.data<float>(), first.df.data<float>(), mask.data(), coefs.data());
  compare(mask, first_mask, "reset mask");
  compare(coefs, first_coefs, "reset coefficients");
  check(plan->workspace_bytes() == bytes, "workspace changed between steps");
  std::cout << "graph workspace=" << bytes << " mask=" << mask_error
            << " coefs=" << coef_error << " retained_state=" << state_error << '\n';
}

struct Stream {
  HushStreamSession session;
  MemoryPool pool;
  Stream(const HushModel& model, const Backend& backend) : session(model, backend) {}

  Audio feed(Input input, const Backend& backend, std::size_t batch, bool planned) {
    session.set_backend(backend);
    check(session.uses_static_plan() == planned, "unexpected execution path before input");
    Audio out;
    while (!input.empty()) {
      auto chunk = input.first(std::min(input.size(), batch));
      pool.reset();
      Frames result;
      if (batch == 1) {
        result.push_back(session.process_audio(chunk.front(), "feat_erb", "feat_spec", "m", backend, pool));
      } else {
        result = session.process_audio_batch({chunk.begin(), chunk.end()}, "feat_erb", "feat_spec",
                                             "m", backend, pool);
      }
      check(session.uses_static_plan() == planned, "batch silently changed execution path");
      check(result.size() == chunk.size(), "wrong number of output frames");
      for (const auto& f : result) {
        check(f.sample_count() == hop, "wrong hop length");
        out.insert(out.end(), f.samples().begin(), f.samples().end());
      }
      input = input.subspan(chunk.size());
    }
    return out;
  }
};

void fixed_batches(const HushModel& model, Input input) {
  PlannedCPU planned;
  AcceleratedCPU accelerated;
  CPUBackend scalar;
  Audio baseline;
  for (auto batch : {1, 2, 4, 8, 32}) {
    auto ref = Stream(model, scalar).feed(input, scalar, batch, false);
    auto fast = Stream(model, accelerated).feed(input, accelerated, batch, false);
    auto output = Stream(model, planned).feed(input, planned, batch, true);
    if (baseline.empty()) baseline = ref;
    compare(output, baseline, "batch partition");
    const auto cpu = compare(output, ref, "planned vs scalar");
    const auto generic = compare(output, fast, "planned vs accelerated");
    std::cout << "batch=" << batch << " samples=" << output.size()
              << " scalar=" << cpu << " accelerated=" << generic << '\n';
  }
}

void stateful(const HushModel& model, Input a, Input b) {
  PlannedCPU planned;
  AcceleratedCPU accelerated;
  CPUBackend scalar;
  auto ref_a = Stream(model, scalar).feed(a, scalar, 8, false);
  auto ref_b = Stream(model, scalar).feed(b, scalar, 8, false);
  check(difference(ref_a, ref_b) > tolerance, "test inputs must yield distinct signals");
  auto piece = [](const Audio& audio, int start, int count) {
    return std::span(audio).subspan(start * hop, count * hop);
  };
  Stream left(model, planned), right(model, planned);
  compare(left.feed(a.first(31), planned, 4, true), piece(ref_a, 0, 31), "first stream");
  compare(right.feed(b.first(19), planned, 2, true), piece(ref_b, 0, 19), "second stream");
  left.session.reset();
  check(left.session.frame_index() == 0, "reset retained frame position");
  compare(left.feed(a, planned, 32, true), ref_a, "reset of static stream");
  compare(right.feed(b.subspan(19), planned, 8, true), piece(ref_b, 19, b.size() - 19),
          "reset crossed into another stream");

  // Leave on both odd and even hops to exercise both recurrent state buffers.
  for (int split : {1, 2, 31, 32}) {
    Stream switching(model, planned);
    compare(switching.feed(a.first(split), planned, 8, true), piece(ref_a, 0, split), "static prefix");
    int pos = split;
    for (const Backend* backend : std::array<const Backend*, 4>{&accelerated, &planned, &scalar, &planned}) {
      compare(switching.feed(a.subspan(pos, 13), *backend, 4, backend == &planned), piece(ref_a, pos, 13),
              "state handoff at hop " + std::to_string(pos));
      pos += 13;
    }
    switching.session.reset();
    compare(switching.feed(b, planned, 8, true), ref_b, "reset after handoff");
  }
  Stream late(model, accelerated);
  late.feed(a.first(8), accelerated, 4, false);
  compare(late.feed(a.subspan(8), planned, 1, true), piece(ref_a, 8, a.size() - 8),
          "late opt-in lost generic history");

  struct Trace final : TraceSink {
    int nodes = 0;
    void emit(std::string_view, std::string_view event, std::string_view,
              std::size_t, double) override {
      if (event == "node_complete") ++nodes;
    }
  } trace;
  Stream traced(model, planned);
  traced.feed(a.first(9), planned, 32, true);
  traced.session.set_trace_sink(&trace);
  compare(traced.feed(a.subspan(9, 7), planned, 1, false), piece(ref_a, 9, 7), "trace on");
  check(trace.nodes > 0, "traced interval did not execute generic nodes");
  traced.session.set_trace_sink(nullptr);
  compare(traced.feed(a.subspan(16, 8), planned, 4, true), piece(ref_a, 16, 8), "trace off");
  traced.session.set_trace_sink(&trace);
  traced.session.reset();
  traced.session.set_trace_sink(nullptr);
  compare(traced.feed(b.first(14), planned, 1, true), piece(ref_b, 0, 14), "reset during trace");

  // Real Metal callbacks exercise compute submission, synchronization and
  // state transfer. A missing GPU is a failed hardware test, never a CPU pass.
  MetalBackend gpu;
  Stream mixed(model, planned);
  double worst = 0;
  int transitions = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const bool use_gpu = i % 2 != 0;
    const Backend& backend = use_gpu ? static_cast<const Backend&>(gpu) : planned;
    worst = std::max(worst, compare(mixed.feed(a.subspan(i, 1), backend, 1, !use_gpu),
                                    piece(ref_a, i, 1), "forced CPU/Metal switch"));
    if (i) ++transitions;
  }
  mixed.session.reset();
  compare(mixed.feed(b.first(8), gpu, 1, false), piece(ref_b, 0, 8), "Metal reset");
  compare(mixed.feed(b.subspan(8, 8), planned, 1, true), piece(ref_b, 8, 8), "Metal to plan");
  std::cout << "forced_cpu_metal_transitions=" << transitions << " max_abs=" << worst << '\n';
}

void expired_batches(const HushModel& model, Input input) {
  PlannedCPU cpu;
  CPUBackend reference;
  const auto expected = Stream(model, reference).feed(input, reference, 1, false);
  for (int gap : {1, 2, 8, 17, 32}) {
    for (bool fast : {false, true}) {
      Stream s(model, cpu);
      constexpr int warm = 32;
      s.feed(input.first(warm), cpu, 4, true);
      Frames expired(input.begin() + warm, input.begin() + warm + gap);
      s.pool.reset();
      s.session.advance_expired(expired, s.pool, fast);
      const auto offset = warm + gap;
      const auto actual = s.feed(input.subspan(offset, 12), cpu, 1, true);
      const auto wanted = std::span(expected).subspan(offset * hop, 12 * hop);
      const auto first = compare(std::span(actual).first(hop), wanted.first(hop), "first after gap");
      const auto tail = compare(std::span(actual).subspan(hop), wanted.subspan(hop), "tail after gap");
      std::cout << "expired=" << gap << " fast=" << fast << " first=" << first
                << " next_11=" << tail << '\n';
    }
  }
  Stream generic(model, reference);
  generic.session.advance_expired({input.begin(), input.begin() + 8}, generic.pool, true);
  compare(generic.feed(input.subspan(8, 12), reference, 1, false),
          std::span(expected).subspan(8 * hop, 12 * hop), "generic expired fallback");
}

void stream_expiry(const HushModel& model, Input input) {
  using namespace runtime::voiceflow;
  using namespace std::chrono_literals;
  constexpr auto hop = runtime::voiceflow::hop;
  auto cpu = std::make_shared<PlannedCPU>();
  VoiceRuntime engine(cpu, nullptr, {{"hush", {100, 100}}});
  Audio prefix;
  for (int i = 0; i < 8; ++i)
    prefix.insert(prefix.end(), input[i].samples().begin(), input[i].samples().end());
  const auto reference = Stream(model, *cpu).feed(input.first(20), *cpu, 1, true);
  for (int mode : {0, 1, 2, 3}) {
    const bool enabled = mode != 0, protect = mode == 2, observe = mode == 3;
    std::size_t observed = 0;
    StreamOptions options;
    options.first_release = Clock::now() - 2s;
    options.fast_catch_up = enabled;
    options.late = LateAction::AlignedInput;
    auto s = engine.open({"hush", [&](const Backend& backend) {
      Chain chain;
      std::function<void(const PCM&)> recorder;
      if (observe) recorder = [&](const PCM&) { ++observed; };
      chain.emplace_back(std::make_unique<Hush>(model, backend, protect, recorder));
      chain.emplace_back(std::make_unique<Gain>(1.f));
      return chain;
    }}, options);
    auto send = [&](std::size_t pos, std::span<const float> samples) {
      const auto until = Clock::now() + 1s;
      Push status;
      do {
        status = s->push({pos * hop, samples});
        if (status == Push::Busy) std::this_thread::yield();
      } while (status == Push::Busy && Clock::now() < until);
      check(status == Push::Accepted && s->wait(5s), "expired submission failed");
    };
    send(0, prefix);  // One atomic admission, so the catch-up depth is deterministic.
    const auto stats = s->metrics().processing;
    const bool prune = enabled && !protect && !observe;
    check(stats.state_only == (prune ? 6u : 0u) && stats.window_repairs == (prune ? 1u : 0u),
          "unexpected number of discarded or repaired windows");
    for (std::size_t i = 0; i < 19; ++i) {
      if (i >= 7) send(i + 1, input[i + 1].samples());
      Result r;
      check(s->poll_trace(r) && r.key == Key{s->id(), 1, i * hop} &&
            r.state_only == (prune && i < 6) && r.window_repaired == (prune && i == 6),
            "incorrect pruning trace or source position");
      if (r.state_only || r.window_repaired)
        check(deliver(r.key, Time::max(), &r, nullptr).outcome == Outcome::Missing,
              "discarded frame marked deliverable");
      if (!protect && i >= 7)
        compare(r.samples, std::span(reference).subspan((i + 1) * hop, hop), "recovered PCM");
      Packet p;
      check(s->read(Clock::now(), p) == Read::Ready && p.delivery.outcome == Outcome::Fallback &&
            std::equal(p.delivery.samples.begin(), p.delivery.samples.end(), input[i].samples().begin()),
            "expired audio was replayed or fallback was shifted");
    }
    if (observe) check(observed == 19, "pruning suppressed an audio observer");
    s->reset(Clock::now() + 5s);
    send(0, prefix);
    Result r;
    check(s->poll_trace(r) && r.key.epoch == 2 && !r.state_only && !r.window_repaired,
          "expired work leaked into the reset epoch");
  }
}

void expiry_transitions(const HushModel& model, Input input) {
  using namespace runtime::voiceflow;
  using namespace std::chrono_literals;
  constexpr auto hop = runtime::voiceflow::hop;
  Audio prefix;
  for (int i = 0; i < 8; ++i)
    prefix.insert(prefix.end(), input[i].samples().begin(), input[i].samples().end());
  auto cpu = std::make_shared<PlannedCPU>();
  const auto reference = Stream(model, *cpu).feed(input.first(16), *cpu, 1, true);
  StreamOptions opts;
  opts.first_release = Clock::now() - 2s;
  opts.fast_catch_up = true;
  auto send = [](VoiceStream& stream, std::size_t first, std::span<const float> x) {
    const auto until = Clock::now() + 1s;
    for (;;) {
      auto status = stream.push({first, x});
      if (status == Push::Accepted) return;
      check(status == Push::Busy && Clock::now() < until, "expired test admission failed");
      std::this_thread::yield();
    }
  };
  // Exactly one of eight steps is ordinary. With the three-sample filter,
  // an initial calibration must survive that one sample and all seven
  // discarded/repair observations, then change on the next normal step.
  RuntimeOptions limits;
  limits.online_costs = true;
  VoiceRuntime learning(cpu, nullptr, {{"step", {1e9, 1e9}}}, limits);
  auto pipeline = Pipeline{"step", [&](const Backend& host) { return hush_chain(model, host); }};
  auto calibrated = learning.open(pipeline, opts);
  send(*calibrated, 0, prefix);
  check(calibrated->wait(5s) && calibrated->metrics().processing.state_only == 6 &&
        learning.estimate("step").cpu_us == 1e9, "pruning affected normal cost history");
  send(*calibrated, 8 * hop, input[8].samples());
  check(calibrated->wait(5s) && learning.estimate("step").cpu_us < 1e9,
        "normal learning did not resume after repair");

  // Round-robin makes every state-only CPU step hand off to a real Metal
  // repair. The next static step must import the just-updated generic state.
  limits.policy = RoutingPolicy::RoundRobin;
  auto gpu = std::make_shared<MetalBackend>();
  VoiceRuntime rotating(cpu, gpu, {{"step", {100, 200}}}, limits);
  auto mixed = rotating.open(pipeline, opts);
  send(*mixed, 0, prefix);
  check(mixed->wait(10s), "switching while overdue stalled");
  for (int i = 0; i < 7; ++i) {
    Result r;
    check(mixed->poll_trace(r) && r.key.sample == i * hop &&
          r.state_only == (i % 2 == 1) && r.window_repaired == (i > 0 && i % 2 == 0) &&
          r.route.path == (i % 2 ? ComputePath::CPU : ComputePath::Metal),
          "wrong transition during a pruned CPU to Metal handoff");
    Packet packet;
    check(mixed->read(Clock::now(), packet) == Read::Ready &&
          packet.delivery.outcome == Outcome::Missing, "overdue recovery reached playback");
  }
  for (int i = 8; i < 16; ++i) {
    send(*mixed, i * hop, input[i].samples());
    Result r;
    check(mixed->wait(5s) && mixed->poll_trace(r) && !r.state_only && !r.window_repaired,
          "normal execution did not resume after a Metal repair");
    compare(r.samples, std::span(reference).subspan(i * hop, hop), "PCM after Metal repair");
  }

  // Pause after advancing history, before the old worker returns. The queued
  // repair is then discarded during reset and must not affect the next epoch.
  struct Pause final : Processor {
    Hush node;
    std::promise<void> entered, release;
    Pause(const HushModel& model, const Backend& host) : node(model, host) {}
    StreamSpec spec() const override { return node.spec(); }
    void reset() override { node.reset(); }
    void process(PCM& x, const Backend& host, MemoryPool& pool) override { node.process(x, host, pool); }
    bool advance_expired(const PCM& x, const Backend& host) override {
      if (!node.advance_expired(x, host)) return false;
      entered.set_value();
      check(release.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
            "reset did not release discarded work");
      return true;
    }
  };
  Pause* gate = nullptr;
  auto paused = learning.open({"step", [&](const Backend& host) {
    auto node = std::make_unique<Pause>(model, host);
    gate = node.get();
    Chain nodes;
    nodes.push_back(std::move(node));
    return nodes;
  }}, opts);
  auto entered = gate->entered.get_future();
  send(*paused, 0, prefix);
  check(entered.wait_for(5s) == std::future_status::ready, "state-only step did not start");
  paused->reset(Clock::now() + 5s);
  gate->release.set_value();
  send(*paused, 0, prefix);
  check(paused->wait(5s) && paused->metrics().processing.stale == 1, "missing reset barrier");
  for (int i = 0; i < 7; ++i) {
    Result r;
    check(paused->poll_trace(r) && r.key == Key{paused->id(), 2, i * hop} &&
          !r.state_only && !r.window_repaired, "pending repair leaked across epochs");
    compare(r.samples, std::span(reference).subspan((i + 1) * hop, hop), "reset after pruning");
  }
}

void unsupported(HushModel model, Input input) {
  PlannedCPU planned;
  AcceleratedCPU accelerated;
  auto original = Stream(model, accelerated).feed(input, accelerated, 8, false);
  // Keep the graph valid but alter the actual mask, so bypassing the new
  // activation cannot pass solely because uses_static_plan() returns false.
  auto& last = model.erb_decoder.nodes.back();
  check(last.op_type == "Sigmoid", "unexpected ERB mask operator");
  last.op_type = "Tanh";
  check(!HushPlan::compile(model), "unsupported topology compiled");
  auto ref = Stream(model, accelerated).feed(input, accelerated, 8, false);
  check(difference(original, ref) > tolerance, "fallback control did not affect audio");
  compare(Stream(model, planned).feed(input, planned, 8, false), ref, "generic fallback");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 4, "usage: hush_plan_tests MODEL MAIN.wav BACKGROUND.wav");
    auto model = HushModel::load(argv[1]);
    const auto a = read_frames(argv[2]), b = read_frames(argv[3]);
    graph_outputs(model, Input(a).first(95));
    stateful(model, Input(a).first(96), Input(b).first(96));
    expired_batches(model, Input(a).first(96));
    stream_expiry(model, Input(a).first(96));
    expiry_transitions(model, Input(a).first(96));
    unsupported(model, Input(a).first(96));
    fixed_batches(model, a);
    std::cout << "PASS static Hush output, reset, state export, switching, isolation and fallback\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
