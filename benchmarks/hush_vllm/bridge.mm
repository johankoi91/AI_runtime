// Standalone ctypes bridge for the benchmark. Only the project's runtime is linked.
// Each tick uses vf_pre, one engine invocation, then vf_post. Rows are contiguous
// float32. Each handle has a single caller and optional independent playout thread.
#include "voiceflow_bench.h"
#include "runtime/detail/hush_dft.h"
#include "runtime/hush_plan.h"
#include "runtime/kernels.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <thread>

namespace {
constexpr std::size_t features = 32 + 128, predictions = 32 + 640;
constexpr std::size_t history = 64 + 256 + 5 * 256;
constexpr std::size_t input_width = features + history, output_width = predictions + history;

void copy_tensor(const Tensor& t, std::size_t n, float* out) {
  check(t.dtype() == DType::Float32 && t.numel() == n && t.is_contiguous() &&
        t.has_storage_for(n), "unexpected Hush tensor layout");
  std::copy_n(t.data<float>(), n, out);
}

struct GraphState {
  OnnxStreamState enc, erb, df;

  // Same order as the explicit padding and GRU tensors in hush-step.onnx.
  void pack(float* out) const {
    copy_tensor(enc.padding.at("/erb_conv0/erb_conv0.0/Pad"), 64, out);
    copy_tensor(enc.padding.at("/df_conv0/df_conv0.0/Pad"), 256, out + 64);
    copy_tensor(enc.recurrent.at("/emb_gru/gru/GRU"), 256, out + 320);
    copy_tensor(erb.recurrent.at("/emb_gru/gru/GRU"), 256, out + 576);
    copy_tensor(df.recurrent.at("/df_gru/gru/GRU"), 256, out + 832);
    copy_tensor(df.recurrent.at("/df_gru/gru/GRU_1"), 256, out + 1088);
    copy_tensor(df.recurrent.at("/df_gru/gru/GRU_2"), 256, out + 1344);
  }
};

// Common synthesis for all measured engines. The scalar reference runs the
// original Hush processor separately so it can detect errors in this adapter.
struct Synthesis {
  std::array<std::array<float, 128>, 5> low{};
  unsigned newest = 0;
  PCM tail{};

  PCM render(const Tensor& spectrum, const float* y, const Tensor& projection, MemoryPool& pool) {
    auto mask = pool.allocate_tensor({1, 32});
    std::copy_n(y, 32, mask.data<float>());
    auto filtered = cpu::apply_erb_mask(spectrum, mask, projection, &pool);
    float* z = filtered.data<float>();
    std::copy_n(spectrum.data<float>(), 128, low[newest].begin());
    newest = (newest + 1) % 5;
    for (int k = 0; k < 64; ++k) {
      float re = 0, im = 0;
      for (int j = 0; j < 5; ++j) {
        const float* p = low[(newest + j) % 5].data() + 2 * k;
        const float* c = y + 32 + 10 * k + 2 * j;
        re += p[0] * c[0] - p[1] * c[1];
        im += p[1] * c[0] + p[0] * c[1];
      }
      z[2 * k] = re;
      z[2 * k + 1] = im;
    }
    const auto& table = *runtime::detail::hush_dft(320);
    PCM pcm{};
    for (int t = 0; t < 320; ++t) {
      float sum = 0;
      for (int k = 0; k < 320; ++k) {
        const int bin = k <= 160 ? k : 320 - k;
        const auto factor = table.synthesis[t][k];
        const float imag = k <= 160 ? z[2 * bin + 1] : -z[2 * bin + 1];
        sum += z[2 * bin] * factor.cosine - imag * factor.sine;
      }
      const float windowed = sum * table.window[t];
      if (t < 160) pcm[t] = windowed + tail[t];
      else tail[t - 160] = windowed;
    }
    return pcm;
  }
};

struct Reference {
  CPUBackend cpu;
  HushStreamSession graph;
  PCM raw{};
  Hush full;

  explicit Reference(const HushModel& model)
      : graph(model, cpu), full(model, cpu, true, [this](const PCM& x) { raw = x; }) {}

  void run(const float* x, float* y, GraphState& state, MemoryPool& pool) {
    auto a = pool.allocate_tensor({1, 1, 1, 32});
    auto b = pool.allocate_tensor({1, 2, 1, 64});
    std::copy_n(x, 32, a.data<float>());
    std::copy_n(x + 32, 128, b.data<float>());
    const auto skip = graph.process_encoder({{"feat_erb", a}, {"feat_spec", b}}, pool, &state.enc);
    const auto decoded = graph.process_decoders(skip, {}, {}, pool, &state.erb, &state.df);
    copy_tensor(decoded.erb.at("m"), 32, y);
    copy_tensor(decoded.df.at("coefs"), 640, y + 32);
  }
};

struct Lane {
  Audio mix;
  HushFrontend frontend;
  HushFeatures f;
  std::unique_ptr<HushPlan> plan;
  std::unique_ptr<Reference> reference;
  GraphState state;
  std::array<float, history> packed{};
  MemoryPool pool;
  Synthesis synth;
  SpeechGuard guard;
  PCM current{}, prior{};

  Lane(const HushModel& model, Audio signal)
      : mix(std::move(signal)), frontend(model.config), plan(HushPlan::compile(model)) {
    check(bool(plan), "HushPlan rejected the benchmark model");
  }
  void reset() {
    frontend.reset();
    plan->reset();
    reference.reset();
    state = {};
    packed.fill(0);
    synth = {};
    guard.reset();
    prior.fill(0);
  }
  void pre(int tick, float* x) {
    current.fill(0);
    const auto offset = tick * hop;
    if (offset < mix.size())
      std::copy_n(mix.data() + offset, std::min(hop, mix.size() - offset), current.begin());
    f = frontend.process(AudioFrame::mono_16k({current.begin(), current.end()}));
    copy_tensor(f.erb, 32, x);
    copy_tensor(f.df, 128, x + 32);
    std::copy(packed.begin(), packed.end(), x + features);
  }
  void run(const HushModel& model, bool scalar, const float* x, float* y) {
    // Both in-process engines retain the immediately preceding state.
    check(std::equal(packed.begin(), packed.end(), x + features), "unexpected input state");
    if (scalar) {
      if (!reference) reference = std::make_unique<Reference>(model);
      pool.reset();
      reference->run(x, y, state, pool);
    } else {
      plan->run(x, x + 32, y, y + 32);
      plan->export_state(state.enc, state.erb, state.df);
    }
    state.pack(y + predictions);
  }
  void post(int tick, bool flush, const float* y, float* raw, float* wet) {
    check(std::all_of(y, y + output_width, [](float z) { return std::isfinite(z); }),
          "non-finite Hush graph output");
    std::copy_n(y + predictions, history, packed.begin());
    pool.reset();
    PCM pcm;
    if (reference) {
      pcm = current;
      if (flush) check(reference->full.finish(pcm, reference->cpu, pool), "missing reference tail");
      else reference->full.process(pcm, reference->cpu, pool);
      std::copy_n(reference->raw.begin(), hop, raw);
    } else {
      pcm = synth.render(f.spectrum, y, frontend.erb_projection(), pool);
      std::copy_n(pcm.begin(), hop, raw);
      if (tick) guard.apply(prior, pcm);
      prior = current;
    }
    std::copy_n(pcm.begin(), hop, wet);
    if (!tick) {  // analysis delay, never count as delivered audio
      std::fill_n(raw, hop, 0.f);
      std::fill_n(wet, hop, 0.f);
    }
  }
};

// One producer publishes a complete batch. The software sink runs independently
// of both Python and inference, even when the producer falls many hops behind.
struct Playout {
  using Lanes = std::vector<std::unique_ptr<Lane>>;
  using NS = std::chrono::nanoseconds;
  struct Frame {
    // 0 = pending, -1 = missed by the sink, positive = ready ns after input time.
    std::atomic<std::int64_t> ready_ns{0};
    Time played{};
    bool enhanced = false;
    int delivered = 0;
  };
  const Lanes& lanes;
  const std::size_t samples;
  std::vector<Frame> frames;
  Audio wet;
  std::vector<Audio> sink;
  Time origin;
  std::atomic<bool> cancel{false};
  std::exception_ptr failure;
  std::thread worker;

  Playout(const Lanes& sources, int count, int n)
      : lanes(sources), samples(n), frames(count), wet(count * lanes.size() * hop),
        sink(lanes.size()) {
    for (auto& track : sink) track.reserve(samples);
    origin = Clock::now() + 20ms;
    worker = std::thread([this] {
      try { consume(); }
      catch (...) { failure = std::current_exception(); }
    });
  }
  ~Playout() {
    cancel.store(true);
    if (worker.joinable()) worker.join();
  }
  Time scheduled(int i) const { return origin + i * step; }
  std::int64_t elapsed_ns(int i) const {
    return std::chrono::duration_cast<NS>(Clock::now() - scheduled(i)).count();
  }
  void publish(int i, const float* batch) {
    const auto width = lanes.size() * hop;
    std::copy_n(batch, width, wet.data() + i * width);
    auto& stamp = frames[i].ready_ns;
    std::int64_t pending = 0;
    if (!stamp.compare_exchange_strong(pending, elapsed_ns(i))) {
      // A deadline can pass between taking the timestamp and publishing it.
      // Preserve the fallback and record when the late output became available.
      check(pending == -1, "duplicate Hush batch");
      stamp.store(elapsed_ns(i));
    }
  }
  void consume() {
    for (int i = 0; i < int(frames.size()); ++i) {
      std::this_thread::sleep_until(scheduled(i) + budget);
      if (cancel.load()) return;
      auto& frame = frames[i];
      std::int64_t stamp = 0;
      frame.ready_ns.compare_exchange_strong(stamp, -1);
      // Reject late publications even when the OS wakes this thread late.
      frame.enhanced = stamp > 0 && NS(stamp) <= budget;
      const auto offset = i * hop;
      const auto valid = std::min(hop, samples - offset);
      for (std::size_t j = 0; j < lanes.size(); ++j) {
        const float* src = frame.enhanced ? wet.data() + (i * lanes.size() + j) * hop
                                          : lanes[j]->mix.data() + offset;
        sink[j].insert(sink[j].end(), src, src + valid);
      }
      frame.played = Clock::now();
      frame.delivered = int(sink.front().size() - offset);
    }
  }
  void finish(double* ready_ms, double* playout_ms, int* enhanced, int* delivered) {
    check(!worker.joinable(), "join playout before validation");
    if (failure) std::rethrow_exception(failure);
    for (const auto& track : sink) check(track.size() == samples, "missing playout samples");
    for (int i = 0; i < int(frames.size()); ++i) {
      const auto& frame = frames[i];
      const auto ns = frame.ready_ns.load();
      const auto offset = i * hop;
      const auto valid = std::min(hop, samples - offset);
      check(ns > 0 && frame.played >= scheduled(i) + budget && frame.delivered == int(valid) &&
            (frame.enhanced ? NS(ns) <= budget : NS(ns) >= budget), "invalid playout timing or size");
      for (std::size_t j = 0; j < lanes.size(); ++j) {
        const float* expected = frame.enhanced ? wet.data() + (i * lanes.size() + j) * hop
                                               : lanes[j]->mix.data() + offset;
        const float* actual = sink[j].data() + offset;
        check(std::equal(expected, expected + valid, actual) &&
              std::all_of(actual, actual + valid, [](float v) { return std::isfinite(v); }),
              "incorrect playout PCM");
      }
      ready_ms[i] = ns / 1e6;
      playout_ms[i] = ms(scheduled(i), frame.played);
      enhanced[i] = frame.enhanced;
      delivered[i] = frame.delivered;
    }
  }
};

enum class Engine { None, Native, Scalar, External };
enum class Phase { Ready, Prepared, Evaluated, Failed };
struct Study {
  HushModel model;
  std::vector<std::unique_ptr<Lane>> lanes;
  int samples, steps, next = 0;
  Phase phase = Phase::Ready;
  Engine engine = Engine::None;
  std::unique_ptr<Playout> playout;  // destroy and join before releasing lanes

  Study(const char* bundle, const Audio& a, const Audio& b, int n)
      : model(HushModel::load(bundle)) {
    check(n >= 1 && n <= 8, "expected 1 to 8 streams");
    check(a.size() >= 64000 && a.size() <= INT_MAX && b.size() >= 8 * hop &&
          energy(a) > 1e-10 && energy(b) > 1e-10, "need two non-silent recordings");
    const auto& cfg = model.config;
    check(cfg.fft_size == 320 && cfg.hop_size == hop && cfg.sample_rate == 16000 &&
          cfg.erb_bands == 32 && cfg.df_bins == 64 && cfg.df_order == 5, "unexpected Hush model");
    samples = int(a.size());
    steps = int((a.size() + hop - 1) / hop) + 1;  // include the final zero-padded flush
    Signal base[] = {Signal(a, b, samples), Signal(b, a, samples)};
    for (int j = 0; j < n; ++j) {
      Audio mix;
      if (j < 2) mix = std::move(base[j].mix);
      else {
        Audio x = base[j % 2].clean, y = base[1 - j % 2].clean;
        std::rotate(x.begin(), x.begin() + (j * 7013) % samples, x.end());
        std::rotate(y.begin(), y.begin() + (j * 3931) % samples, y.end());
        mix = Signal(x, y, samples).mix;
      }
      lanes.emplace_back(std::make_unique<Lane>(model, std::move(mix)));
    }
  }
  void select(Engine e) {
    check(engine == Engine::None || engine == e, "reset before changing engines");
    engine = e;
  }
  void run(int tick, Engine e, const float* x, float* y) {
    check(tick == next && phase == Phase::Prepared && x && y, "unexpected graph call");
    select(e);
    for (auto& lane : lanes) {
      lane->run(model, e == Engine::Scalar, x, y);
      x += input_width;
      y += output_width;
    }
    phase = Phase::Evaluated;
  }
};

thread_local char last_error[1024]{};
template<class F>
int invoke(Study* s, F fn) noexcept {
  try {
    last_error[0] = 0;
    return fn();
  } catch (const std::exception& e) {
    std::snprintf(last_error, sizeof(last_error), "%s", e.what());
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error), "unknown Hush bridge error");
  }
  if (s) {
    s->playout.reset();
    s->phase = Phase::Failed;
  }
  return -1;
}
}  // namespace

extern "C" {
const char* vf_last_error() { return last_error; }
void* vf_create(const char* bundle, const char* a, const char* b, int streams) {
  Study* result = nullptr;
  invoke(nullptr, [&] {
    check(bundle && a && b, "missing model or WAV path");
    result = new Study(bundle, read_wav_mono16(a), read_wav_mono16(b), streams);
    return 0;
  });
  return result;
}
void vf_destroy(void* ctx) { delete static_cast<Study*>(ctx); }
int vf_samples(void* ctx) { return ctx ? static_cast<Study*>(ctx)->samples : -1; }
int vf_steps(void* ctx) { return ctx ? static_cast<Study*>(ctx)->steps : -1; }
int vf_reset(void* ctx) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s, "missing study");
    s->playout.reset();
    for (auto& lane : s->lanes) lane->reset();
    s->next = 0;
    s->engine = Engine::None;
    s->phase = Phase::Ready;
    return 0;
  });
}
int vf_start(void* ctx) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s && s->next == 0 && s->phase == Phase::Ready && !s->playout, "reset before starting");
    s->playout = std::make_unique<Playout>(s->lanes, s->steps - 1, s->samples);
    return 0;
  });
}
int vf_pre(void* ctx, int tick, float* x) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s && x && tick == s->next && tick < s->steps && s->phase == Phase::Ready,
          "unexpected preprocessing call");
    if (s->playout) std::this_thread::sleep_until(s->playout->scheduled(tick));
    for (auto& lane : s->lanes) {
      lane->pre(tick, x);
      x += input_width;
    }
    s->phase = Phase::Prepared;
    return 0;
  });
}
int vf_native(void* ctx, int tick, const float* x, float* y) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s, "missing study");
    s->run(tick, Engine::Native, x, y);
    return 0;
  });
}
int vf_scalar(void* ctx, int tick, const float* x, float* y) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s, "missing study");
    s->run(tick, Engine::Scalar, x, y);
    return 0;
  });
}
int vf_post(void* ctx, int tick, const float* y, float* raw, float* wet) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s && y && raw && wet && tick == s->next &&
          (s->phase == Phase::Prepared || s->phase == Phase::Evaluated),
          "unexpected synthesis call");
    if (s->phase == Phase::Prepared) s->select(Engine::External);
    const float* batch = wet;
    for (auto& lane : s->lanes) {
      lane->post(tick, tick == s->steps - 1, y, raw, wet);
      y += output_width;
      raw += hop;
      wet += hop;
    }
    if (s->playout && tick) s->playout->publish(tick - 1, batch);
    ++s->next;
    s->phase = Phase::Ready;
    return 0;
  });
}
// End the CPU time window after the last publication and the last playout.
// PCM validation and trace extraction happen outside that window.
int vf_join(void* ctx) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s && s->playout && s->next == s->steps && s->phase == Phase::Ready &&
          s->playout->worker.joinable(), "incomplete timed pass");
    s->playout->worker.join();
    return 0;
  });
}
// All four arrays have vf_steps(ctx) - 1 elements. Counts are per lane.
int vf_finish(void* ctx, double* ready_ms, double* playout_ms, int* enhanced, int* samples_delivered) {
  auto* s = static_cast<Study*>(ctx);
  return invoke(s, [&] {
    check(s && s->playout && s->next == s->steps && s->phase == Phase::Ready &&
          ready_ms && playout_ms && enhanced && samples_delivered, "incomplete timed pass");
    s->playout->finish(ready_ms, playout_ms, enhanced, samples_delivered);
    s->playout.reset();
    return 0;
  });
}
}
