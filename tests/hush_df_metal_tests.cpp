// Direct device/host comparison. No routing policy or CPU fallback can hide a failure.
#include "runtime/detail/hush_dft_simd.h"
#include "runtime/detail/hush_ops.h"
#include "runtime/hush_df_metal.h"
#include "runtime/hush_gru.h"
#include "runtime/hush_model.h"
#include "runtime/hush_plan.h"
#include "runtime/hush_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace runtime;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template<class Exception, class F>
void rejected(F f) {
  try { f(); }
  catch (const Exception&) { return; }
  throw std::runtime_error("invalid request accepted");
}
float difference(const float* a, const float* b, int count) {
  float error = 0;
  for (int i = 0; i < count; ++i) {
    const float delta = std::abs(a[i] - b[i]);
    require(std::isfinite(delta), "nonfinite output");
    error = std::max(error, delta);
  }
  return error;
}

void transforms() {
  detail::prepare_hush_dft_simd();
  const auto& table = *detail::hush_dft(320);
  float spectrum_error = 0, time_error = 0;
  for (int test = 0; test < 5; ++test) {
    float input[320], coeff[322], spectrum[322], expected[320], time[320];
    for (int t = 0; t < 320; ++t) {
      input[t] = test == 0 ? 0.f : test == 1 ? .75f : test == 2 ? float(t == 159)
                 : test == 3 ? (t % 2 ? .5f : -.5f) : ((t * 73 + 27) % 211 - 105) / 128.f;
    }
    for (int k = 0; k <= 160; ++k) {
      float re = 0, im = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
      for (int t = 0; t < 320; ++t) {
        const auto tw = table.analysis[k][t];
        const float v = input[t] * table.window[t];
        re += v * tw.cosine;
        im -= v * tw.sine;
      }
      coeff[2*k] = re * (1.f / 320);
      coeff[2*k+1] = im * (1.f / 320);
    }
    detail::hush_analysis_320(input, spectrum);
    spectrum_error = std::max(spectrum_error, difference(spectrum, coeff, 322));
    for (int t = 0; t < 320; ++t) {
      float sum = 0;
      for (int k = 0; k < 320; ++k) {
        const int i = 2 * (k <= 160 ? k : 320-k);
        const auto tw = table.synthesis[t][k];
        const float im = k <= 160 ? coeff[i+1] : -coeff[i+1];
        sum += coeff[i] * tw.cosine - im * tw.sine;
      }
      expected[t] = sum * table.window[t];
    }
    detail::hush_synthesis_320(coeff, time);
    time_error = std::max(time_error, difference(time, expected, 320));
  }
  std::cout << "DFT spectrum=" << spectrum_error << " time=" << time_error << '\n';
  require(spectrum_error <= 2e-6f && time_error <= 5e-5f, "DFT tolerance");
}

void subgraph(const HushModel& model) {
  rejected<std::invalid_argument>([&] { HushDFMetal bad(model, 0); });
  rejected<std::invalid_argument>([&] { HushDFMetal bad(model, 129); });
  HushDFMetal gpu(model, 128);
  rejected<std::invalid_argument>([&] { gpu.run(0); });
  rejected<std::invalid_argument>([&] { gpu.run(129); });
  rejected<std::logic_error>([&] { gpu.wait(); });
  require(gpu.capacity() == 128 && gpu.workspace_bytes() == 128 * 9728 &&
          gpu.weight_bytes() == 5392384, "incorrect DF memory accounting");
  const auto& graph = model.df_decoder;
  auto weight = [&](int node, int slot) {
    return graph.initializer(graph.nodes.at(node).inputs.at(slot)).values.data();
  };
  const int gru[] = {38, 45, 52};
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> sample(-.35f, .35f);
  std::vector<float> x(128 * 256), cpu(128 * 768), state(cpu.size()), expected(cpu.size());
  std::vector<float> y(128 * 640);
  for (auto& v : cpu) v = sample(rng);
  state = cpu;
  float state_error = 0, projection_error = 0;
  // Change batch size mid-sequence. Inactive streams retain their last state.
  // At each new size resume from the CPU, then feed back actual GPU states.
  for (int n : {1, 7, 8, 32, 128, 3}) {
    for (int hop = 0; hop < 3; ++hop) {
      if (!hop) state = cpu;
      for (int i = 0; i < n * 256; ++i) x[i] = sample(rng);
      std::copy_n(x.data(), n * 256, gpu.inputs());
      std::copy_n(state.data(), n * 768, gpu.previous());
      gpu.submit(n);
      rejected<std::logic_error>([&] { gpu.submit(n); });
      for (int lane = 0; lane < n; ++lane) {
        const float* input = x.data() + lane * 256;
        for (int layer = 0; layer < 3; ++layer) {
          const int node = gru[layer], pos = 768 * lane + 256 * layer;
          accelerated_gru_step(input, cpu.data() + pos, weight(node,1), weight(node,2),
                               weight(node,3), expected.data() + pos);
          input = expected.data() + pos;
        }
        float* dst = y.data() + lane * 640;
        hush_ops::project(input, weight(73,1), dst, 1, 256, 640, false);
        for (int j = 0; j < 640; ++j) dst[j] = std::tanh(dst[j]);
      }
      gpu.wait();
      require(!difference(gpu.inputs(), x.data(), n * 256) &&
              !difference(gpu.previous(), state.data(), n * 768), "GPU changed input or history");
      state_error = std::max(state_error, difference(gpu.next(), expected.data(), n * 768));
      projection_error = std::max(projection_error, difference(gpu.projection(), y.data(), n * 640));
      std::copy_n(expected.data(), n * 768, cpu.data());
      std::copy_n(gpu.next(), n * 768, state.data());
    }
  }
  std::cout << "DF n=1,7,8,32,128,3 state=" << state_error
            << " projection=" << projection_error << '\n';
  require(state_error <= 2e-4f && projection_error <= 2e-4f, "DF graph tolerance");
}

void full_subgraph(const HushModel& model) {
  HushDFMetal gpu(model, 128);
  require(!gpu.full_enabled(), "five-layer path must be opt-in");
  rejected<std::logic_error>([&] { gpu.submit_full(1); });
  rejected<std::logic_error>([&] { gpu.encoded(); });
  gpu.enable_full();
  auto* encoded = gpu.encoded();
  gpu.enable_full();
  require(gpu.full_enabled() && gpu.encoded() == encoded, "repeated setup changed buffers");
  require(gpu.weight_bytes() == 9091072 && gpu.workspace_bytes() == 128 * 16384,
          "incorrect five-layer memory accounting");
  rejected<std::invalid_argument>([&] { gpu.submit_full(0); });
  rejected<std::invalid_argument>([&] { gpu.submit_full(129); });

  auto weight = [](const OnnxGraph& g, int node, int slot = 1) {
    return g.initializer(g.nodes.at(node).inputs.at(slot)).values.data();
  };
  const auto& enc = model.encoder;
  const auto& erb = model.erb_decoder;
  const auto& df = model.df_decoder;
  const int gru_nodes[] = {128, 43, 38, 45, 52};
  std::mt19937 rng(20261217);
  std::uniform_real_distribution<float> sample(-.25f, .25f);
  std::vector<float> input(128 * 128), cpu(128 * 1280), expected(cpu.size());
  std::vector<float> erb_out(128 * 128), projection(128 * 640);
  for (auto& v : cpu) v = sample(rng);
  for (int i = 0; i < 128; ++i) {
    std::copy_n(cpu.data() + 1280*i, 512, gpu.extra_previous() + 512*i);
    std::copy_n(cpu.data() + 1280*i + 512, 768, gpu.previous() + 768*i);
  }
  std::array<float, 5> errors{};
  float erb_error = 0, projection_error = 0;
  // Roll both histories independently. Streams dropped from a smaller
  // batch resume at their last completed state when the batch grows.
  for (int n : {1, 7, 8, 32, 128, 3, 32}) {
    for (int hop = 0; hop < 4; ++hop) {
      for (int j = 0; j < n * 128; ++j) input[j] = sample(rng);
      std::copy_n(input.data(), n * 128, encoded);
      gpu.submit_full(n);
      rejected<std::logic_error>([&] { gpu.submit(n); });
      rejected<std::logic_error>([&] { gpu.enable_full(); });
      for (int i = 0; i < n; ++i) {
        float x[256], embedding[128];
        auto cell = [&](const OnnxGraph& g, int layer, const float* src) {
          const int node = gru_nodes[layer], pos = i * 1280 + layer * 256;
          float* dst = expected.data() + pos;
          accelerated_gru_step(src, cpu.data() + pos, weight(g,node), weight(g,node,2),
                               weight(g,node,3), dst);
          return dst;
        };
        using hush_ops::project;
        project(input.data() + 128*i, weight(enc,108), x, 1, 128, 256, true);
        project(cell(enc,0,x), weight(enc,146), embedding, 1, 256, 128, true);
        project(embedding, weight(erb,23), x, 1, 128, 256, true);
        project(cell(erb,1,x), weight(erb,61), erb_out.data() + 128*i, 1, 256, 128, true);
        project(embedding, weight(df,14), x, 8, 16, 32, true);
        const float* h = x;
        for (int layer = 2; layer < 5; ++layer) h = cell(df, layer, h);
        auto* dst = projection.data() + 640*i;
        project(h, weight(df,73), dst, 1, 256, 640, false);
        for (int j = 0; j < 640; ++j) dst[j] = std::tanh(dst[j]);
      }
      gpu.wait();
      require(!difference(encoded, input.data(), n * 128), "GPU changed encoder input");
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 5; ++j) {
          const float* h = j < 2 ? gpu.extra_next() + 512*i + 256*j
                                 : gpu.next() + 768*i + 256*(j-2);
          errors[j] = std::max(errors[j], difference(h, expected.data() + 1280*i + 256*j, 256));
        }
      }
      erb_error = std::max(erb_error, difference(gpu.erb_projection(), erb_out.data(), n * 128));
      projection_error = std::max(projection_error,
                                  difference(gpu.projection(), projection.data(), n * 640));
      std::copy_n(expected.data(), n * 1280, cpu.data());
      std::copy_n(gpu.extra_next(), n * 512, gpu.extra_previous());
      std::copy_n(gpu.next(), n * 768, gpu.previous());
    }
  }
  std::cout << "GRU5 n=1,7,8,32,128,3,32 states";
  for (float error : errors) std::cout << ' ' << error;
  std::cout << " erb=" << erb_error << " projection=" << projection_error << '\n';
  require(*std::max_element(errors.begin(), errors.end()) <= 2e-4f &&
          erb_error <= 2e-4f && projection_error <= 2e-4f, "five-layer graph tolerance");
}

void guarded_batch(const HushModel& model) {
  using Policy = HushStreamSession::BatchPolicy;
  HushDFMetal gpu(model, 1);
  gpu.enable_full();
  PlannedCPU cpu;
  HushStreamSession session(model, cpu), reference(model, cpu);
  MemoryPool pool, reference_pool;
  auto frame = AudioFrame::mono_16k(std::vector<float>(160, .125f));
  const HushStreamSession::Lane stream{&session, &frame, &pool};
  std::vector<AudioFrame> output{frame};
  auto plan = HushPlan::compile(model), oracle = HushPlan::compile(model);
  require(plan && oracle, "HushPlan unavailable");
  float erb[32], spec[128]{}, mask[32]{}, coefs[640]{}, expected_mask[32], expected_coefs[640];
  std::fill_n(erb, 32, .1f);
  const HushPlan::Lane lane{plan.get(), erb, spec, mask, coefs};

  std::fill_n(gpu.inputs(), 256, .25f);
  std::fill_n(gpu.previous(), 768, .5f);
  gpu.submit(1);
  require(gpu.busy(), "submitted command lost");
  rejected<std::logic_error>([&] { gpu.inputs(); });
  rejected<std::logic_error>([&] { gpu.extra_previous(); });
  rejected<std::logic_error>([&] { gpu.next(); });
  for (auto policy : {Policy::Automatic, Policy::Metal, Policy::MetalAllGRU})
    rejected<std::logic_error>([&] {
      HushStreamSession::process_synchronized({&stream,1},gpu,output,policy);
    });
  rejected<std::logic_error>([&] { HushPlan::run_synchronized({&lane,1},gpu); });
  require(session.frame_index()==0 && output.size()==1 && output[0].samples()==frame.samples(),
          "rejected request mutated stream or output");
  gpu.quarantine(); // Allow the original request to finish, forbid new work.
  gpu.wait();
  require(!gpu.busy() && !gpu.healthy(), "quarantine was lost on wait");
  rejected<std::logic_error>([&] { gpu.submit(1); });
  rejected<std::logic_error>([&] { gpu.submit_full(1); });

  // Every mode should process exactly one hop on the CPU after quarantine.
  // Compare the next hops too, so a hidden advance before rejection is visible.
  for (auto policy : {Policy::MetalAllGRU, Policy::Metal, Policy::Automatic}) {
    pool.reset();
    reference_pool.reset();
    require(!HushStreamSession::process_synchronized({&stream,1},gpu,output,policy),
            "quarantined stream used GPU");
    auto expected = reference.process_audio(frame,"feat_erb","feat_spec","m",cpu,reference_pool);
    require(output.size()==1 && output[0].samples()==expected.samples() &&
            session.frame_index()==reference.frame_index(), "rejected hop advanced frontend state");
    require(!HushPlan::run_synchronized({&lane,1},gpu,policy==Policy::MetalAllGRU),
            "quarantined plan used GPU");
    oracle->run(erb,spec,expected_mask,expected_coefs);
    require(!difference(mask,expected_mask,32) && !difference(coefs,expected_coefs,640),
            "rejected hop advanced model state");
    frame.samples()[0]+=.1f;
  }
  require(std::all_of(gpu.inputs(), gpu.inputs()+256, [](float x){return x==.25f;}) &&
          std::all_of(gpu.previous(), gpu.previous()+768, [](float x){return x==.5f;}),
          "in-flight or quarantined input was overwritten");
  std::cout << "Busy rejection, quarantine and single-step CPU continuity passed\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "usage: hush_df_metal_tests MODEL");
    transforms();
    const auto model = runtime::HushModel::load(argv[1]);
    subgraph(model);
    full_subgraph(model);
    guarded_batch(model);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
