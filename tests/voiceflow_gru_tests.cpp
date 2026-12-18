#include "runtime/hush_gru.h"
#include "runtime/hush_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace runtime;
constexpr std::size_t hop = 160;
constexpr double tolerance = 5e-5;

struct CountedCPU final : AcceleratedCPU {
  mutable std::array<std::size_t, 4> calls{};
  void step(std::string_view node, const float* input, const float* hidden,
            const float* W, const float* R, const float* B, float* output) const override {
    // The encoder and ERB decoder both use the same embedding node name.
    if (node == "/emb_gru/gru/GRU") ++calls[0];
    else if (node == "/df_gru/gru/GRU") ++calls[1];
    else if (node == "/df_gru/gru/GRU_1") ++calls[2];
    else if (node == "/df_gru/gru/GRU_2") ++calls[3];
    else throw std::runtime_error("unexpected accelerated GRU");
    AcceleratedCPU::step(node, input, hidden, W, R, B, output);
  }
};

void verify_fallback(std::size_t input_size, std::size_t hidden_size, bool linear) {
  OnnxGraph graph;
  OnnxNode node;
  node.name = "scalar-only";  // CountedCPU rejects accidental dispatch.
  node.op_type = "GRU";
  node.inputs = {"X", "W", "R", "B"};
  node.outputs = {"Y", "H"};
  node.attributes.push_back({.name = "linear_before_reset", .integer = linear});
  graph.nodes.push_back(node);
  CountedCPU backend;
  OnnxExecutor executor(backend);
  MemoryPool pool;
  auto bias = Tensor::zeros({1, 6 * hidden_size});
  bias.data<float>()[2 * hidden_size] = 1.f;
  const auto out = executor.run(graph, {{"X", Tensor::zeros({2, 1, input_size})},
      {"W", Tensor::zeros({1, 3 * hidden_size, input_size})},
      {"R", Tensor::zeros({1, 3 * hidden_size, hidden_size})}, {"B", bias}}, pool);
  if (out.at("Y").shape() != Shape{2, 1, 1, hidden_size} ||
      std::abs(out.at("H").data<float>()[0] - 0.75f * std::tanh(1.f)) > 1e-6)
    throw std::runtime_error("scalar GRU fallback failed");
}

double compare(const HushModel& model, const std::vector<float>& pcm,
               std::size_t batch_size, bool switching) {
  if (pcm.empty()) throw std::invalid_argument("empty input");
  CPUBackend cpu;
  CountedCPU accelerated;
  HushStreamSession reference(model, cpu), candidate(model, accelerated);
  MemoryPool ref_pool, test_pool;
  double max_error = 0;
  std::size_t optimized = 0;
  // Zero-pad the last short input and flush one extra step for overlap-add.
  const auto count = (pcm.size() + hop - 1) / hop + 1;
  for (std::size_t start = 0; start < count; start += batch_size) {
    std::vector<AudioFrame> frames;
    for (auto i = start; i < std::min(count, start + batch_size); ++i) {
      std::vector<float> samples(hop);
      if (i * hop < pcm.size())
        std::copy_n(pcm.data() + i * hop, std::min(hop, pcm.size() - i * hop), samples.begin());
      frames.push_back(AudioFrame::mono_16k(std::move(samples)));
    }
    const bool use_fast = !switching || (start / batch_size) % 2 == 0;
    const Backend& backend = use_fast ? static_cast<const Backend&>(accelerated) : cpu;
    if (use_fast) optimized += frames.size();
    candidate.set_backend(backend);
    ref_pool.reset();
    test_pool.reset();
    const auto a = reference.process_audio_batch(frames, "feat_erb", "feat_spec", "m", cpu, ref_pool);
    const auto b = candidate.process_audio_batch(frames, "feat_erb", "feat_spec", "m", backend, test_pool);
    if (a.size() != frames.size() || b.size() != frames.size()) throw std::runtime_error("lost frame");
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].sample_count() != hop || b[i].sample_count() != hop)
        throw std::runtime_error("wrong hop size");
      for (std::size_t j = 0; j < hop; ++j) {
        const double error = std::abs(double(a[i].samples()[j]) - b[i].samples()[j]);
        if (!std::isfinite(error)) throw std::runtime_error("non-finite GRU result");
        max_error = std::max(max_error, error);
      }
    }
  }
  if (accelerated.calls != std::array<std::size_t, 4>{2 * optimized, optimized, optimized, optimized})
    throw std::runtime_error("did not run exactly five GRUs per optimized step");
  return max_error;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: voiceflow_gru_tests MODEL MAIN.wav BACKGROUND.wav");
    verify_fallback(256, 256, false);
    verify_fallback(32, 256, true);
    verify_fallback(256, 32, true);
    const auto model = HushModel::load(argv[1]);
    auto main = read_wav_mono16(argv[2]);
    const auto other = read_wav_mono16(argv[3]);
    const double single = compare(model, main, 1, false);
    const double batch = compare(model, other, 8, false);
    for (std::size_t i = 0; i < main.size(); ++i) main[i] += 0.125f * other[i % other.size()];
    const double switched = compare(model, main, 4, true);
    const bool ok = std::max({single, batch, switched}) <= tolerance;
    std::cout << std::boolalpha << "{\"ok\":" << ok << ",\"tolerance\":" << tolerance
              << ",\"single_max_error\":" << single << ",\"batch8_max_error\":" << batch
              << ",\"switched_max_error\":" << switched << "}\n";
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "voiceflow_gru_tests: " << e.what() << '\n';
    return 1;
  }
}
