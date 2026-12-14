// T07 uses docs/ahr-apple-evidence/state-only.patch in a temporary source
// copy. Link that copy's hush_session.cpp and onnx_plan.cpp before mini_runtime.
// Usage: voiceflow_recovery MODEL WAV_A [WAV_B]
#include "runtime/audio.h"
#include "runtime/cpu_backend.h"
#include "runtime/hush_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace runtime;
using Frames = std::vector<AudioFrame>;
using Audio = std::vector<float>;
constexpr std::size_t hop = 160, warm = 48, gap = 8, follow = 12;
constexpr std::size_t window = warm + gap + follow;
constexpr double tolerance = 5e-5;
constexpr int state_only = 2;  // Temporary patch's expired_mode.
enum class Mode { Reference, Full, Drop, NoRepair, Slice };

struct Error {
  double first = 0, tail = 0;
  void observe(const Audio& actual, const Audio& reference) {
    if (actual.size() != follow * hop || actual.size() != reference.size())
      throw std::runtime_error("恢复输出长度不匹配");
    for (std::size_t i = 0; i < actual.size(); ++i) {
      const double delta = std::abs(double(actual[i]) - reference[i]);
      if (!std::isfinite(delta)) throw std::runtime_error("恢复结果含非有限值");
      double& peak = i < hop ? first : tail;
      peak = std::max(peak, delta);
    }
  }
  bool within_tolerance() const { return std::max(first, tail) <= tolerance; }
};

// Each window starts a fresh session. A deliberately broken path in one
// event cannot perturb the warm state or measured error of the next event.
Audio recover(const HushModel& model, CPUBackend& cpu, const Frames& frames, Mode mode) {
  HushStreamSession session(model, cpu);
  MemoryPool pool;
  auto run = [&](std::size_t pos, std::size_t count, int kind = 0) {
    session.expired_mode = kind;
    Frames chunk(frames.begin() + pos, frames.begin() + pos + count);
    auto out = session.process_audio_batch(chunk, "feat_erb", "feat_spec", "m", cpu, pool);
    if (out.size() != (kind == state_only ? 0 : count)) throw std::runtime_error("执行路径输出帧数异常");
    for (const auto& frame : out)
      if (frame.sample_count() != hop) throw std::runtime_error("单帧样本数异常");
    pool.reset();
    return out;
  };
  for (std::size_t j = 0; j < warm; ++j) run(j, 1);
  switch (mode) {
    case Mode::Reference:
      for (std::size_t j = 0; j < gap; ++j) run(warm + j, 1);
      break;
    case Mode::Full: run(warm, gap); break;
    case Mode::Drop: break;
    case Mode::NoRepair: run(warm, gap, state_only); break;
    case Mode::Slice:
      run(warm, gap - 1, state_only);
      run(warm + gap - 1, 1);  // Restore the next synthesis window's overlap.
      break;
  }
  Audio samples;
  for (std::size_t j = 0; j < follow; ++j) {
    const auto out = run(warm + gap + j, 1);
    const auto& y = out.front().samples();
    samples.insert(samples.end(), y.begin(), y.end());
  }
  return samples;
}

struct Method {
  Mode mode;
  const char* key;
  const char* name;
  Error error{};
};

int probe(int argc, char** argv) {
  if (argc != 3 && argc != 4) throw std::invalid_argument("用法 voiceflow_recovery MODEL WAV_A [WAV_B]");
  const auto model = HushModel::load(argv[1]);
  if (model.config.hop_size != hop || model.config.fft_size != 2 * hop || model.config.df_order != 5)
    throw std::runtime_error("该恢复窗口仅适用于 320 点窗、160 点步长和 5 阶深度滤波");
  CPUBackend cpu;
  std::array<Method, 4> methods{{
      {Mode::Full, "full", "完整合批"}, {Mode::Drop, "drop", "直接跳过"},
      {Mode::NoRepair, "no_repair", "只推进状态"}, {Mode::Slice, "slice", "裁剪并修复"}}};
  std::size_t events = 0;
  for (int arg = 2; arg < argc; ++arg) {
    const auto pcm = read_wav_mono16(argv[arg]);
    const auto n = std::min<std::size_t>(8, pcm.size() / (window * hop));
    if (!n) throw std::runtime_error("每段输入至少需要 68 个完整帧");
    for (std::size_t event = 0; event < n; ++event) {
      const auto start = (pcm.size() / hop - window) * event / std::max<std::size_t>(1, n - 1);
      Frames input;
      for (std::size_t j = 0; j < window; ++j) {
        auto begin = pcm.begin() + (start + j) * hop;
        input.push_back(AudioFrame::mono_16k(Audio(begin, begin + hop)));
      }
      const auto reference = recover(model, cpu, input, Mode::Reference);
      for (auto& method : methods) method.error.observe(recover(model, cpu, input, method.mode), reference);
      ++events;
    }
  }
  const auto& [full, drop, no_repair, slice] = methods;
  const bool accurate = full.error.within_tolerance() && slice.error.within_tolerance();
  const bool counterexample = drop.error.tail > tolerance &&
      no_repair.error.first > tolerance && no_repair.error.tail <= tolerance;
  const bool ok = accurate && counterexample;
  std::ostringstream detail, rows;
  detail << "CPU 离线恢复 " << events << " 轮，K=8。对逐帧参考的首帧 / 后 11 帧最大绝对误差";
  rows << std::setprecision(12);
  for (const auto& method : methods) {
    detail << "，" << method.name << " " << method.error.first << " / " << method.error.tail;
    if (&method != methods.data()) rows << ',';
    rows << '"' << method.key << "\" : {\"first_max_abs_error\":" << method.error.first
         << ",\"tail_max_abs_error\":" << method.error.tail << '}';
  }
  detail << "。";
  if (!accurate) detail << "完整合批或修复结果超出容差。";
  if (!counterexample) detail << "当前素材未完整复现预期反例。";
  std::cout << std::boolalpha
            << "{\"id\":\"T07\",\"name\":\"恢复首帧与后续状态一致性\",\"ok\":" << ok
            << ",\"detail\":" << std::quoted(detail.str()) << ",\"events\":" << events
            << ",\"k\":" << gap << ",\"warmup_frames\":" << warm << ",\"checked_frames_per_event\":" << follow
            << ",\"tolerance\":" << tolerance << ",\"reference\":\"full_sequential_cpu\""
            << ",\"counterexample_observed\":" << counterexample << ",\"repaired_and_full_match\":" << accurate
            << ",\"methods\":{" << rows.str() << "}}\n";
  return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return probe(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    std::cout << "{\"id\":\"T07\",\"name\":\"恢复首帧与后续状态一致性\",\"ok\":false,"
                 "\"detail\":\"模型、输入或恢复计算失败，详见标准错误输出。\"}\n";
    return 1;
  }
}
