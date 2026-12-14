#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "runtime/audio.h"
#include "runtime/cpu_backend.h"
#include "runtime/hush_model.h"
#include "runtime/hush_session.h"

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kMaxStreams = 8;
constexpr int kWarmup = 32;
constexpr int kHop = 160;
constexpr auto kPeriod = std::chrono::milliseconds(10);

int parse_count(std::string_view text, int minimum, int maximum, const char* name) {
  int result = 0;
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || result < minimum || result > maximum) {
    throw std::invalid_argument(std::string(name) + " must be an integer in [" +
                                std::to_string(minimum) + ", " + std::to_string(maximum) + "]");
  }
  return result;
}

// Mix and wrap both recordings before READY so the timed loop does no file I/O.
// Each session consumes one contiguous sequence, including its warmup prefix.
std::vector<runtime::AudioFrame> mix_frames(const std::vector<float>& a,
                                           const std::vector<float>& b,
                                           int stream, int count) {
  std::vector<runtime::AudioFrame> frames;
  frames.reserve(count);
  const float weight = 0.10f + 0.025f * static_cast<float>(stream);
  std::size_t i = (stream * 1733u) % a.size();
  std::size_t j = (stream * 3559u) % b.size();
  for (int frame = 0; frame < count; ++frame) {
    std::vector<float> samples(kHop);
    for (auto& sample : samples) {
      sample = (1.0f - weight) * a[i] + weight * b[j];
      if (++i == a.size()) i = 0;
      if (++j == b.size()) j = 0;
    }
    frames.push_back(runtime::AudioFrame::mono_16k(std::move(samples)));
  }
  return frames;
}

struct Stream {
  Stream(const runtime::HushModel& model, const runtime::CPUBackend& backend,
         std::vector<runtime::AudioFrame> frames)
      : session(model, backend), inputs(std::move(frames)) {}

  runtime::HushStreamSession session;
  std::vector<runtime::AudioFrame> inputs;
  std::size_t next = 0;

  runtime::AudioFrame process(runtime::CPUBackend& backend, runtime::MemoryPool& pool) {
    return session.process_audio(inputs.at(next++), "feat_erb", "feat_spec", "m", backend, pool);
  }
};

// FNV-1a over little-endian float32 bytes in tick, stream, sample order.
void validate(const runtime::AudioFrame& frame, std::uint64_t* hash) {
  if (frame.sample_count() != kHop) throw std::runtime_error("unexpected output length");
  for (float sample : frame.samples()) {
    if (!std::isfinite(sample)) throw std::runtime_error("non-finite output sample");
    if (hash) {
      const auto bits = std::bit_cast<std::uint32_t>(sample);
      for (int shift = 0; shift < 32; shift += 8) {
        *hash ^= (bits >> shift) & 0xffu;
        *hash *= 1099511628211ull;
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: meeting_foreground MODEL WAV_A WAV_B TICKS PEAK_STREAMS\n";
    return 2;
  }
  try {
#ifdef __APPLE__
    if (const char* qos = std::getenv("MEETING_QOS"); qos && std::string_view(qos) == "user-initiated") {
      if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) != 0) {
        throw std::runtime_error("unable to request user-initiated QoS");
      }
    }
#endif
    const int ticks = parse_count(argv[4], 120, 6000, "TICKS");
    const int peak = parse_count(argv[5], 1, kMaxStreams, "PEAK_STREAMS");
    const int begin = ticks / 3;
    const int end = 2 * ticks / 3;
    const auto a = runtime::read_wav_mono16(argv[2]);
    const auto b = runtime::read_wav_mono16(argv[3]);
    if (a.empty() || b.empty()) throw std::invalid_argument("input WAV must contain samples");
    const auto model = runtime::HushModel::load(argv[1]);
    runtime::CPUBackend backend;
    runtime::MemoryPool pool;
    std::vector<std::unique_ptr<Stream>> streams;
    for (int i = 0; i < peak; ++i) {
      const int count = kWarmup + (i == 0 ? ticks : end - begin);
      auto stream = std::make_unique<Stream>(model, backend, mix_frames(a, b, i, count));
      for (int n = 0; n < kWarmup; ++n) {
        validate(stream->process(backend, pool), nullptr);
        pool.reset();
      }
      streams.push_back(std::move(stream));
    }

    std::array<std::int64_t, kMaxStreams> completed{};
    std::uint64_t hash = 14695981039346656037ull;
    std::cout << "READY" << std::endl;
    std::string signal;
    if (!std::getline(std::cin, signal)) throw std::runtime_error("missing start signal");
    const auto t0 = Clock::now();
    std::cout << "START" << std::endl;
    for (int tick = 0; tick < ticks; ++tick) {
      // Absolute release times preserve backlog when a previous tick overran.
      std::this_thread::sleep_until(t0 + tick * kPeriod);
      const int active = (tick >= begin && tick < end) ? peak : 1;
      for (int i = 0; i < active; ++i) {
        const auto output = streams[i]->process(backend, pool);
        completed[i] = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
        validate(output, &hash);
        pool.reset();
      }
      std::cout << "TICK " << tick;
      for (int i = 0; i < active; ++i) std::cout << ' ' << completed[i];
      std::cout << std::endl;
    }
    std::cout << "END " << std::hex << std::setfill('0') << std::setw(16) << hash << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "meeting_foreground: " << error.what() << '\n';
    return 1;
  }
}
