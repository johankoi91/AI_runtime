// Device-free: use the same streaming converter and bounded ring as MicCapture.
// No AudioQueue construction, HAL calls, microphone permissions or recorded files.
#include "../apps/voiceflow_capture_pipe.h"

#include <iostream>
#include <numbers>

namespace {
using namespace runtime::voiceflow::capture_detail;
using Audio = std::vector<float>;

void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

Audio convert(int rate, int frequency, std::span<const int> chunks, std::size_t output_capacity) {
  CapturePipe pipe(rate);
  Audio input(rate * 3), output;
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = .32 * std::sin(2 * std::numbers::pi * frequency * i / rate);
  pipe.last_data = Clock::now();
  std::array<float, 480> buffer{};
  require(pipe.read(buffer) == 0, "empty conversion must not signal EOF or produce a frame");
  for (std::size_t pos = 0, i = 0; pos < input.size(); ++i) {
    const auto size = std::min<std::size_t>(input.size() - pos, chunks[i % chunks.size()]);
    pipe.push(input.data() + pos, size);
    pos += size;
    while (auto n = pipe.read(std::span(buffer).first(output_capacity))) {
      output.insert(output.end(), buffer.begin(), buffer.begin() + n);
      require(output.size() <= 48000, "sample rate drift or duplicated audio");
    }
  }
  // The live converter retains filter history. Never flush after individual chunks.
  require(output.size() > 47700, "lost samples during resampling");
  if (rate == 16000) require(input == output, "native 16 kHz path changed audio");
  return output;
}

double rms(std::span<const float> audio) {
  double power = 0;
  for (float x : audio) power += double(x) * x;
  return std::sqrt(power / audio.size());
}

void continuous_conversion() {
  constexpr int irregular[] = {1, 21, 127, 63, 400, 224, 256, 790, 3, 19, 47, 500, 14};
  for (int rate : {8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000}) {
    const int large[] = {rate / 10}, callback[] = {(rate + 199) / 200};
    const auto ref = convert(rate, 997, large, 480);
    require(std::abs(rms(ref) - .32 / std::sqrt(2.)) < .003, "unexpected passband gain");
    auto compare = [&](const Audio& output) {
      require(output.size() == ref.size(), "chunking changed length");
      for (std::size_t i = 0; i < output.size(); ++i)
        require(std::abs(output[i] - ref[i]) <= 1e-5f, "chunking changed samples");
    };
    compare(convert(rate, 997, callback, 160));
    compare(convert(rate, 997, irregular, 160));
  }
  const auto rejected = convert(48000, 12990, irregular, 160);
  require(rms(std::span(rejected).subspan(1000)) < .001, "out-of-band signal aliased into speech");
}

void diagnostics() {
  auto expect = [](auto action, const char* message) {
    try {
      CapturePipe pipe(16000);
      pipe.last_data = Clock::now();
      std::array<float, 160> samples{};
      action(pipe, samples);
      pipe.read(samples);
    } catch (const std::runtime_error& error) {
      require(std::string(error.what()).find(message) != std::string::npos, "wrong capture diagnostic");
      return;
    }
    throw std::runtime_error("capture fault was silently ignored");
  };
  expect([](auto& pipe, auto&) {
    Audio oversized(pipe.ring.size() + 1, .1f);
    pipe.push(oversized.data(), oversized.size());
  }, "溢出");
  expect([](auto& pipe, auto&) { pipe.last_data -= 3s; }, "未收到");
  expect([](auto& pipe, auto&) { pipe.fail(changed); }, "切换");
  expect([](auto& pipe, auto& samples) {
    for (int i = 0; i < 200; ++i) {
      pipe.push(samples.data(), samples.size());
      pipe.read(samples);
    }
  }, "全零");
}
}  // namespace

int main() {
  try {
    continuous_conversion();
    diagnostics();
    std::cout << "PASS: eight input rates, continuous conversion, anti-aliasing and capture diagnostics\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
