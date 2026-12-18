// Single-threaded I/O owner, separate inference worker. No model files or SDK.
#include "runtime/cpu_backend.h"
#include "runtime/voice_runtime.h"

#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

int main() {
  using namespace runtime;
  using namespace runtime::voiceflow;
  using namespace std::chrono_literals;

  // Only the CPU is available. These costs are illustrative, not measurements.
  VoiceRuntime engine(std::make_shared<CPUBackend>(), nullptr, {{"gain/160", {20, 20}}});
  Pipeline pipeline{"gain/160", [](const Backend&) {
    Chain nodes;
    nodes.push_back(std::make_unique<Gain>(0.5f));
    return nodes;
  }};
  StreamOptions options;
  options.first_release = Clock::now() + 10ms;
  options.budget = 50ms;
  auto stream = engine.open(std::move(pipeline), options);
  std::array<float, 250> audio;
  audio.fill(0.5f);
  auto send = [&](AudioBlock block) {
    // This producer reads a file-like buffer. A capture callback must return
    // promptly and retain a rejected block for the next I/O opportunity.
    for (int i = 0; i < 20; ++i) {
      const auto status = stream->push(block);
      if (status == Push::Accepted) return;
      if (status != Push::Busy) break;
      std::this_thread::sleep_for(50us);
    }
    throw std::runtime_error("failed to submit audio");
  };
  send({0, std::span(audio).first(80)});
  send({80, std::span(audio).subspan(80)});
  if (stream->finish() != Push::Accepted) return 1;

  auto next = options.first_release + options.budget;
  std::size_t received = 0;
  for (;;) {
    std::this_thread::sleep_until(next);
    Packet packet;
    auto state = stream->read(Clock::now(), packet);
    if (state == Read::End) break;
    if (state != Read::Ready || packet.delivery.outcome != Outcome::Enhanced ||
        packet.key.sample != received || !packet.valid) return 2;
    for (std::size_t i = 0; i < packet.valid; ++i)
      if (packet.delivery.samples[i] != 0.25f) return 3;
    std::cout << "offset=" << packet.key.sample << " valid=" << packet.valid
              << " first=" << packet.delivery.samples[0] << '\n';
    received += packet.valid;
    next += 10ms;
  }
  return received == audio.size() && stream->metrics().delivered == 2 ? 0 : 4;
}
