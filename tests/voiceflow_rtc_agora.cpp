// Compile against the actual SDK interface. No engine or network is created.
#include "runtime/voiceflow_rtc_agora.h"
#include "runtime/cpu_backend.h"

#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace runtime::voiceflow::rtc;
using namespace std::chrono_literals;
using Observer = agora::media::IAudioFrameObserver;
void check(bool ok, const char* why) {
  if(!ok) throw std::runtime_error(why);
}
void exercise() {
  CPUBackend cpu;
  ComputeScheduler scheduler({{"pcm",{1,1}}},RoutingPolicy::CPUOnly);
  Chain nodes;
  nodes.emplace_back(std::make_unique<Gain>(.5f));
  StreamSession session(17,std::move(nodes),scheduler,cpu,cpu,"pcm",12);
  CaptureBridge capture(session,17);
  AgoraCaptureObserver adapter(capture,"local-fixture");
  Observer& sdk=adapter;
  auto params=sdk.getRecordAudioParams();
  check(sdk.getObservedAudioFramePosition()==Observer::AUDIO_FRAME_POSITION_RECORD &&
        params.sample_rate==16000 && params.channels==1 && params.samples_per_call==160 &&
        params.mode==agora::rtc::RAW_AUDIO_FRAME_OP_MODE_READ_WRITE,"wrong SDK position or parameters");
  auto epoch=capture.start();
  Observer::AudioFrame frame;
  frame.samplesPerChannel=160;
  frame.samplesPerSec=16000;
  frame.channels=1;
  check(!sdk.onRecordAudioFrame("local-fixture",frame),"null accepted");
  Block pcm{};
  frame.buffer=pcm.data();
  check(!sdk.onRecordAudioFrame("other",frame),"cross-channel frame accepted");
  frame.samplesPerSec=48000;
  check(!sdk.onRecordAudioFrame("local-fixture",frame),"wrong rate accepted");
  frame.samplesPerSec=16000;
  frame.channels=2;
  check(!sdk.onRecordAudioFrame("local-fixture",frame),"stereo accepted");
  frame.channels=1;
  frame.samplesPerChannel=80;
  check(!sdk.onRecordAudioFrame("local-fixture",frame),"short data accepted");
  frame.samplesPerChannel=160;
  const auto start=Clock::now();
  for(int i=0;i<16;i++) {
    std::this_thread::sleep_until(start+i*10ms);
    pcm.fill(static_cast<std::int16_t>(2000+i*2));
    frame.renderTimeMs=1000+i*10;
    frame.rtpTimestamp=hop*i;
    check(sdk.onRecordAudioFrame("local-fixture",frame),"valid capture rejected");
    check(frame.renderTimeMs==1000+i*10 && frame.rtpTimestamp==hop*i && frame.buffer==pcm.data(),
          "SDK metadata changed");
    if(i<3) check(pcm==Block{} && adapter.last().sent==Sent::Priming,"raw audio leaked at start");
    else {
      Block expected{};
      expected.fill(static_cast<std::int16_t>(1000+i-3));
      check(pcm==expected && adapter.last().source==Key{17,epoch,static_cast<std::uint64_t>(i-3)*hop},
            "wrong delayed SDK output");
    }
  }
  capture.stop();
  pcm.fill(1200);
  check(!sdk.onRecordAudioFrame("local-fixture",frame) && pcm==Block{},"data after stop");
  capture.start();
  pcm.fill(400);
  check(sdk.onRecordAudioFrame("local-fixture",frame) && pcm==Block{},"old audio after restart");
  capture.stop();
}
} // namespace

int main() {
  try {
    exercise();
    std::cout<<"{\"ok\":true,\"interface\":\"agora::media::IAudioFrameObserver\","
                "\"virtual_callbacks\":16,\"sample_rate\":16000,\"samples_per_call\":160,"
                "\"channels\":1,\"delay_samples\":480,\"sdk_engine_started\":false}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
  }
}
