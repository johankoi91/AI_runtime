#pragma once

// Optional integration. Obtain the matching native SDK headers separately.
// This header neither creates an engine nor starts capture or joins a channel.
#include "runtime/voiceflow_rtc.h"
#include <IAgoraMediaEngine.h>

#include <cstring>
#include <string>
#include <utility>

namespace runtime::voiceflow::rtc {

// One instance per serialized recording stream. The channel filter prevents
// two connections from advancing the same recurrent state. The host must
// quiesce callbacks before restarting, unregistering or destroying the bridge.
class AgoraCaptureObserver final : public agora::media::IAudioFrameObserver {
 public:
  AgoraCaptureObserver(CaptureBridge& bridge, std::string channel)
      : bridge_(bridge), channel_(std::move(channel)) {}

  int attach(agora::media::IMediaEngine& media) {
    return media.registerAudioFrameObserver(this);
  }
  static int detach(agora::media::IMediaEngine& media) {
    return media.registerAudioFrameObserver(nullptr);
  }

  int getObservedAudioFramePosition() override { return AUDIO_FRAME_POSITION_RECORD; }
  AudioParams getRecordAudioParams() override {
    return {16000, 1, agora::rtc::RAW_AUDIO_FRAME_OP_MODE_READ_WRITE, static_cast<int>(hop)};
  }
  bool onRecordAudioFrame(const char* channel, AudioFrame& frame) override {
    if (!channel || channel_ != channel || !frame.buffer || frame.type != FRAME_TYPE_PCM16 ||
        frame.samplesPerSec != 16000 || frame.samplesPerChannel != static_cast<int>(hop) ||
        frame.channels != 1 || frame.bytesPerSample != agora::rtc::TWO_BYTES_PER_SAMPLE) return false;
    // The SDK buffer can be unaligned and is valid only during this call.
    // Preserve its timestamps; account for delay_samples() when aligning video.
    const Time captured = Clock::now();
    Block pcm;
    std::memcpy(pcm.data(), frame.buffer, hop * sizeof(std::int16_t));
    last_ = bridge_.capture(pcm,captured);
    std::memcpy(frame.buffer, pcm.data(), hop * sizeof(std::int16_t));
    return last_.output() || last_.sent==Sent::Priming;
  }
  Receipt last() const noexcept { return last_; } // callback thread or after quiescence

  AudioParams getPlaybackAudioParams() override { return {}; }
  AudioParams getMixedAudioParams() override { return {}; }
  AudioParams getEarMonitoringAudioParams() override { return {}; }
  bool onPlaybackAudioFrame(const char*, AudioFrame&) override { return true; }
  bool onMixedAudioFrame(const char*, AudioFrame&) override { return true; }
  bool onEarMonitoringAudioFrame(AudioFrame&) override { return true; }
  using agora::media::IAudioFrameObserver::onPlaybackAudioFrameBeforeMixing;
  bool onPlaybackAudioFrameBeforeMixing(const char*, agora::rtc::uid_t, AudioFrame&) override {
    return true;
  }

 private:
  CaptureBridge& bridge_;
  const std::string channel_;
  Receipt last_{};
};
} // namespace runtime::voiceflow::rtc
