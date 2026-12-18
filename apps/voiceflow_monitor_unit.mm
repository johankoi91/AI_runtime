#include "voiceflow_monitor_output.h"

#import <AudioToolbox/AudioToolbox.h>
#import <AudioUnit/AudioUnit.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreAudio/HostTime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <thread>

namespace runtime::voiceflow {
namespace {
using namespace std::chrono_literals;
constexpr std::size_t capacity = 12;
static_assert(std::atomic<std::uint64_t>::is_always_lock_free &&
              std::atomic<OSStatus>::is_always_lock_free && std::atomic_bool::is_always_lock_free);

void requireUnit(OSStatus status, const char* what) {
  if (status != noErr)
    throw std::runtime_error(std::string(what) + "（Audio Unit " + std::to_string(status) + "）");
}

template<class T>
T property(AudioObjectID object, AudioObjectPropertySelector key) {
  const AudioObjectPropertyAddress address{key, kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
  T value{};
  UInt32 bytes = sizeof(value);
  requireUnit(AudioObjectGetPropertyData(object, &address, 0, nullptr, &bytes, &value),
              "无法读取默认音频输出设备");
  return value;
}

AudioDeviceID outputDevice() {
  auto device = property<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice);
  if (device == kAudioObjectUnknown || !property<UInt32>(device, kAudioDevicePropertyDeviceIsAlive))
    throw std::runtime_error("没有可用的音频输出设备，请检查系统声音设置。");
  return device;
}
}  // namespace

struct MonitorOutput::Impl {
  const bool muted;
  const bool render_check;
  std::jthread software;
  std::vector<float> captured;
  AudioUnit unit = nullptr;
  AudioDeviceID device = kAudioObjectUnknown;
  double native_rate = 0, input_step = 1, ticks_per_sample = 0;
  UInt32 channels = 0, max_frames = 0;
  std::vector<float> scratch;
  std::array<PCM, capacity> ring{};
  std::array<std::uint64_t, capacity> ends{};
  std::atomic<std::uint64_t> accepted{0}, rendered{0}, starved{0}, callbacks{0};
  std::atomic<OSStatus> failure{noErr};
  std::atomic_bool active{false};
  // The device callback owns these cursors. One pull may span several
  // input hops or end in the middle of one, including during resampling.
  std::uint64_t read = 0;
  double phase = 0;
  bool new_hop = true, silence = false;
  // The following fields are used only by the single producer.
  std::uint64_t played = 0, prev_callbacks = 0;
  Time progress{}, next_probe{};
  bool stopped = false, initialized = false;

  Impl(bool silent,bool manual) : muted(silent && !manual),render_check(manual) {}
  ~Impl() { stop(); }

  static OSStatus render(void* context, AudioUnitRenderActionFlags* flags,
                         const AudioTimeStamp* time, UInt32, UInt32 n, AudioBufferList* io) noexcept {
    auto& self = *static_cast<Impl*>(context);
    if (!n) return noErr;
    if (!io || n > self.max_frames || io->mNumberBuffers != self.channels) {
      self.failure.store(kAudio_ParamError, std::memory_order_release);
      return kAudio_ParamError;
    }
    const auto bytes = UInt32(n * sizeof(float));
    for (UInt32 channel = 0; channel < self.channels; ++channel) {
      auto& buf = io->mBuffers[channel];
      if (!buf.mData) buf.mData = self.scratch.data() + channel * self.max_frames;
      else if (buf.mDataByteSize < bytes) {
        self.failure.store(kAudio_ParamError, std::memory_order_release);
        return kAudio_ParamError;
      }
      buf.mDataByteSize = bytes;
    }
    auto* out = static_cast<float*>(io->mBuffers[0].mData);
    bool audible = false;
    if (self.active.load(std::memory_order_acquire)) {
      const auto begin = time && (time->mFlags & kAudioTimeStampHostTimeValid) && time->mHostTime
          ? time->mHostTime : AudioGetCurrentHostTime();
      for (UInt32 i = 0; i < n; ++i) {
        if (self.new_hop) {
          self.silence = self.read == self.accepted.load(std::memory_order_acquire);
          if (self.silence) self.starved.fetch_add(1, std::memory_order_relaxed);
          self.new_hop = false;
        }
        float sample = 0;
        if (!self.silence && !self.muted) {
          const auto& pcm = self.ring[self.read % capacity];
          const auto j = static_cast<std::size_t>(self.phase);
          sample = pcm[j];
          if (self.input_step != 1.) {
            // Fallback for hardware that refuses a 16 kHz client format.
            // Interpolate across packet boundaries only when input exists.
            float next = sample;
            if (j + 1 < hop) next = pcm[j + 1];
            else if (self.read + 1 < self.accepted.load(std::memory_order_acquire))
              next = self.ring[(self.read + 1) % capacity][0];
            sample += static_cast<float>(self.phase - j) * (next - sample);
          }
          audible = true;
        }
        out[i] = sample;
        self.phase += self.input_step;
        if (self.phase >= hop) {
          self.phase -= hop;
          self.new_hop = true;
          if (!self.silence) {
            self.ends[self.read % capacity] =
                begin + static_cast<std::uint64_t>((i + 1) * self.ticks_per_sample);
            ++self.read;
          }
        }
      }
      self.rendered.store(self.read, std::memory_order_release);
      self.callbacks.fetch_add(1, std::memory_order_release);
    } else {
      std::memset(out, 0, bytes);
    }
    for (UInt32 channel = 1; channel < self.channels; ++channel)
      std::memcpy(io->mBuffers[channel].mData, out, bytes);
    if (!audible && flags) *flags |= kAudioUnitRenderAction_OutputIsSilence;
    return noErr;
  }

  OSStatus configure(double rate, UInt32 count) {
    const AudioStreamBasicDescription format{
        rate, kAudioFormatLinearPCM, UInt32(kAudioFormatFlagsNativeFloatPacked) | UInt32(kAudioFormatFlagIsNonInterleaved),
        sizeof(float), 1, sizeof(float), count, 32, 0};
    auto status = AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input,
                                       0, &format, sizeof(format));
    if (status != noErr) return status;
    status = AudioUnitInitialize(unit);
    if (status != noErr) return status;
    initialized = true;
    channels = count;
    input_step = 16000. / rate;
    ticks_per_sample = AudioGetHostClockFrequency() / rate;
    return noErr;
  }

  void start() {
    if(render_check){
      // Run the exact same callback without an audio device. Use 256-sample
      // pulls so that a buffer boundary regularly splits a 160-sample hop.
      max_frames=256; channels=1;
      ticks_per_sample=AudioGetHostClockFrequency()/16000.;
      scratch.resize(max_frames);
      captured.reserve(16000*22);
      progress=next_probe=Clock::now();
      active=true;
      software=std::jthread([this](std::stop_token token){
        const auto start=Clock::now();
        const auto epoch=AudioGetCurrentHostTime();
        for(uint64_t n=0;!token.stop_requested();++n){
          std::this_thread::sleep_until(start+static_cast<int64_t>(n)*16ms);
          if(token.stop_requested())break;
          AudioBufferList list{};
          list.mNumberBuffers=1;
          list.mBuffers[0]={1,UInt32(256*sizeof(float)),scratch.data()};
          AudioTimeStamp stamp{};
          stamp.mFlags=kAudioTimeStampHostTimeValid;
          stamp.mHostTime=epoch+uint64_t(n*256*ticks_per_sample);
          AudioUnitRenderActionFlags flags=0;
          if(render(this,&flags,&stamp,0,256,&list)!=noErr)return;
          if(captured.size()+256<=captured.capacity())
            captured.insert(captured.end(),scratch.begin(),scratch.end());
        }
      });
      return;
    }
    device = outputDevice();
    native_rate = property<Float64>(device, kAudioDevicePropertyNominalSampleRate);
    if (!std::isfinite(native_rate) || native_rate < 8000 || native_rate > 384000)
      throw std::runtime_error("输出设备采样率不受支持。");
    const AudioComponentDescription desc{kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput,
                                         kAudioUnitManufacturer_Apple, 0, 0};
    const auto component = AudioComponentFindNext(nullptr, &desc);
    if (!component) throw std::runtime_error("找不到系统默认音频输出单元。");
    requireUnit(AudioComponentInstanceNew(component, &unit), "无法创建音频输出单元");
    const AURenderCallbackStruct callback{render, this};
    requireUnit(AudioUnitSetProperty(unit, kAudioUnitProperty_SetRenderCallback,
                                     kAudioUnitScope_Input, 0, &callback, sizeof(callback)),
                "无法设置音频渲染回调");
    // DefaultOutput normally handles both conversion and channel mapping.
    // Some device drivers require the hardware rate or two client channels.
    OSStatus status = configure(16000, 1);
    if (status) status = configure(16000, 2);
    if (status) status = configure(native_rate, 2);
    if (status) status = configure(native_rate, 1);
    requireUnit(status, "无法初始化音频输出格式");
    UInt32 bytes = sizeof(max_frames);
    requireUnit(AudioUnitGetProperty(unit, kAudioUnitProperty_MaximumFramesPerSlice,
                                     kAudioUnitScope_Global, 0, &max_frames, &bytes),
                "无法读取音频输出缓冲区大小");
    if (!max_frames || max_frames > 65536) throw std::runtime_error("音频输出缓冲区大小无效。");
    scratch.resize(channels * max_frames);
    progress = next_probe = Clock::now();
    active.store(true, std::memory_order_release);
    requireUnit(AudioOutputUnitStart(unit), "无法启动默认音频输出");
  }

  void refresh() {
    if ((!unit && !software.joinable()) || stopped) return;
    // Render callbacks run ahead of playback. Retire a real input only once
    // the corresponding output timestamp has passed on the host clock.
    const auto count = rendered.load(std::memory_order_acquire);
    const auto now = AudioGetCurrentHostTime();
    while (played < count && ends[played % capacity] <= now) ++played;
  }

  void check() {
    requireUnit(failure.load(std::memory_order_acquire), "音频渲染缓冲区异常");
    if ((!unit && !software.joinable()) || stopped) return;
    const auto now = Clock::now();
    const auto count = callbacks.load(std::memory_order_acquire);
    if (count != prev_callbacks) {
      progress = now;
      prev_callbacks = count;
    }
    if (now - progress > 2s)
      throw std::runtime_error("未收到音频输出回调，请检查默认输出设备。");
    if (!render_check && now >= next_probe) {
      next_probe = now + 200ms;
      if (outputDevice() != device ||
          property<Float64>(device, kAudioDevicePropertyNominalSampleRate) != native_rate)
        throw std::runtime_error("输出设备或采样率发生变化，请重新开始。");
    }
  }

  void stop() noexcept {
    if (stopped) return;
    refresh();
    stopped = true;
    active.store(false, std::memory_order_release);
    if(software.joinable()){software.request_stop();software.join();}
    if (unit) {
      AudioOutputUnitStop(unit);
      if (initialized) AudioUnitUninitialize(unit);
      AudioComponentInstanceDispose(unit);
      unit = nullptr;
    }
    for (auto& frame : ring) frame.fill(0.f);
    std::fill(scratch.begin(), scratch.end(), 0.f);
  }
};

MonitorOutput::MonitorOutput(bool muted,bool render_check) : impl_(std::make_unique<Impl>(muted,render_check)) {}
MonitorOutput::~MonitorOutput() = default;
bool MonitorOutput::push(const PCM& samples) {
  auto& s = *impl_;
  if (s.stopped || queued() >= capacity) return false;
  const auto head = s.accepted.load(std::memory_order_relaxed);
  auto& frame = s.ring[head % capacity];
  for (std::size_t i = 0; i < hop; ++i) {
    if (!std::isfinite(samples[i])) throw std::invalid_argument("输出音频中存在无效采样。");
    frame[i] = std::clamp(samples[i], -1.f, 1.f);
  }
  s.accepted.store(head + 1, std::memory_order_release);
  return true;
}
void MonitorOutput::start() {
  if (impl_->unit || impl_->software.joinable() || impl_->stopped) throw std::logic_error("请勿重复启动音频输出。");
  try { impl_->start(); }
  catch (...) { impl_->stop(); throw; }
}
void MonitorOutput::stop() { impl_->stop(); }
std::uint64_t MonitorOutput::consumed() const { impl_->refresh(); return impl_->played; }
std::uint64_t MonitorOutput::underruns() const { return impl_->starved.load(std::memory_order_relaxed); }
std::size_t MonitorOutput::queued() const {
  return impl_->stopped ? 0 : impl_->accepted.load(std::memory_order_relaxed) - consumed();
}
void MonitorOutput::check() const { impl_->check(); }
const std::vector<float>& MonitorOutput::rendered_samples() const {
  if(!impl_->stopped||!impl_->render_check)throw std::logic_error("渲染自检未结束");
  return impl_->captured;
}
}  // namespace runtime::voiceflow
