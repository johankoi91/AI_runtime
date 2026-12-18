#pragma once

// Implementation detail shared by the native capture worker and device-free tests.
#import <AudioToolbox/AudioToolbox.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace runtime::voiceflow::capture_detail {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr OSStatus again = 'wait', overflow = 'full', changed = 'swap', malformed = 'size';
constexpr double target_rate = 16000;

inline void check(OSStatus status, const char* message) {
  if (status != noErr)
    throw std::runtime_error(std::string(message) + "（Core Audio " + std::to_string(status) + "）");
}

inline AudioStreamBasicDescription format(double rate) {
  return {rate, kAudioFormatLinearPCM, kAudioFormatFlagsNativeFloatPacked,
          sizeof(float), 1, sizeof(float), 1, 32, 0};
}

// AudioQueue serial callback -> single worker. Only the producer writes head.
// The converter never sees pointers into reusable AudioQueue or ring storage.
struct CapturePipe {
  std::vector<float> ring;
  std::atomic<std::size_t> head{0}, tail{0};
  std::atomic<OSStatus> failure{noErr};
  std::atomic_bool active{false};
  std::array<float, 2048> scratch{};
  AudioConverterRef converter = nullptr;
  Clock::time_point last_data{};
  std::size_t digital_silence = 0;

  explicit CapturePipe(double rate) {
    if (!std::isfinite(rate) || rate < 8000 || rate > 384000)
      throw std::runtime_error("麦克风采样率不受支持");
    ring.resize(static_cast<std::size_t>(std::ceil(rate * .25)));
    if (rate == target_rate) return;
    const auto in = format(rate), out = format(target_rate);
    check(AudioConverterNew(&in, &out, &converter), "无法建立 16 kHz 采样转换器");
    const UInt32 quality = kAudioConverterQuality_High;
    auto status = AudioConverterSetProperty(converter, kAudioConverterSampleRateConverterQuality,
                                            sizeof(quality), &quality);
    if (status != noErr) {
      AudioConverterDispose(converter);
      check(status, "无法配置麦克风采样转换质量");
    }
  }
  ~CapturePipe() {
    if (converter) AudioConverterDispose(converter);
    std::fill(ring.begin(), ring.end(), 0.f);
    scratch.fill(0.f);
  }

  void fail(OSStatus code) noexcept {
    OSStatus expected = noErr;
    failure.compare_exchange_strong(expected, code);
  }

  void push(const float* data, std::size_t n) noexcept {
    const auto write = head.load(std::memory_order_relaxed);
    if (n > ring.size() - (write - tail.load(std::memory_order_acquire))) {
      fail(overflow);
      return;
    }
    const auto pos = write % ring.size(), first = std::min(n, ring.size() - pos);
    std::copy_n(data, first, ring.data() + pos);
    std::copy_n(data + first, n - first, ring.data());
    head.store(write + n, std::memory_order_release);
  }

  std::size_t pop(std::span<float> dst) noexcept {
    const auto read = tail.load(std::memory_order_relaxed);
    const auto n = std::min(dst.size(), head.load(std::memory_order_acquire) - read);
    const auto pos = read % ring.size(), first = std::min(n, ring.size() - pos);
    std::copy_n(ring.data() + pos, first, dst.data());
    std::copy_n(ring.data(), n - first, dst.data() + first);
    tail.store(read + n, std::memory_order_release);
    return n;
  }

  static OSStatus supply(AudioConverterRef, UInt32* packets, AudioBufferList* buffers,
                         AudioStreamPacketDescription**, void* context) noexcept {
    auto& self = *static_cast<CapturePipe*>(context);
    const auto count = self.pop(std::span(self.scratch).first(std::min<std::size_t>(*packets, self.scratch.size())));
    *packets = static_cast<UInt32>(count);
    buffers->mNumberBuffers = 1;
    buffers->mBuffers[0] = {1, UInt32(count * sizeof(float)), self.scratch.data()};
    // Zero packets with noErr means permanent EOF and flushes the filter.
    // A temporary error preserves fractional phase and any partial output.
    return count ? noErr : again;
  }

  std::size_t read(std::span<float> dst) {
    const auto error = failure.load();
    if (error == changed) throw std::runtime_error("麦克风或采样率已切换，请重新开始");
    if (error == overflow) throw std::runtime_error("麦克风缓冲区溢出，录音不连续，请降低负载后重试");
    if (error == malformed) throw std::runtime_error("麦克风返回了无效的音频数据");
    check(error, "麦克风采集已中断，请检查输入设备");
    if (dst.empty()) return 0;
    std::size_t count = 0;
    if (converter) {
      const UInt32 capacity = static_cast<UInt32>(std::min<std::size_t>(dst.size(), 4096));
      UInt32 packets = capacity;
      AudioBufferList out{1, {{1, UInt32(capacity * sizeof(float)), dst.data()}}};
      auto status = AudioConverterFillComplexBuffer(converter, supply, this, &packets, &out, nullptr);
      if (status != again) check(status, "麦克风采样率转换失败");
      if (packets > capacity || out.mBuffers[0].mDataByteSize != packets * sizeof(float))
        throw std::runtime_error("采样率转换返回的音频长度异常");
      count = packets;
    } else {
      count = pop(dst);
    }
    const auto now = Clock::now();
    if (count) last_data = now;
    else if (now - last_data > 2s)
      throw std::runtime_error("两秒内未收到麦克风数据，请检查输入设备与录音权限");
    for (float x : dst.first(count)) {
      if (!std::isfinite(x)) throw std::runtime_error("麦克风返回了无效的音频样本");
      digital_silence = x == 0.f ? digital_silence + 1 : 0;
      if (digital_silence >= 2 * target_rate)
        throw std::runtime_error("麦克风连续两秒输出全零，请检查静音开关和系统输入设置");
    }
    return count;
  }
};

}  // namespace runtime::voiceflow::capture_detail
