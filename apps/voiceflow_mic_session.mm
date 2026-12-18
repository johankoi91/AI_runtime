#include "runtime/hush_plan.h"
#include "voiceflow_mic_session.h"
#include "voiceflow_capture.h"

#include "runtime/hush_gru.h"
#include "runtime/voice_runtime.h"
#include "runtime/voiceflow_hush.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
constexpr std::size_t rate = 16000, keep = 30 * rate, limit = 60 * rate;
constexpr std::size_t fixture_samples = rate * 3 / 2;
constexpr auto budget = 30ms;

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

std::string asset(NSString* name) {
  NSURL* url = [NSBundle.mainBundle.resourceURL URLByAppendingPathComponent:name];
  require(url && [NSFileManager.defaultManager isReadableFileAtPath:url.path], "缺少应用内置资源。");
  return url.fileSystemRepresentation;
}

// Circular PCM16 storage keeps aligned original and delivered audio in memory.
struct AudioTail {
  std::vector<std::int16_t> ring = std::vector<std::int16_t>(keep);
  std::size_t total = 0;

  void append(const PCM& pcm, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      require(std::isfinite(pcm[i]), "采集或推理出现非有限采样。");
      ring[total++ % keep] = std::lround(std::clamp(pcm[i] * 32768.f, -32768.f, 32767.f));
    }
  }

  NSArray* peaks(double* db = nullptr) const {
    const auto count = std::min<std::size_t>(total, rate / 10);
    double energy = 0;
    auto* values = [NSMutableArray arrayWithCapacity:50];
    for (std::size_t i = 0; i < 50; ++i) {
      double peak = 0;
      for (auto j = i * count / 50; j < (i + 1) * count / 50; ++j) {
        double v = ring[(total - count + j) % keep] / 32768.;
        energy += v * v;
        if (std::abs(v) > std::abs(peak)) peak = v;
      }
      [values addObject:@(peak)];
    }
    if (db) *db = 10. * std::log10(std::max(1.e-10, count ? energy / count : 0.));
    return values;
  }

  NSString* dataURL() const {
    const auto n = std::min(total, keep);
    auto* wav = [NSMutableData dataWithLength:44 + n * 2];
    auto* p = static_cast<std::uint8_t*>(wav.mutableBytes);
    auto write = [&](std::size_t pos, std::uint32_t v, int bytes = 4) {
      for (int i = 0; i < bytes; ++i) p[pos + i] = (v >> (8 * i)) & 255;
    };
    std::memcpy(p, "RIFF", 4);
    write(4, 36 + n * 2);
    std::memcpy(p + 8, "WAVEfmt ", 8);
    write(16, 16);
    write(20, 1, 2);
    write(22, 1, 2);
    write(24, rate);
    write(28, rate * 2);
    write(32, 2, 2);
    write(34, 16, 2);
    std::memcpy(p + 36, "data", 4);
    write(40, n * 2);
    for (std::size_t i = 0; i < n; ++i)
      write(44 + i * 2, static_cast<std::uint16_t>(ring[(total - n + i) % keep]), 2);
    return [@"data:audio/wav;base64," stringByAppendingString:[wav base64EncodedStringWithOptions:0]];
  }
};

struct Slot {
  PCM raw;
  std::size_t valid;
  std::optional<Result> result;
};

struct Session {
  Time origin = Clock::now();
  std::unique_ptr<VoiceStream> stream;
  std::deque<Slot> pending;
  std::vector<Time> release;
  std::vector<double> latencies;
  std::size_t delivered = 0, enhanced = 0, reported = 0;
  AudioTail raw, wet;

  Session(VoiceRuntime& runtime, const HushModel& model) {
    StreamOptions opts;
    opts.first_release = origin;
    opts.budget = budget;
    opts.capacity = 32;  // tolerate bursty device reads, still bounded
    stream = runtime.open({"mic/hush", [&model](const Backend& cpu) {
      return hush_chain(model, cpu);
    }}, opts);
    release.reserve(limit / hop);
    latencies.reserve(limit / hop);
  }

  void collect() {
    Result r;
    while (stream->poll_trace(r)) {
      auto index = latencies.size();
      require(index < release.size() && r.key == Key{stream->id(), 1, index * hop},
              "推理帧顺序异常。");
      latencies.push_back(std::chrono::duration<double, std::milli>(r.ready - release[index]).count());
      if (index >= delivered) pending.at(index - delivered).result = r;
    }
  }

  void consume() {
    collect();
    while (!pending.empty() && Clock::now() >= release[delivered] + budget) {
      auto& slot = pending.front();
      Packet packet;
      // Retire the runtime's slot on its nominal sample clock. Gate the
      // actual delivered PCM against the capture clock below: callback
      // jitter and clock drift must not shift later frames' 30 ms budgets.
      const auto tick = origin + static_cast<std::int64_t>(delivered) * hop_period + budget;
      require(stream->read(tick, packet) == Read::Ready &&
              packet.key == Key{stream->id(), 1, delivered * hop} && packet.valid == slot.valid,
              "录音时钟与处理帧未对齐。");
      collect();
      const auto sent = deliver(packet.key, release[delivered] + budget,
                                slot.result ? &*slot.result : nullptr, nullptr);
      raw.append(slot.raw, slot.valid);
      wet.append(sent.samples, slot.valid);
      enhanced += sent.outcome == Outcome::Enhanced;
      ++delivered;
      pending.pop_front();
    }
  }

  void submit(const PCM& samples, std::size_t valid, Time available) {
    const AudioBlock block{release.size() * hop, {samples.data(), valid}};
    const auto until = Clock::now() + 5ms;
    auto status = stream->push(block);
    while (status == Push::Busy && Clock::now() < until) {
      std::this_thread::yield();
      status = stream->push(block);
    }
    if (status != Push::Accepted) {
      stream->wait(0ms);
      throw std::runtime_error("推理积压过多，已停止录音以避免样本错位。");
    }
    pending.push_back({samples, valid, {}});
    release.push_back(available);
  }

  void finish() {
    require(stream->finish() == Push::Accepted, "无法排入最后一帧。");
    while (!pending.empty()) {
      std::this_thread::sleep_until(release[delivered] + budget);
      consume();
    }
    require(stream->wait(2s), "模型排尾超时。");
    collect();
    Packet end;
    require(stream->read(Clock::now(), end) == Read::End &&
            latencies.size() == release.size() && !stream->metrics().trace_dropped &&
            raw.total == wet.total && raw.total == stream->metrics().submitted_samples,
            "输入和输出的总采样数不一致。");
  }

  NSMutableDictionary* report(NSString* type, NSString* device, double inputRate, bool fixture) {
    auto times = latencies;
    double p99 = 0, db = 0;
    if (!times.empty()) {
      auto p = times.begin() + (times.size() * 99 + 99) / 100 - 1;
      std::nth_element(times.begin(), p, times.end());
      p99 = *p;
    }
    auto* recent = [NSMutableArray array];
    while (reported < latencies.size()) [recent addObject:@(latencies[reported++])];
    auto* input = raw.peaks(&db);
    return [@{@"ok":@YES, @"type":type, @"device":device, @"input_rate":@(inputRate),
      @"fixture":@(fixture), @"seconds":@(double(raw.total) / rate), @"samples":@(raw.total),
      @"retained_samples":@(std::min(raw.total, keep)), @"frames":@(delivered),
      @"enhanced":@(enhanced), @"missing":@(delivered - enhanced), @"p99_ms":@(p99),
      @"queue":@(stream->metrics().processing.queued), @"level_db":@(db),
      @"input":input, @"output":wet.peaks(), @"latency_ms":recent,
      @"message":fixture ? @"内置录音验证中" : @"正在本机处理，超时帧静音。"} mutableCopy];
  }
};
}  // namespace

NSDictionary* VoiceFlowMicSession(const std::atomic_bool& stop, bool fixture,
                                  void (^progress)(NSDictionary*)) {
  try {
    NSDictionary* cancelled = @{@"type":@"cancelled", @"ok":@NO, @"message":@"录音已取消。"};
    if (stop.load()) return cancelled;
    auto model = HushModel::load(asset(@"model.tar.gz"));
    auto backend = std::make_shared<PlannedCPU>();
    RuntimeOptions opts;
    opts.policy = RoutingPolicy::CPUOnly;
    opts.online_costs = true;
    VoiceRuntime engine(backend, nullptr, {{"mic/hush", {2000, 2000, 0, 0, false}}}, opts);
    Session session(engine, model);
    std::unique_ptr<MicCapture> capture;
    std::vector<float> source;
    NSString* device = @"内置语音";
    double inputRate = rate;
    if (stop.load()) return cancelled;
    if (fixture) {
      source = read_wav_mono16(asset(@"hush-demo-target.wav"));
      require(source.size() >= fixture_samples, "内置录音太短。");
    } else {
      capture = std::make_unique<MicCapture>();
      capture->start();
      device = [NSString stringWithUTF8String:capture->device().c_str()];
      if (!device.length) device = @"系统默认麦克风";
      inputRate = capture->input_rate();
      require(std::isfinite(inputRate) && inputRate > 0, "录音设备采样率无效。");
    }
    const auto started = Clock::now();
    auto lastInput = started, nextUpdate = started + 100ms;
    if (progress) progress(session.report(@"recording", device, inputRate, fixture));
    PCM partial{};
    std::array<float, 1024> buffer{};
    std::size_t total = 0, used = 0, part = 0;
    const auto maxSamples = fixture ? fixture_samples : limit;
    while (!stop.load() && total < maxSamples && Clock::now() < started + 60s) {
      session.consume();
      std::size_t n = 0;
      if (fixture) {
        // Intentionally split hops and coalesce others to cover short reads.
        constexpr std::array<std::size_t, 5> blocks{71, 249, 160, 107, 213};
        const auto count = std::min(blocks[part % blocks.size()], maxSamples - total);
        if (Clock::now() >= started + std::chrono::duration<double>(double(total + count) / rate)) {
          std::copy_n(source.data() + total, count, buffer.data());
          n = count;
          ++part;
        }
      } else {
        n = capture->read(std::span<float>(buffer).first(std::min(buffer.size(), maxSamples - total)));
      }
      const auto now = Clock::now();
      if (n) {
        lastInput = now;
        total += n;
        for (std::size_t i = 0; i < n; ++i) {
          require(std::isfinite(buffer[i]), "录音设备返回了无效采样。");
          partial[used++] = buffer[i];
          if (used == hop) {
            session.submit(partial, used, now);
            used = 0;
          }
        }
      } else {
        require(now - lastInput < 2s, "未收到麦克风音频，请检查输入设备。");
        std::this_thread::sleep_for(1ms);
      }
      if (progress && now >= nextUpdate) {
        @autoreleasepool { progress(session.report(@"progress", device, inputRate, fixture)); }
        nextUpdate = now + 100ms;
      }
    }
    if (capture) capture->stop();
    if (!total) return cancelled;
    if (used) session.submit(partial, used, lastInput);
    session.finish();
    NSMutableDictionary* result = session.report(@"done", device, inputRate, fixture);
    result[@"raw_wav"] = session.raw.dataURL();
    result[@"enhanced_wav"] = session.wet.dataURL();
    result[@"message"] = total > keep ? @"已停止，保留最后 30 秒供试听。" : @"已停止，可对齐试听两路声音。";
    return result;
  } catch (const std::exception& e) {
    return @{@"type":@"error", @"ok":@NO, @"message":@(e.what())};
  }
}
