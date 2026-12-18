#pragma once
// Paced, matched-work experiment. All reporting and reference scoring is
// outside the getrusage window. The final drain (including late work) is in it.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/resource.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "runtime/cpu_backend.h"
#include "runtime/metal_backend.h"
#include "runtime/hush_gru.h"
#include "runtime/voice_runtime.h"
#include "runtime/voiceflow_hush.h"

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Audio = std::vector<float>;
using Batch = std::vector<AudioFrame>;
constexpr auto budget = 30ms;
constexpr auto step = 10ms;
constexpr double tolerance = 5e-5;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
double ms(Time a, Time b) { return std::chrono::duration<double, std::milli>(b-a).count(); }
struct Usage { double user, system; };
Usage usage() {
  rusage u{};
  check(!getrusage(RUSAGE_SELF, &u), "getrusage failed");
  auto value = [](timeval t) { return 1000.*t.tv_sec + .001*t.tv_usec; };
  return {value(u.ru_utime), value(u.ru_stime)};
}
NSString* sysinfo(const char* key) {
  char buf[256]{};
  std::size_t n = sizeof(buf);
  check(!sysctlbyname(key, buf, &n, nullptr, 0), "sysctl failed");
  return @(buf);
}
NSString* digest(const Audio& x) {
  unsigned char buf[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(x.data(), static_cast<CC_LONG>(x.size()*sizeof(float)), buf);
  auto* out = [NSMutableString string];
  for (auto v : buf) [out appendFormat:@"%02x", v];
  return out;
}
double energy(const Audio& x) {
  return std::inner_product(x.begin(), x.end(), x.begin(), 0.) / x.size();
}
double score(const Audio& clean, const Audio& audio) {
  check(clean.size() == audio.size(), "SI-SDR length mismatch");
  const double a = std::accumulate(clean.begin(), clean.end(), 0.)/clean.size();
  const double b = std::accumulate(audio.begin(), audio.end(), 0.)/audio.size();
  double aa = 0, bb = 0, ab = 0;
  for (std::size_t i = 0; i < clean.size(); ++i) {
    double x = clean[i]-a, y = audio[i]-b;
    aa += x*x; bb += y*y; ab += x*y;
  }
  double projection = ab*ab/std::max(1e-15, aa);
  return 10*std::log10(std::max(1e-15, projection)/std::max(1e-15, bb-projection));
}
double error(const Audio& ref, const Audio& y) {
  check(ref.size() == y.size(), "reference length mismatch");
  double worst = 0;
  for (std::size_t i=0; i<ref.size(); ++i) {
    check(std::isfinite(y[i]) && std::isfinite(ref[i]), "non-finite output");
    worst = std::max(worst, std::abs(double(y[i])-ref[i]));
  }
  return worst;
}

struct Output { Audio model, wet; };
struct Signal {
  Audio clean, mix;
  Output reference;
  Signal(const Audio& a, const Audio& b, std::size_t n) : clean(n), mix(n) {
    const double gain = std::sqrt(energy(a)/energy(b))*std::pow(10., -18./20.);
    double peak = 0;
    for (std::size_t i=0; i<n; ++i) {
      clean[i] = a[i%a.size()];
      mix[i] = clean[i] + gain*b[i%b.size()];
      peak = std::max({peak, std::abs(double(mix[i])), std::abs(double(clean[i]))});
    }
    const double scale = std::min(1., .92/peak);
    for (auto* track : {&clean, &mix}) for (float& v : *track) v *= scale;
  }
};

struct Stall final : Processor {
  explicit Stall(const std::vector<int>& delays) : delays_(delays) {}
  StreamSpec spec() const override { return {}; }
  void process(PCM&, const Backend&, MemoryPool&) override {
    int delay = delays_.at(index_++);
    if (delay) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  }
  void reset() override { index_ = 0; }
  const std::vector<int>& delays_;
  std::size_t index_ = 0;
};

struct Event {
  Result result;
  Packet packet;
  double consume_ms = 0;
};

struct QueueLimit : std::runtime_error { using std::runtime_error::runtime_error; };

struct Track {
  const Signal& signal;
  std::vector<Event> events;
  std::vector<int> delays;
  Audio raw;
  std::size_t received = 0;
  std::uint64_t epoch = 1;
  std::unique_ptr<VoiceStream> stream;  // join before the captured buffers die

  Track(const Signal& x, int n, bool stall) : signal(x), events(n), delays(n) {
    if (stall) { delays[n/4] = 40; delays[2*n/3] = 80; }
    raw.reserve(n*hop);
  }
  void open(VoiceRuntime& runtime, const HushModel& model, const StreamOptions& opts) {
    stream = runtime.open({"hush/1", [this, &model](const Backend& b) {
      Chain nodes;
      nodes.emplace_back(std::make_unique<Hush>(model, b, true, [this](const PCM& y) {
        raw.insert(raw.end(), y.begin(), y.end());
      }));
      nodes.emplace_back(std::make_unique<Gain>(1.f));
      nodes.emplace_back(std::make_unique<Stall>(delays));
      return nodes;
    }}, opts);
  }
  std::size_t valid(std::size_t i) const { return std::min(hop, signal.mix.size()-i*hop); }
  void drain() {
    Result r;
    while (stream->poll_trace(r)) {
      check(received < events.size() && r.key == Key{stream->id(),epoch,received*hop} &&
            r.valid == valid(received), "result gap, reorder, or cross-stream output");
      events[received++].result = r;
    }
  }
  void read(int i, Time origin) {
    auto& e = events.at(i);
    auto& p = e.packet;
    check(stream->read(Clock::now(), p) == Read::Ready && p.key == Key{stream->id(),epoch,i*hop}
          && p.valid == valid(i) && p.deadline == origin+i*step+budget, "delivery gap or wrong epoch");
    e.consume_ms = ms(origin, Clock::now());
  }
  void push(int tick) {
    const AudioBlock block{tick*hop, {signal.mix.data()+tick*hop, valid(tick)}};
    Push status = stream->push(block);
    for (int j=0; status==Push::Busy && j<100; ++j) {
      std::this_thread::yield();
      status = stream->push(block);
    }
    if (status == Push::Full) throw QueueLimit("input queue full");
    check(status==Push::Accepted, "unaccepted input");
    if (tick+1 == static_cast<int>(events.size())) {
      const auto tail = stream->finish();
      if (tail==Push::Full) throw QueueLimit("tail queue full");
      check(tail==Push::Accepted, "tail failed");
    }
  }
  void finish() {
    check(stream->wait(120s), "stream drain timed out");
    drain();
    Packet p;
    check(stream->read(Clock::now(), p)==Read::End && received==events.size(), "unfinished trace");
  }
  NSDictionary* report(Time origin) {
    const auto m = stream->metrics();
    check(m.delivered==events.size() && raw.size()==events.size()*hop, "missing processed frames");
    raw.resize(signal.mix.size());
    auto* frames = [NSMutableArray array];
    Audio wet, delivered;
    for (std::size_t i=0; i<events.size(); ++i) {
      const auto& e = events[i];
      const auto& r = e.result;
      const auto& route = r.route;
      const auto& d = e.packet.delivery;
      const bool enhanced = d.outcome == Outcome::Enhanced;
      const bool fallback = d.outcome == Outcome::Fallback;
      bool aligned = true;
      for (std::size_t j=0; j<r.valid; ++j) {
        const float expected = enhanced ? r.samples[j] : fallback ? signal.mix[i*hop+j] : 0.f;
        aligned &= d.samples[j]==expected;
        wet.push_back(r.samples[j]);
        delivered.push_back(d.samples[j]);
      }
      check(aligned, "misaligned delivered PCM");
      id remaining = route.remaining_us ? (id)@(*route.remaining_us) : (id)[NSNull null];
      [frames addObject:@{@"stream":@(r.key.stream), @"epoch":@(r.key.epoch), @"sample":@(r.key.sample),
        @"valid":@(r.valid), @"ready_ms":@(ms(origin,r.ready)), @"consume_ms":@(e.consume_ms),
        @"path":route.path==ComputePath::CPU?@"cpu":@"metal",
        @"cpu_us":@(route.service_us.cpu_us+route.backlog_us.cpu_us),
        @"metal_us":@(route.service_us.metal_us+route.backlog_us.metal_us),
        @"remaining_us":remaining, @"status":enhanced?@"enhanced":fallback?@"fallback":@"missing",
        @"inject_ms":@(delays[i]), @"pcm_ok":@(aligned)}];
    }
    return @{@"id":@(stream->id()), @"submitted_samples":@(m.submitted_samples),
      @"trace_dropped":@(m.trace_dropped), @"dropped":@(m.processing.input_full+m.processing.output_full+m.window_full),
      @"high_water":@(m.processing.high_water), @"enhanced":@(m.enhanced), @"fallback":@(m.fallback),
      @"missing":@(m.missing), @"model_max_error":@(error(signal.reference.model,raw)),
      @"max_error":@(error(signal.reference.wet,wet)), @"input_db":@(score(signal.clean,signal.mix)),
      @"model_db":@(score(signal.clean,raw)), @"enhanced_db":@(score(signal.clean,wet)),
      @"delivered_db":@(score(signal.clean,delivered)), @"frames":frames,
      @"input_sha256":digest(signal.mix), @"model_sha256":digest(raw), @"enhanced_sha256":digest(wet)};
  }
};

// Operational warm-up and recorded sweeps use the same generation boundary.
[[maybe_unused]] void warm_streams(std::vector<std::unique_ptr<Track>>& tracks,
                                   Time& origin, double& warm_ms, double& warm_cpu_ms) {
  const auto begin = Clock::now();
  const auto prior = usage();
  // Warm private state and workers using silence only. Discard every
  // result and change epoch before the first real sample is accepted.
  std::array<float,6*hop> zeros{};
  for (auto& t : tracks) {
    auto status = t->stream->push({0,zeros});
    while (status==Push::Busy && Clock::now()-begin<1s) {
      std::this_thread::yield();
      status = t->stream->push({0,zeros});
    }
    check(status==Push::Accepted,"warm-up admission failed");
  }
  for (auto& t : tracks) {
    check(t->stream->wait(5s) && t->raw.size()==5*hop,"warm-up drain failed");
    t->raw.clear();
  }
  origin = Clock::now()+25ms;
  for (auto& t : tracks) {
    t->stream->reset(origin);
    t->epoch = t->stream->metrics().epoch;
    check(t->epoch==2 && t->stream->metrics().submitted_samples==0, "warm-up reset failed");
  }
  const auto after = usage();
  warm_ms = ms(begin,Clock::now());
  warm_cpu_ms = (after.user-prior.user)+(after.system-prior.system);
}
}  // namespace
