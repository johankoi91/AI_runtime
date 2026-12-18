// Real-time admission, GPU pressure and recovery of continuously live Hush streams.
// An exit failure invalidates the measurement. A missed deadline is a data point.
#include "runtime/hush_plan.h"
#include "runtime/hush_runtime.h"
#include "runtime/voiceflow_hush.h"

#include <mach/mach_time.h>
#include <sys/resource.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
constexpr auto budget = 30ms;
constexpr int delay = budget / hop_period;
constexpr int window = 1s / hop_period;
using Audio = std::vector<float>;

void check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
int number(std::string_view s, int low, int high) {
  int n = 0;
  auto end = s.data()+s.size();
  auto r = std::from_chars(s.data(), end, n);
  check(r.ec == std::errc{} && r.ptr == end && low <= n && n <= high, "invalid parameter");
  return n;
}
double ms(Time a, Time b) {
  return std::chrono::duration<double,std::milli>(b-a).count();
}
double cpu_ms() {
  rusage r{};
  check(getrusage(RUSAGE_SELF,&r)==0,"getrusage failed");
  return 1000.*(r.ru_utime.tv_sec+r.ru_stime.tv_sec) +
         .001*(r.ru_utime.tv_usec+r.ru_stime.tv_usec);
}
struct Pacer {
  mach_timebase_info_data_t ratio{};
  Pacer() { check(mach_timebase_info(&ratio)==KERN_SUCCESS && ratio.numer,"Mach timebase"); }
  void until(Time due) const {
    for (;;) {
      const auto t=mach_absolute_time();
      const auto now=Clock::now();
      if (now >= due) return;
      const auto ns=std::chrono::ceil<std::chrono::nanoseconds>(due-now).count();
      auto rc=mach_wait_until(t+(ns*ratio.denom+ratio.numer-1)/ratio.numer);
      check(rc==KERN_SUCCESS || rc==KERN_ABORTED,"Mach clock wait");
    }
  }
};
double power(const Audio& x) {
  check(!x.empty(),"empty fixture");
  const auto e=std::inner_product(x.begin(),x.end(),x.begin(),0.)/x.size();
  check(e>0 && std::isfinite(e),"invalid fixture");
  return e;
}
struct Lane {
  int first=0, end=0;
  bool survivor=false, sample=false;
  Time start;
  std::unique_ptr<HushStream> stream;
  uint64_t epoch=0;
  std::vector<PCM> input;
  std::vector<Outcome> outcomes;
  std::vector<PCM> played;
};
struct Counts {
  uint64_t enhanced=0, fallback=0, missing=0;
  std::vector<double> latencies;
  void add(Outcome o, double t) {
    enhanced += o==Outcome::Enhanced;
    fallback += o==Outcome::Fallback;
    missing += o==Outcome::Missing;
    latencies.push_back(t);
  }
  void print() {
    const auto n=latencies.size();
    check(n && n==enhanced+fallback+missing,"invalid outcome count");
    auto p=latencies.begin()+(n*99+99)/100-1;
    std::nth_element(latencies.begin(),p,latencies.end());
    std::cout << "{\"frames\":" << n << ",\"enhanced\":" << enhanced
              << ",\"fallback\":" << fallback << ",\"missing\":" << missing
              << ",\"enhanced_pct\":" << enhanced*100./n << ",\"ready_p99_ms\":" << *p << "}";
  }
};
template<class M>
void catchup(const M& m) {
  if constexpr (requires {m.catchup_batches; m.catchup_gpu_batches; m.catchup_steps;}) {
    std::cout << ",\"catchup_batches\":" << m.catchup_batches
              << ",\"catchup_gpu_batches\":" << m.catchup_gpu_batches
              << ",\"catchup_steps\":" << m.catchup_steps;
  }
}

void run(const char* bundle,const Audio& a,const Audio& b,
         int base,int peak,int seconds,int busy_ms,int batch) {
  const int ticks=seconds*window, rise=ticks/3, fall=2*ticks/3;
  const int block=fall-busy_ms/int(hop_period.count());
  const auto expected=size_t(base)*ticks+size_t(peak-base)*(fall-rise);
  const auto ratio=std::sqrt(power(a)/power(b));
  HushOptions config;
  config.max_streams=peak;
  config.max_batch_size=batch;
  HushRuntime engine(bundle,config);
  check(engine.metrics().gpu_available,"Metal is unavailable");
  std::vector<Lane> lanes(peak);
  // Distribute the surviving subset over the full 10 ms cycle. Lane 0
  // survives for the entire trial. Newcomers finish and drain at the drop.
  int survivors=0;
  for (int j=0;j<peak;++j) {
    auto& l=lanes[j];
    l.survivor = survivors<base && j==survivors*peak/base;
    if (l.survivor) {
      l.sample=survivors==0 || survivors==base/2 || survivors==base-1;
      ++survivors;
    }
    l.first=l.survivor?0:rise;
    l.end=l.survivor?ticks:fall;
    const auto count=l.end-l.first;
    StreamOptions opts;
    opts.capacity=count+2;
    opts.observation_capacity=count;
    opts.late=LateAction::AlignedInput;
    opts.budget=budget;
    l.stream=engine.openStream(opts);
    l.outcomes.resize(count);
    if (l.sample) l.played.resize(count);
    l.input.resize(count);
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    const double gain=(j%2?1./ratio:ratio)*std::pow(10.,-.9);
    for (size_t i=0;i<l.input.size()*hop;++i)
      l.input[i/hop][i%hop]=float(.72*(x[(i+j*7013)%x.size()]+gain*y[(i+j*3931)%y.size()]));
  }
  check(survivors==base,"invalid survivor layout");
  Pacer pacer;
  const Time zero=Clock::now()+800ms;
  for (int j=0;j<peak;++j) {
    auto& l=lanes[j];
    l.start=zero+l.first*hop_period+std::chrono::nanoseconds(10000000LL*j/peak);
    l.stream->reset(l.start);
    l.epoch=l.stream->metrics().epoch;
  }
  check(Clock::now()<zero,"could not arm streams");
  uint64_t retries=0;
  Time pressure{}, released{};
  size_t pending_at_release=0;
  pacer.until(zero);
  const auto before=cpu_ms();
  for (int t=0;t<ticks+delay;++t) {
    pacer.until(zero+t*hop_period);
    if (busy_ms && t==block) {
      engine.set_host_load({.gpu_busy=true});
      pressure=Clock::now();
    }
    if (t==fall) {
      if (busy_ms) engine.set_host_load({});
      released=Clock::now();
      const auto m=engine.metrics();
      pending_at_release=size_t(base)*fall+size_t(peak-base)*(fall-rise)-m.cpu_steps-m.gpu_steps;
    }
    for (auto& l:lanes) {
      if (t<l.first || t>=l.end+delay) continue;
      const int i=t-l.first;
      const auto when=l.start+i*hop_period;
      pacer.until(when);
      if (t<l.end) {
        for (;;) {
          const auto code=l.stream->push({i*hop,l.input[i]});
          if (code==Push::Accepted) break;
          check(code==Push::Busy && Clock::now()<when+1s,"unaccepted input");
          ++retries;
          std::this_thread::yield();
        }
      } else if (t==l.end) {
        check(l.stream->finish()==Push::Accepted,"failed to seal stream");
      }
      if (i>=delay) {
        Packet packet;
        auto status=l.stream->read(Clock::now(),packet);
        while (status==Read::Pending && Clock::now()<when+1s) {
          std::this_thread::yield();
          status=l.stream->read(Clock::now(),packet);
        }
        const auto k=i-delay;
        check(status==Read::Ready && packet.valid==hop && packet.deadline==when &&
              packet.key==Key{l.stream->id(),l.epoch,k*hop},"delivery gap, duplicate or reorder");
        l.outcomes[k]=packet.delivery.outcome;
        if (l.sample) l.played[k]=packet.delivery.samples;
      }
    }
  }
  const Time delivered=Clock::now();
  for (auto& l:lanes) check(l.stream->wait(240s),"queue did not drain");
  const Time drained=Clock::now();
  const double cpu=cpu_ms()-before;
  const auto m=engine.metrics();
  check(m.cpu_steps+m.gpu_steps==expected+peak && m.rejected_steps==0,"step accounting");

  // Record post-drop recovery by the original *delivery* deadlines. Every
  // survivor must meet the 30 ms test for every hop in the same 1 s interval.
  std::vector<int> late(ticks+delay);
  Counts total, low, high, tail, last;
  double worst=0;
  size_t samples=0, high_water=0;
  auto model=HushModel::load(bundle);
  PlannedCPU reference_cpu(nullptr,PlannedCPU::Transform::Neon);
  for (auto& l:lanes) {
    const auto stats=l.stream->metrics();
    high_water=std::max(high_water,stats.processing.high_water);
    Packet end;
    check(!stats.trace_dropped && stats.delivered==l.input.size() &&
          l.stream->read(Clock::now(),end)==Read::End,"incomplete stream");
    std::unique_ptr<Hush> reference;
    MemoryPool pool;
    PCM y{};
    if (l.sample) {
      reference=std::make_unique<Hush>(model,reference_cpu,true);
      y=l.input.front();
      reference->process(y,reference_cpu,pool);
    }
    Result r;
    for (size_t k=0;k<l.input.size();++k) {
      check(l.stream->poll_trace(r) && r.valid==hop && !r.state_only &&
            r.key==Key{l.stream->id(),l.epoch,k*hop},"trace gap, duplicate or reorder");
      const auto release=l.start+int(k)*hop_period;
      const auto o=l.outcomes[k];
      const bool wet=o==Outcome::Enhanced;
      check(wet==(r.ready<=release+budget),"wrong deadline decision");
      const auto elapsed=ms(release,r.ready);
      const int t=l.first+int(k);
      total.add(o,elapsed);
      if (t<rise) low.add(o,elapsed);
      else if (t<fall) high.add(o,elapsed);
      else tail.add(o,elapsed);
      if (t>=ticks-window) last.add(o,elapsed);
      if (l.survivor && !wet) ++late[t+delay];
      if (reference) {
        pool.reset();
        if (k+1<l.input.size()) {
          y=l.input[k+1];
          reference->process(y,reference_cpu,pool);
        } else check(reference->finish(y,reference_cpu,pool),"oracle flush");
        for (size_t p=0;p<hop;++p) {
          const auto v=r.samples[p];
          check(std::isfinite(v) && std::isfinite(y[p]) &&
                l.played[k][p]==(wet?v:o==Outcome::Fallback?l.input[k][p]:0.f),"incorrect PCM");
          worst=std::max(worst,std::abs(double(v)-y[p]));
          ++samples;
        }
      }
    }
    check(!l.stream->poll_trace(r),"excess output");
  }
  check(total.latencies.size()==expected && worst<=5e-5,"reference tolerance or frame accounting");
  int streak=0, first=-1;
  for (int k=fall;k<ticks+delay;++k) {
    streak=late[k]?0:streak+1;
    if (streak==window) { first=k-window+1;break; }
  }
  std::cout << std::setprecision(10) << "{\"base\":" << base << ",\"peak\":" << peak
            << ",\"seconds\":" << seconds << ",\"rise_ms\":" << rise*10 << ",\"fall_ms\":" << fall*10
            << ",\"batch_limit\":" << batch << ",\"busy_ms\":" << busy_ms
            << ",\"observed_busy_ms\":" << (busy_ms?ms(pressure,released):0.)
            << ",\"release_ms\":" << ms(zero,released)
            << ",\"pending_at_release\":" << pending_at_release
            << ",\"recovery_ms\":";
  if (first<0) std::cout << "null";
  else std::cout << std::max(0.,ms(released,zero+first*hop_period));
  std::cout << ",\"window_ms\":1000,\"recovered\":" << (first<0?"false":"true")
            << ",\"drained\":true,\"out_of_order\":0,\"busy_retries\":" << retries
            << ",\"wall_ms\":" << ms(zero,drained) << ",\"drain_ms\":" << ms(delivered,drained)
            << ",\"cpu_ms\":" << cpu << ",\"cpu_ms_per_audio_s\":" << cpu/(expected*.01)
            << ",\"max_queue\":" << high_water << ",\"max_batch\":" << m.max_batch
            << ",\"gpu_batches\":" << m.gpu_batches << ",\"gpu_steps\":" << m.gpu_steps
            << ",\"cpu_batches\":" << m.cpu_batches << ",\"cpu_steps\":" << m.cpu_steps
            << ",\"gpu_takeovers\":" << m.gpu_takeovers << ",\"gpu_failures\":" << m.gpu_failures
            << ",\"oracle_samples\":" << samples << ",\"max_pcm_error\":" << worst;
  catchup(m);
  std::cout << ",\"total\":";total.print();
  std::cout << ",\"before\":";low.print();
  std::cout << ",\"peak_load\":";high.print();
  std::cout << ",\"after\":";tail.print();
  std::cout << ",\"last_second\":";last.print();
  std::cout << "}\n";
}
} // namespace

int main(int argc,char** argv) {
  try {
    check(argc>=7 && argc<=9,
          "usage: hush_recovery MODEL A B BASE PEAK SECONDS [BUSY_MS=60] [BATCH=128]");
    const auto base=number(argv[4],1,1024);
    const auto peak=number(argv[5],base,1024);
    const auto seconds=number(argv[6],6,39);
    const auto busy=argc>=8?number(argv[7],0,seconds*1000/3):60;
    check(busy%10==0,"GPU pressure must be a multiple of 10 ms");
    run(argv[1],read_wav_mono16(argv[2]),read_wav_mono16(argv[3]),base,peak,seconds,
        busy,argc>=9?number(argv[8],1,128):128);
    return 0;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
