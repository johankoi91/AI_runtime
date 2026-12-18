// One I/O owner drives independent absolute release and playout clocks.
// All model inference runs inside HushRuntime. Reference scoring is offline.
#include "voiceflow_bench.h"
#include "runtime/hush_runtime.h"
#include "../../src/hush_runtime_probe.h"
#include <mach/mach_time.h>
#include <charconv>
#include <compare>
#include <string_view>

namespace {
using US = std::chrono::microseconds;

int number(std::string_view s,int limit) {
  int n=0;
  auto r=std::from_chars(s.data(),s.data()+s.size(),n);
  check(r.ec==std::errc{} && r.ptr==s.data()+s.size() && n>0 && n<=limit,"invalid dimensions");
  return n;
}
HushOptions options(std::string_view mode,int streams) {
  HushOptions o;
  o.max_cpu_workers=1;
  o.max_streams=std::max(32,streams);
  o.max_batch_size=32;
  o.protect=true;
  o.deadline=budget;
  o.allow_gpu=mode!="disabled";
  return o;
}
struct Pacer {
  mach_timebase_info_data_t tb{};
  Pacer(){check(mach_timebase_info(&tb)==KERN_SUCCESS && tb.numer,"no Mach clock");}
  void until(Time due)const {
    for(;;){
      auto tick=mach_absolute_time();
      auto now=Clock::now();
      if(now>=due)return;
      auto ns=std::chrono::ceil<std::chrono::nanoseconds>(due-now).count();
      auto status=mach_wait_until(tick+(ns*tb.denom+tb.numer-1)/tb.numer);
      check(status==KERN_SUCCESS||status==KERN_ABORTED,"Mach clock failure");
    }
  }
};

enum class Kind { Load, Read, Push, Flush };
struct Pulse {
  int us;
  Kind kind;
  int lane,tick;
  auto operator<=>(const Pulse&) const=default;
};
struct TimedFrame {
  PCM computed{}, delivered{};
  Outcome outcome=Outcome::Missing;
  bool metal=false;
  int jitter_us=0;
  double pushed_ms=0,ready_ms=0,read_ms=0;
};
struct AsyncLane {
  Audio mix;
  std::vector<TimedFrame> frames;
  std::unique_ptr<HushStream> stream;
  Time start;
  int phase_us;
  std::uint64_t epoch=0;
  std::size_t traced=0;

  AsyncLane(const Audio& a,const Audio& b,int n,int j,int count,std::vector<Pulse>& pulses)
    :mix(n*hop),frames(n),phase_us(j*10000/count) {
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    for(size_t k=0;k<mix.size();++k)
      mix[k]=float(.72*(x[(k+j*7013)%x.size()]+ratio*y[(k+j*3931)%y.size()]));
    std::uint32_t seed=0x85ebca6bu + j;
    for(int i=0;i<n;++i){
      int at=phase_us+i*10000;
      seed=1664525u*seed+1013904223u;
      frames[i].jitter_us=int((seed>>8)%551);
      pulses.push_back({at+frames[i].jitter_us,Kind::Push,j,i});
      pulses.push_back({at+30000,Kind::Read,j,i});
    }
    pulses.push_back({phase_us+n*10000,Kind::Flush,j,n});
  }
  void collect() {
    Result r;
    while(stream->poll_trace(r)){
      check(traced<frames.size() && r.key==Key{stream->id(),epoch,traced*hop} &&
            r.valid==hop && !r.state_only,"unexpected trace frame");
      auto& f=frames[traced];
      f.computed=r.samples;
      f.ready_ms=ms(start+step*static_cast<int>(traced),r.ready);
      f.metal=r.route.path==ComputePath::Metal;
      ++traced;
    }
  }
};
double p99(std::vector<double> values) {
  check(!values.empty(),"no timing samples");
  auto at=values.begin()+(values.size()*99+99)/100-1;
  std::nth_element(values.begin(),at,values.end());
  return *at;
}
struct Phase {
  double clock_ms=0;
  HushMetrics end;
};

NSDictionary* trial(const char* bundle,const Audio& a,const Audio& b,int seconds,int count,
                    const std::string& mode){
  const int ticks=100*seconds;
  const int phases=mode=="host"?4:1;
  const auto cfg=options(mode,count);
  HushRuntime engine(bundle,cfg);
  using namespace runtime::voiceflow::detail;
  Experiment baseline=Experiment::Adaptive;
  if(mode=="cpu")baseline=Experiment::LowCPU;
  else if(mode=="latency")baseline=Experiment::LowLatency;
  else if(mode=="throughput")baseline=Experiment::HighThroughput;
  else if(mode=="power")baseline=Experiment::LowPower;
  else check(mode=="adaptive"||mode=="disabled"||mode=="host","unknown baseline");
  HushRuntimeProbe::baseline(engine,baseline);
  std::vector<Pulse> pulses;
  std::vector<AsyncLane> lanes;
  lanes.reserve(count);
  for(int i=0;i<phases;++i)pulses.push_back({i*seconds*1000000/phases,Kind::Load,0,i});
  StreamOptions opts;
  opts.budget=budget;
  opts.capacity=24;
  opts.observation_capacity=64;
  opts.late=LateAction::AlignedInput;
  for(int j=0;j<count;++j){
    auto& l=lanes.emplace_back(a,b,ticks,j,count,pulses);
    l.stream=engine.openStream(opts);
  }
  std::sort(pulses.begin(),pulses.end());
  Pacer pacer;
  const auto zero=Clock::now()+100ms;
  for(auto& l:lanes){
    l.start=zero+US(l.phase_us);
    l.stream->reset(l.start);
    l.epoch=l.stream->metrics().epoch;
  }
  std::array<Phase,4> phase{};
  const HostLoad hints[]={{},{true,false,false},{false,true,false},{false,false,true}};
  const char* labels[]={"idle","cpu_busy","gpu_busy","memory_busy"};
  int current=-1,busy=0;
  check(Clock::now()<zero,"start window exhausted");
  pacer.until(zero);
  const double start_unix=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  const auto before=usage();
  for(auto e:pulses){
    auto due=zero+US(e.us);
    pacer.until(due);
    if(e.kind==Kind::Load){
      if(current>=0)phase[current].end=engine.metrics();
      current=e.tick;
      engine.set_host_load(hints[current]);
      phase[current].clock_ms=ms(zero,Clock::now());
      continue;
    }
    auto& l=lanes[e.lane];
    auto release=l.start+e.tick*step;
    if(e.kind==Kind::Read){
      Packet p;
      auto status=l.stream->read(Clock::now(),p);
      while(status==Read::Pending && Clock::now()<due+step){
        std::this_thread::yield();
        status=l.stream->read(Clock::now(),p);
      }
      auto& f=l.frames[e.tick];
      f.read_ms=ms(release,Clock::now());
      check(status==Read::Ready && p.valid==hop && p.deadline==release+budget &&
            p.key==Key{l.stream->id(),l.epoch,e.tick*hop},"missing, reordered or stale packet");
      f.outcome=p.delivery.outcome;
      f.delivered=p.delivery.samples;
      l.collect();
    }else{
      for(;;){
        const auto off=e.tick*hop;
        const auto result=e.kind==Kind::Flush?l.stream->finish():
          l.stream->push({off,{l.mix.data()+off,hop}});
        if(result==Push::Accepted)break;
        check(result==Push::Busy && Clock::now()<due+step,"queue full or rejected frame");
        ++busy;
        std::this_thread::yield();
      }
      if(e.kind==Kind::Push)l.frames[e.tick].pushed_ms=ms(release,Clock::now());
    }
  }
  for(auto& l:lanes){
    check(l.stream->wait(30s),"stream drain timed out");
    l.collect();
    Packet p;
    check(l.stream->read(Clock::now(),p)==Read::End && l.traced==l.frames.size(),"unfinished stream");
  }
  const auto after=usage();
  const double end_unix=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  const double wall=ms(zero,Clock::now());
  const auto m=engine.metrics();
  phase[current].end=m;
  const auto total_steps=std::uint64_t(ticks+1)*count;
  check(m.cpu_steps+m.gpu_steps==total_steps && m.max_batch<=cfg.max_batch_size,"model step count");
  if(!cfg.allow_gpu)check(!m.gpu_steps,"GPU disabled but used");
  NSMutableArray* stages=[NSMutableArray array];
  HushMetrics prev{};
  for(int i=0;i<phases;++i){
    const auto& p=phase[i].end;
    [stages addObject:@{@"hint":@(labels[i]),@"start_ms":@(phase[i].clock_ms),
      @"cpu_steps":@(p.cpu_steps-prev.cpu_steps),@"gpu_steps":@(p.gpu_steps-prev.gpu_steps),
      @"cpu_batches":@(p.cpu_batches-prev.cpu_batches),@"gpu_batches":@(p.gpu_batches-prev.gpu_batches)}];
    prev=p;
  }

  // Compare every prediction, including late work, with the independent CPU
  // graph. Check each actual playout against enhanced, aligned dry or silence.
  auto model=HushModel::load(bundle);
  CPUBackend cpu;
  MemoryPool pool;
  NSMutableArray* records=[NSMutableArray array];
  std::vector<double> ready,read,push;
  int enhanced=0,fallback=0,missing=0,longest=0;
  double max_error=0,worst_p99=0,min_rate=100;
  for(auto& l:lanes){
    @autoreleasepool{
      Hush oracle(model,cpu,true);
      int wet=0,dry=0,lost=0,streak=0,peak=0;
      double difference=0;
      NSMutableArray* trace=[NSMutableArray arrayWithCapacity:ticks];
      std::vector<double> stream_ready;
      for(int i=0;i<=ticks;++i){
        PCM y{};pool.reset();
        if(i<ticks){
          std::copy_n(l.mix.data()+i*hop,hop,y.begin());
          oracle.process(y,cpu,pool);
        }else check(oracle.finish(y,cpu,pool),"missing reference tail");
        if(!i)continue;
        const auto& f=l.frames[i-1];
        const bool ok=f.outcome==Outcome::Enhanced, raw=f.outcome==Outcome::Fallback;
        check(!ok || f.ready_ms<=30.000001,"delivered late output");
        for(size_t k=0;k<hop;++k){
          check(std::isfinite(f.computed[k]) && std::isfinite(y[k]),"nonfinite PCM");
          difference=std::max(difference,std::abs(double(f.computed[k])-y[k]));
          float expected=ok?f.computed[k]:raw?l.mix[(i-1)*hop+k]:0.f;
          check(f.delivered[k]==expected,"misaligned playout");
        }
        wet+=ok;dry+=raw;lost+=!ok&&!raw;
        streak=ok?0:streak+1;peak=std::max(peak,streak);
        ready.push_back(f.ready_ms);stream_ready.push_back(f.ready_ms);
        read.push_back(f.read_ms);push.push_back(f.pushed_ms);
        [trace addObject:@[@(f.jitter_us),@(f.pushed_ms),@(f.ready_ms),@(f.read_ms),
          @(f.metal),ok?@"enhanced":raw?@"fallback":@"missing"]];
      }
      const auto sm=l.stream->metrics();
      check(sm.delivered==l.frames.size() && !sm.trace_dropped && sm.enhanced==size_t(wet)
            && sm.fallback==size_t(dry) && sm.missing==size_t(lost),"delivery counters");
      double percentile=p99(stream_ready);
      double rate=100.*wet/ticks;
      worst_p99=std::max(worst_p99,percentile);min_rate=std::min(min_rate,rate);
      max_error=std::max(max_error,difference);
      enhanced+=wet;fallback+=dry;missing+=lost;longest=std::max(longest,peak);
      [records addObject:@{@"stream":@(l.stream->id()),@"phase_us":@(l.phase_us),
        @"epoch":@(l.epoch),@"input_sha256":digest(l.mix),@"ready_p99_ms":@(percentile),
        @"enhanced":@(wet),@"fallback":@(dry),@"missing":@(lost),@"longest_unenhanced":@(peak),
        @"max_abs_error":@(difference),@"trace":trace}];
    }
  }
  const auto user=after.user-before.user,system=after.system-before.system;
  return @{@"device":sysinfo("machdep.cpu.brand_string"),@"os":sysinfo("kern.osproductversion"),
    @"start_unix":@(start_unix),@"end_unix":@(end_unix),
    @"mode":@"asynchronous",@"policy":@(mode.c_str()),@"seconds":@(seconds),@"streams":@(count),
    @"cpu_workers":@(cfg.max_cpu_workers),@"batch_limit":@(cfg.max_batch_size),
    @"max_wait_us":@(cfg.max_batch_wait.count()),@"guard_us":@(cfg.deadline_guard.count()),
    @"clock":@"mach_wait_until",@"hop_ms":@10,@"deadline_ms":@30,@"warmup_steps":@0,
    @"frames":@(count*ticks),@"enhanced":@(enhanced),@"fallback":@(fallback),@"missing":@(missing),
    @"enhanced_pct":@(100.*enhanced/(count*ticks)),@"min_stream_enhanced_pct":@(min_rate),
    @"longest_unenhanced":@(longest),@"max_abs_error":@(max_error),@"accuracy_pass":@(max_error<=tolerance),
    @"ready_p99_ms":@(p99(ready)),@"max_stream_p99_ms":@(worst_p99),
    @"read_p99_ms":@(p99(read)),@"push_offset_p99_ms":@(p99(push)),@"busy_retries":@(busy),
    @"user_ms":@(user),@"system_ms":@(system),@"wall_ms":@(wall),
    @"cpu_ms_per_audio_s":@((user+system)/(seconds*count)),@"average_cpu_cores":@((user+system)/wall),
    @"cpu_batches":@(m.cpu_batches),@"gpu_batches":@(m.gpu_batches),@"cpu_steps":@(m.cpu_steps),
    @"gpu_steps":@(m.gpu_steps),@"max_batch":@(m.max_batch),@"deadline_dispatches":@(m.deadline_dispatches),
    @"gpu_failures":@(m.gpu_failures),@"gpu_available":@(m.gpu_available),@"gpu_status":@(m.gpu_status.c_str()),
    @"host_hints":stages,@"input_sha256":@[digest(a),digest(b)],
    @"trace_columns":@[@"jitter_us",@"push_ms",@"ready_ms",@"read_ms",@"metal",@"outcome"],
    @"lanes":records};
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool{
    try{
      check(argc==7,"usage: asynchronous MODEL A B seconds streams adaptive|latency|cpu|power|throughput|host|disabled");
      int seconds=number(argv[4],300),count=number(argv[5],512);
      check(seconds*count<=3000,"excessive trace size");
      auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
      check(!a.empty()&&!b.empty()&&energy(a)>0&&energy(b)>0,"missing source audio");
      auto* data=trial(argv[1],a,b,seconds,count,argv[6]);
      auto* bytes=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(bytes!=nil,"cannot encode results");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
      check(std::cout.good(),"cannot write report");
      return [data[@"accuracy_pass"] boolValue]?0:2;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
  }
}
