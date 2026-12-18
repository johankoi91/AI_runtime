// One runtime, independent call lifetimes, changing load and one injected fault.
// The timed interval covers stream admission, all I/O, inference and retirement.
// Reference inference and JSON construction run only after the final drain.
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/hush_runtime.h"
#include "hush_runtime_probe.h"
#include <mach/mach_time.h>
#include <charconv>
#include <compare>
#include <string_view>

namespace {
using Probe = runtime::voiceflow::detail::HushRuntimeProbe;
using US = std::chrono::microseconds;
struct Stage { const char* name; int streams; HostLoad load{}; };
#ifdef VOICEFLOW_COMPARE_GRAPH
constexpr Stage schedule[] = {
  {"single",1,{}},{"ramp8",8,{}},{"ramp32",32,{}},{"peak64",64,{}},
  {"drop32",32,{}},{"drop8",8,{}},{"single_tail",1,{}}
};
#else
constexpr Stage schedule[] = {
  {"single",1}, {"ramp8",8}, {"ramp32",32}, {"peak64",64},
  {"gpu_busy",64,{false,true,false}}, {"cpu_busy",64,{true,false,false}},
  {"memory_busy",64,{false,false,true}}, {"fault",64}, {"recovery",64},
  {"drop8",8}, {"single_tail",1}
};
#endif
constexpr int stages=std::size(schedule), max_lanes=64;
constexpr int fault_stage=stages==11?7:-1;

struct Pacer {
  mach_timebase_info_data_t tb{};
  Pacer() { check(mach_timebase_info(&tb)==KERN_SUCCESS && tb.numer,"no Mach clock"); }
  void until(Time due) const {
    for(;;){
      auto t=mach_absolute_time();
      auto now=Clock::now();
      if(now>=due)return;
      auto ns=std::chrono::ceil<std::chrono::nanoseconds>(due-now).count();
      auto status=mach_wait_until(t+(ns*tb.denom+tb.numer-1)/tb.numer);
      check(status==KERN_SUCCESS||status==KERN_ABORTED,"Mach clock failure");
    }
  }
};
enum class Kind { Boundary, Read, Push, Flush, Retire };
struct Pulse {
  int us;
  Kind kind;
  int lane, tick;
  auto operator<=>(const Pulse&) const=default;
};
struct Frame {
  PCM computed{}, delivered{};
  Outcome outcome=Outcome::Missing;
  int jitter=0;
  double pushed=0, ready=0, read=0, error=0;
  RouteResult route{};
};

struct Call {
  int first, end, phase=0;
  std::vector<Frame> frames;
  Audio mix;
  std::unique_ptr<HushStream> handle;
  std::uint64_t id=0, epoch=0;
  std::size_t traced=0;
  Time start;
  RouteResult warm{};

  Call(int j,int ticks,const Audio& a,const Audio& b,std::vector<Pulse>& events,bool fixed=false)
    :first(fixed?0:j==0?0:j<8?1:j<32?2:3),end(fixed?1:stages==7?stages-first:(j==0?11:j<8?10:9)),
     frames((end-first)*ticks),mix(frames.size()*hop){
    // Bit reversal spreads each of the 1/8/32/64 subsets over a whole hop.
    for(int k=0;k<6;++k) phase=2*phase+((j>>k)&1);
    phase=phase*10000/max_lanes;
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    for(size_t k=0;k<mix.size();++k)
      mix[k]=float(.72*(x[(k+j*7013)%x.size()]+ratio*y[(k+j*3931)%y.size()]));
    std::uint32_t seed=0x85ebca6bu+j;
    for(int i=0;i<int(frames.size());++i){
      int at=(first*ticks+i)*10000+phase;
      seed=1664525u*seed+1013904223u;
      frames[i].jitter=int((seed>>8)%551);
      events.push_back({at+frames[i].jitter,Kind::Push,j,i});
      events.push_back({at+30000,Kind::Read,j,i});
    }
    int stop=end*ticks*10000+phase;
    events.push_back({stop,Kind::Flush,j,int(frames.size())});
    events.push_back({stop+30000,Kind::Retire,j,0});
  }

  void open(HushRuntime& engine,Time zero,int ticks){
    StreamOptions opts;
    start=zero+step*(first*ticks)+US(phase);
#ifdef VOICEFLOW_COMPARE_GRAPH
    // Equal bounded backlog on all engines. Continue scoring late predictions.
    // A long fixed-load replay must retain late predictions until scored.
    opts.capacity=std::max(512,ticks+2);
#endif
    opts.first_release=start;
    opts.late=LateAction::AlignedInput;
    handle=engine.openStream(opts);
    id=handle->id();epoch=handle->metrics().epoch;
  }

  void collect(){
    Result r;
    while(handle->poll_trace(r)){
      check(traced<frames.size() && r.key==Key{id,epoch,traced*hop} &&
            r.valid==hop && !r.state_only,"reordered or stale trace");
      auto& f=frames[traced];
      f.computed=r.samples;
      f.ready=ms(start+step*int(traced),r.ready);
      f.route=r.route;
      ++traced;
    }
  }

  void retire(bool final){
    if(!handle)return;
    if(!handle->wait(final?120s:0s)){
      check(!final,"worker drain timeout");
      return;
    }
    collect();
    Packet packet;
    if(handle->read(Clock::now(),packet)!=Read::End || traced!=frames.size()){
      check(!final,"incomplete stream");
      return;
    }
    auto m=handle->metrics();
    check(m.submitted_samples==mix.size() && m.delivered==frames.size() &&
          !m.trace_dropped && m.epoch==epoch,"stream accounting failed");
    warm=Probe::first_step(*handle);
    handle.reset();
  }
};
struct Boundary {
  Usage cpu;
  HushMetrics engine;
  double offset, unix_s;
};
Boundary snapshot(Time zero,HushRuntime& rt){
  auto m=rt.metrics();
  auto t=Clock::now();
  auto wall=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch());
  return {usage(),m,ms(zero,t),wall.count()};
}

double p99(std::vector<double>& v) {
  check(!v.empty(),"missing timings");
  auto pos=v.begin()+(v.size()*99+99)/100-1;
  std::nth_element(v.begin(),pos,v.end());
  return *pos;
}
struct Aggregate {
  int enhanced=0, fallback=0, missing=0, longest=0;
  double worst_p99=0, min_rate=100, max_error=0;
  std::vector<double> ready, read;
  void add(const Call& c,int begin,int finish){
    std::vector<double> times;
    int run=0,wet=0;
    for(int i=begin;i<finish;++i){
      const auto& f=c.frames[i];
      enhanced+=f.outcome==Outcome::Enhanced;
      fallback+=f.outcome==Outcome::Fallback;
      missing+=f.outcome==Outcome::Missing;
      wet+=f.outcome==Outcome::Enhanced;
      run=f.outcome==Outcome::Enhanced?0:run+1;
      longest=std::max(longest,run);
      ready.push_back(f.ready);read.push_back(f.read);times.push_back(f.ready);
      max_error=std::max(max_error,f.error);
    }
    worst_p99=std::max(worst_p99,p99(times));
    min_rate=std::min(min_rate,100.*wet/(finish-begin));
  }

  NSMutableDictionary* summary(){
    return [@{@"frames":@(ready.size()),@"enhanced":@(enhanced),@"fallback":@(fallback),
      @"missing":@(missing),@"longest_unenhanced":@(longest),@"max_abs_error":@(max_error),
      @"enhanced_pct":@(100.*enhanced/ready.size()),@"min_stream_enhanced_pct":@(min_rate),
      @"ready_p99_ms":@(p99(ready)),@"read_p99_ms":@(p99(read)),
      @"max_stream_p99_ms":@(worst_p99)} mutableCopy];
  }
  NSMutableDictionary* interval(const Boundary& a,const Boundary& b,bool injected){
    auto* row=summary();
    const auto& x=a.engine;
    const auto& y=b.engine;
    double wall=b.offset-a.offset,user=b.cpu.user-a.cpu.user,system=b.cpu.system-a.cpu.system;
    check(wall>0,"empty window");
    [row addEntriesFromDictionary:@{@"start_ms":@(a.offset),@"end_ms":@(b.offset),
      @"start_unix":@(a.unix_s),@"end_unix":@(b.unix_s),@"wall_ms":@(wall),
      @"user_ms":@(user),@"system_ms":@(system),@"average_cpu_cores":@((user+system)/wall),
      @"cpu_ms_per_audio_s":@((user+system)/(ready.size()*.01)),
      @"throughput_fps":@(ready.size()*1000./wall),@"goodput_fps":@(enhanced*1000./wall),
      @"cpu_steps":@(y.cpu_steps-x.cpu_steps),@"gpu_steps":@(y.gpu_steps-x.gpu_steps),
      @"cpu_batches":@(y.cpu_batches-x.cpu_batches),@"gpu_batches":@(y.gpu_batches-x.gpu_batches),
      @"gpu_failures":@(y.gpu_failures-x.gpu_failures),@"gpu_takeovers":@(y.gpu_takeovers-x.gpu_takeovers),
      @"gpu_recoveries":@(y.gpu_recoveries-x.gpu_recoveries),@"fault_injected":@(injected),
      @"rejected_steps":@(y.rejected_steps-x.rejected_steps),
      @"deadline_dispatches":@(y.deadline_dispatches-x.deadline_dispatches),
      @"gpu_available":@(y.gpu_available),@"gpu_status":@(y.gpu_status.c_str())}];
    return row;
  }
};

id remaining(const RouteResult& r){return r.remaining_us?(id)@(*r.remaining_us):(id)NSNull.null;}
NSString* reason(const RouteResult& r){return r.reason?@(r.reason):@"";}
NSDictionary* score(Call& c,const HushModel& model,PlannedCPU& cpu){
  Hush oracle(model,cpu,true);
  MemoryPool pool;
  NSMutableArray* trace=[NSMutableArray arrayWithCapacity:c.frames.size()];
  for(int i=0;i<=int(c.frames.size());++i){
    PCM y{};
    pool.reset();
    if(i<int(c.frames.size())){
      std::copy_n(c.mix.data()+i*hop,hop,y.begin());
      oracle.process(y,cpu,pool);
    }else check(oracle.finish(y,cpu,pool),"missing reference tail");
    if(!i)continue;
    auto& f=c.frames[i-1];
    bool wet=f.outcome==Outcome::Enhanced,raw=f.outcome==Outcome::Fallback;
    check(!wet||f.ready<=30.000001,"late result delivered");
    for(size_t k=0;k<hop;++k){
      check(std::isfinite(f.computed[k])&&std::isfinite(y[k]),"non-finite audio");
      f.error=std::max(f.error,std::abs(double(f.computed[k])-y[k]));
      float expected=wet?f.computed[k]:raw?c.mix[(i-1)*hop+k]:0.f;
      check(f.delivered[k]==expected,"playout PCM mismatch");
    }
    const auto& r=f.route;
    [trace addObject:@[@(f.jitter),@(f.pushed),@(f.ready),@(f.read),@(r.path==ComputePath::Metal),
        wet?@"enhanced":raw?@"fallback":@"missing",@(hop),@(f.error),@(r.batch_id),@(r.batch_size),
        @(r.decision_us),@(r.wait_us),@(r.execution_us),remaining(r),reason(r)]];
  }
  Aggregate lane;
  lane.add(c,0,int(c.frames.size()));
  auto* d=lane.summary();
  const auto& r=c.warm;
  [d addEntriesFromDictionary:@{@"stream":@(c.id),@"epoch":@(c.epoch),@"phase_us":@(c.phase),
    @"start_stage":@(c.first),@"end_stage":@(c.end),@"input_sha256":digest(c.mix),@"trace":trace,
    @"first_step":@{@"batch_id":@(r.batch_id),@"batch_size":@(r.batch_size),
       @"metal":@(r.path==ComputePath::Metal),@"reason":reason(r),@"decision_us":@(r.decision_us),
       @"wait_us":@(r.wait_us),@"execution_us":@(r.execution_us),@"remaining_us":remaining(r)}}];
  return d;
}

NSDictionary* trial(const char* bundle,const Audio& a,const Audio& b,int stage_ms,bool cpu_only,int fixed_streams=0){
  const int periods=fixed_streams?1:stages;
  HushOptions cfg;
  if(cpu_only)cfg.allow_gpu=false;
  HushRuntime engine(bundle,cfg);
  const int ticks=stage_ms/10;
  std::vector<Call> calls;
  calls.reserve(max_lanes);
  std::vector<Pulse> events;
  for(int j=0;j<(fixed_streams?fixed_streams:max_lanes);++j)calls.emplace_back(j,ticks,a,b,events,fixed_streams!=0);
  for(int i=0;i<periods;++i)events.push_back({i*stage_ms*1000,Kind::Boundary,0,i});
  std::sort(events.begin(),events.end());
  std::array<Boundary,stages+1> marks;
  int retries=0;
  Pacer pacer;
  const bool preopen=fixed_streams && std::getenv("VOICEFLOW_COMPARE_PREOPEN")!=nullptr;
  const auto zero=Clock::now()+(preopen?500ms:50ms);
  if(preopen){
    for(auto& c:calls)c.open(engine,zero,ticks);
    check(Clock::now()<zero,"stream admission missed scheduled start");
  }
  for(const auto& ev:events){
    auto due=zero+US(ev.us);
    pacer.until(due);
    if(ev.kind==Kind::Boundary){
      const auto stage=ev.tick;
      marks[stage]=snapshot(zero,engine);
      engine.set_host_load(schedule[stage].load);
      if(!cpu_only && stage==fault_stage) Probe::fail_next_gpu(engine);
      for(auto& c:calls)if(!preopen && c.first==stage)c.open(engine,zero,ticks);
      std::cerr<<schedule[stage].name<<" open_ms="<<ms(due,Clock::now())<<std::endl;
      continue;
    }
    auto& c=calls[ev.lane];
    if(ev.kind==Kind::Retire){c.retire(false);continue;}
    auto release=c.start+ev.tick*step;
    if(ev.kind==Kind::Read){
      Packet packet;
      // Opening a large fixed set can itself exceed one hop. Count all
      // lateness against the original deadline, including pre-admission lag.
      const auto retry_until=fixed_streams?Clock::now()+1s:due+step;
      auto status=c.handle->read(Clock::now(),packet);
      while(status==Read::Pending && Clock::now()<retry_until) {
        std::this_thread::yield();
        status=c.handle->read(Clock::now(),packet);
      }
      auto& f=c.frames[ev.tick];
      f.read=ms(release,Clock::now());
      check(status==Read::Ready && packet.valid==hop && packet.deadline==release+budget &&
            packet.key==Key{c.id,c.epoch,ev.tick*hop},"unexpected audio packet");
      f.outcome=packet.delivery.outcome;
      f.delivered=packet.delivery.samples;
      c.collect();
    }else{
      auto offset=ev.tick*hop;
      const auto retry_until=fixed_streams?Clock::now()+1s:due+step;
      for(;;){
        auto result=ev.kind==Kind::Flush?c.handle->finish():
                    c.handle->push({offset,{c.mix.data()+offset,hop}});
        if(result==Push::Accepted)break;
        if(result!=Push::Busy||Clock::now()>retry_until){
          std::cerr<<"lane="<<ev.lane<<" tick="<<ev.tick<<" push="<<int(result)
                   <<" delay_ms="<<ms(due,Clock::now())<<std::endl;
          throw std::runtime_error("frame rejected");
        }
        ++retries;
        std::this_thread::yield();
      }
      if(ev.kind==Kind::Push)c.frames[ev.tick].pushed=ms(release,Clock::now());
    }
  }
  for(auto& c:calls)c.retire(true);
  marks[periods]=snapshot(zero,engine);
  const auto& stats=marks[periods].engine;
  check(stats.streams==0 && stats.max_batch<=cfg.max_batch_size,"resource accounting");

  // Score all streams and all their late results against an independent
  // planned CPU path only after measurement, without reusing device history.
  const auto model=HushModel::load(bundle);
  PlannedCPU cpu(nullptr,PlannedCPU::Transform::Neon);
  NSMutableArray* records=[NSMutableArray arrayWithCapacity:calls.size()];
  NSMutableArray* windows=[NSMutableArray arrayWithCapacity:stages];
  Aggregate total;
  std::array<Aggregate,stages> by_stage;
  for(auto& c:calls){
    @autoreleasepool{
      [records addObject:score(c,model,cpu)];
      total.add(c,0,int(c.frames.size()));
      for(int i=c.first;i<c.end;++i)by_stage[i].add(c,(i-c.first)*ticks,(i-c.first+1)*ticks);
    }
  }
  for(int i=0;i<periods;++i){
    auto* window=by_stage[i].interval(marks[i],marks[i+1],!cpu_only&&i==fault_stage);
    window[@"name"]=fixed_streams?@"fixed":@(schedule[i].name);
    window[@"streams"]=@(fixed_streams?fixed_streams:schedule[i].streams);
    [windows addObject:window];
  }
  check(stats.cpu_steps+stats.gpu_steps==total.ready.size()+calls.size(),"unaccounted model step");
  if(cpu_only)check(!stats.gpu_steps && !stats.gpu_failures,"disabled GPU used");
  auto* d=total.interval(marks[0],marks[periods],!cpu_only && fault_stage>=0);
  if(fixed_streams){
    d[@"preopen"]=@(preopen);
    d[@"resident_batches"]=@(stats.residency_batches[4]);
    d[@"tensor_gru_batches"]=@(stats.tensor_gru_batches);
    d[@"tensor_full_batches"]=@(stats.tensor_full_batches);
    d[@"shader_batches"]=@(stats.shader_batches);
    d[@"capacity"]=@(std::max(512,ticks+2));
  }
  [d addEntriesFromDictionary:@{@"device":sysinfo("machdep.cpu.brand_string"),
    @"os":sysinfo("kern.osproductversion"),@"mode":(fixed_streams?@"fixed":@"continuous"),@"cpu_only":@(cpu_only),
    @"stage_ms":@(stage_ms),@"deadline_ms":@30,@"hop_ms":@10,@"cpu_workers":@(cfg.max_cpu_workers),
    @"batch_limit":@(cfg.max_batch_size),@"max_batch":@(stats.max_batch),
    @"max_wait_us":@(cfg.max_batch_wait.count()),@"guard_us":@(cfg.deadline_guard.count()),
    @"input_sha256":@[digest(a),digest(b)],@"busy_retries":@(retries),
    @"accuracy_pass":@(total.max_error<=tolerance),@"stages":windows,@"lanes":records,
    @"trace_columns":@[@"jitter_us",@"push_ms",@"ready_ms",@"read_ms",@"metal",@"outcome",
       @"valid",@"max_abs_error",@"batch_id",@"batch_size",@"decision_us",@"wait_us",
       @"execution_us",@"remaining_us",@"reason"]}];
  return d;
}
} // namespace

#ifndef VOICEFLOW_COMPARE_GRAPH
int main(int argc,char** argv){
  @autoreleasepool{
    try{
      check(argc>=4 && argc<=6,"usage: continuous MODEL A B [stage_ms] [--cpu-only]");
      bool cpu_only=std::string_view(argv[argc-1])=="--cpu-only";
      int stage_ms=2000;
      if(argc-int(cpu_only)==5){
        std::string_view arg=argv[4];
        auto r=std::from_chars(arg.data(),arg.data()+arg.size(),stage_ms);
        check(r.ec==std::errc{} && r.ptr==arg.data()+arg.size() && stage_ms>=500 &&
              stage_ms<=5000 && stage_ms%10==0,"expected 500..5000 ms, multiple of 10");
      }else check(argc-int(cpu_only)==4,"unexpected option");
      auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
      check(a.size()>=hop && b.size()>=hop && energy(a)>0 && energy(b)>0,"missing audio");
      auto* data=trial(argv[1],a,b,stage_ms,cpu_only);
      auto* encoded=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(encoded!=nil,"cannot serialize results");
      std::cout.write(static_cast<const char*>(encoded.bytes),encoded.length)<<'\n';
      check(std::cout.good(),"cannot write output");
      return [data[@"accuracy_pass"] boolValue]?0:2;
    }catch(const std::exception& e){std::cerr<<"continuous: "<<e.what()<<std::endl;return 1;}
  }
}

#endif
