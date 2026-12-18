// Paired command for a production build. Alternate whole runs with and without
// --shader. No test-only Metal dispatch macros are used in either executable.
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/hush_runtime.h"
#include "hush_runtime_probe.h"

#include <mach/mach_time.h>
#include <charconv>
#include <map>
#include <string_view>

namespace {
using Probe = runtime::voiceflow::detail::HushRuntimeProbe;
constexpr int widths[]={1,8,15,24,28,31,32,33,48,63,64,65,96,128,33,32,8,1};
constexpr int stages=std::size(widths), maximum=128;
constexpr int delay=budget/step;
static_assert(step==hop_period && delay*step==budget);

struct Pacer {
  mach_timebase_info_data_t tb{};
  Pacer(){check(mach_timebase_info(&tb)==KERN_SUCCESS && tb.numer,"no timing source");}
  void until(Time due)const{
    for(;;){
      const auto tick=mach_absolute_time();
      const auto now=Clock::now();
      if(now>=due)return;
      const auto ns=std::chrono::ceil<std::chrono::nanoseconds>(due-now).count();
      const auto status=mach_wait_until(tick+(ns*tb.denom+tb.numer-1)/tb.numer);
      check(status==KERN_SUCCESS||status==KERN_ABORTED,"Mach timer error");
    }
  }
};
struct Hop {
  PCM computed{},delivered{};
  Outcome outcome=Outcome::Missing;
  RouteResult route{};
  double pushed=0,ready=0,read=0,error=0;
};
struct Lane {
  const int index;
  int first=0,end=stages;
  std::unique_ptr<HushStream> handle;
  Audio mix;
  std::vector<Hop> frames;
  uint64_t epoch=0;
  Time start;
  size_t traced=0;

  Lane(int j,int ticks,const Audio& a,const Audio& b,HushRuntime& runtime):index(j){
    while(widths[first]<=j)++first;
    while(widths[end-1]<=j)--end;
    first*=ticks;end*=ticks;
    frames.resize(end-first);
    mix.resize(frames.size()*hop);
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    const double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    for(std::size_t k=0;k<mix.size();++k)
      mix[k]=float(.72*(x[(k+j*7013)%x.size()]+ratio*y[(k+j*3931)%y.size()]));
    StreamOptions opts;
    opts.late=LateAction::AlignedInput;
    opts.observation_capacity=64;
    handle=runtime.openStream(opts);
  }
  void arm(Time zero){
    start=zero+first*step;
    handle->reset(start);
    epoch=handle->metrics().epoch;
  }
  void push(int i,int& retries){
    const auto t=i-first;
    const auto offset=t*hop;
    for(;;){
      const auto status=handle->push({offset,{mix.data()+offset,hop}});
      if(status==Push::Accepted)break;
      check(status==Push::Busy && Clock::now()<start+(t+1)*step,"frame rejected");
      ++retries;std::this_thread::yield();
    }
    frames[t].pushed=ms(start+t*step,Clock::now());
  }
  void collect(){
    Result r;
    while(handle->poll_trace(r)){
      check(traced<frames.size() && r.key==Key{handle->id(),epoch,traced*hop} &&
            !r.state_only && r.valid==hop,"trace gap or stale output");
      auto& f=frames[traced];
      f.computed=r.samples;f.route=r.route;
      f.ready=ms(start+int(traced)*step,r.ready);++traced;
    }
  }
  void read(int i){
    const auto t=i-first;
    auto release=start+t*step;
    Packet p;
    auto status=handle->read(Clock::now(),p);
    while(status==Read::Pending && Clock::now()<release+budget+step){
      std::this_thread::yield();
      status=handle->read(Clock::now(),p);
    }
    check(status==Read::Ready && p.deadline==release+budget && p.valid==hop &&
          p.key==Key{handle->id(),epoch,t*hop},"playout gap or misalignment");
    auto& f=frames[t];
    f.read=ms(release,Clock::now());
    f.outcome=p.delivery.outcome;f.delivered=p.delivery.samples;
    collect();
  }
};
double p99(std::vector<double>& v){
  check(!v.empty(),"empty population");
  auto at=v.begin()+(v.size()*99+99)/100-1;
  std::nth_element(v.begin(),at,v.end());
  return *at;
}
struct Timing {
  HushMetrics m;
  Usage usage;
  double ms,unix_s;
};
Timing mark(Time zero,HushRuntime& rt){
  auto m=rt.metrics();
  const auto t=Clock::now();
  return {m,usage(),ms(zero,t),std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count()};
}
struct BatchTiming {
  const char* name=nullptr;
  size_t width=0,count=0;
  double gpu=0,wall=0,decision=0;
};
using Batches=std::map<uint64_t,BatchTiming>;
void observe(Batches& batches,const RouteResult& r,uint64_t& last){
  check(r.batch_id>last && r.batch_size>=1 && r.batch_size<=maximum &&
        std::isfinite(r.gpu_us) && r.gpu_us>=0,"invalid batch");
  last=r.batch_id;
  const bool metal=r.path==ComputePath::Metal;
  std::string_view plan=metal?r.gpu_plan:"cpu";
  check(!metal||plan=="shader"||plan=="tensor_gru"||plan=="tensor_full","unknown Metal plan");
  auto& b=batches[last];
  if(!b.width)b={metal?r.gpu_plan:"cpu",r.batch_size,0,r.gpu_us,r.execution_us,r.decision_us};
  check(plan==b.name && b.width==r.batch_size && b.gpu==r.gpu_us &&
        b.wall==r.execution_us && b.decision==r.decision_us,"inconsistent batch");
  ++b.count;
}
struct Totals {
  int wet=0,dry=0,lost=0,longest=0;
  double max_error=0,worst=0,lowest=100;
  std::vector<double> ready,reads;
  void add(const Lane& lane,int begin,int end){
    int hits=0,streak=0;
    std::vector<double> per_lane;
    for(int t=begin;t<end;++t){
      const auto& f=lane.frames[t];
      hits+=f.outcome==Outcome::Enhanced;
      dry+=f.outcome==Outcome::Fallback;
      lost+=f.outcome==Outcome::Missing;
      streak=f.outcome==Outcome::Enhanced?0:streak+1;
      longest=std::max(longest,streak);
      ready.push_back(f.ready);reads.push_back(f.read);per_lane.push_back(f.ready);
      max_error=std::max(max_error,f.error);
    }
    wet+=hits;
    lowest=std::min(lowest,100.*hits/(end-begin));
    worst=std::max(worst,p99(per_lane));
  }
  NSMutableDictionary* summary(){
    return [@{@"frames":@(ready.size()),@"enhanced":@(wet),@"fallback":@(dry),
      @"missing":@(lost),@"enhanced_pct":@(100.*wet/ready.size()),
      @"min_stream_enhanced_pct":@(lowest),@"ready_p99_ms":@(p99(ready)),@"read_p99_ms":@(p99(reads)),
      @"max_stream_p99_ms":@(worst),@"max_abs_error":@(max_error),
      @"longest_unenhanced":@(longest)} mutableCopy];
  }
  // By design, audio counts use the release window. Plan counts use the
  // actual completion window and include start-up and final flush calls.
  NSMutableDictionary* interval(const Timing& a,const Timing& b,const Batches& batches){
    auto* row=summary();
    const auto& x=a.m;const auto& y=b.m;
    const double wall=b.ms-a.ms,user=b.usage.user-a.usage.user,sys=b.usage.system-a.usage.system;
    const auto begin=x.cpu_batches+x.gpu_batches,end=y.cpu_batches+y.gpu_batches;
    check(wall>0 && end>=begin,"invalid time window");
    double gpu=0,gpu_wall=0;
    int maximum_batch=0;
    std::map<std::string_view,uint64_t> plans,steps;
    for(auto i=begin+1;i<=end;++i){
      auto& r=batches.at(i);
      ++plans[r.name];steps[r.name]+=r.width;
      maximum_batch=std::max(maximum_batch,int(r.width));
      gpu+=r.gpu;
      if(std::string_view(r.name)!="cpu")gpu_wall+=r.wall;
    }
    check(y.gpu_batches-x.gpu_batches==plans["shader"]+plans["tensor_gru"]+plans["tensor_full"] &&
          y.cpu_batches-x.cpu_batches==plans["cpu"] && y.cpu_steps-x.cpu_steps==steps["cpu"] &&
          y.gpu_steps-x.gpu_steps==steps["shader"]+steps["tensor_gru"]+steps["tensor_full"],
          "batch counts differ from runtime");
    [row addEntriesFromDictionary:@{@"start_ms":@(a.ms),@"end_ms":@(b.ms),
      @"start_unix":@(a.unix_s),@"end_unix":@(b.unix_s),@"wall_ms":@(wall),
      @"user_ms":@(user),@"system_ms":@(sys),@"average_cpu_cores":@((user+sys)/wall),
      @"cpu_ms_per_audio_s":@((user+sys)/(ready.size()*.01)),
      @"goodput_fps":@(1000.*wet/wall),@"throughput_fps":@(1000.*ready.size()/wall),
      @"cpu_steps":@(steps["cpu"]),@"gpu_steps":@(y.gpu_steps-x.gpu_steps),
      @"cpu_batches":@(plans["cpu"]),@"gpu_batches":@(y.gpu_batches-x.gpu_batches),
      @"shader_batches":@(plans["shader"]),@"tensor_gru_batches":@(plans["tensor_gru"]),
      @"tensor_full_batches":@(plans["tensor_full"]),@"shader_steps":@(steps["shader"]),
      @"tensor_gru_steps":@(steps["tensor_gru"]),@"tensor_full_steps":@(steps["tensor_full"]),
      @"gpu_us":@(gpu),@"gpu_batch_wall_us":@(gpu_wall),@"max_batch":@(maximum_batch),
      @"gpu_failures":@(y.gpu_failures-x.gpu_failures),@"gpu_takeovers":@(y.gpu_takeovers-x.gpu_takeovers),
      @"tensor_failures":@(y.tensor_failures-x.tensor_failures),
      @"tensor_recoveries":@(y.tensor_recoveries-x.tensor_recoveries),
      @"rejected_steps":@(y.rejected_steps-x.rejected_steps)}];
    return row;
  }
};

NSDictionary* trial(const char* model,const Audio& a,const Audio& b,int ticks,bool shader){
  HushOptions cfg;
  cfg.max_cpu_workers=1;cfg.max_batch_size=maximum;cfg.max_streams=maximum;
  HushRuntime runtime(model,cfg);
  if(shader)Probe::shader_only(runtime);
  std::vector<Lane> lanes;lanes.reserve(maximum);
  for(int j=0;j<maximum;++j)lanes.emplace_back(j,ticks,a,b,runtime);
  std::array<Timing,stages+1> marks;
  Pacer pace;
  const auto origin=Clock::now()+150ms;
  for(auto& s:lanes)s.arm(origin);
  check(Clock::now()<origin,"stream arming overran test origin");
  int retries=0;
  for(int i=0;i<stages*ticks+delay;++i){
    pace.until(origin+i*step);
    int stage=i/ticks;
    if(stage<stages && i%ticks==0)marks[stage]=mark(origin,runtime);
    if(i<stages*ticks){
      for(int j=0;j<widths[stage];++j)lanes[j].push(i,retries);
    }
    if(i%ticks==0)for(auto& l:lanes)if(l.end==i)
      check(l.handle->finish()==Push::Accepted,"rejected flush");
    if(i>=delay){
      const auto frame=i-delay;
      for(int j=0;j<widths[frame/ticks];++j)lanes[j].read(frame);
    }
  }
  for(auto& l:lanes){
    check(l.handle->wait(30s),"model did not drain");
    l.collect();
    check(l.traced==l.frames.size() && !l.handle->metrics().trace_dropped,"trace mismatch");
    Packet p;
    check(l.handle->read(Clock::now(),p)==Read::End,"unexpected tail");
  }
  marks.back()=mark(origin,runtime);
  // Independent serial FP32 reference and all checks are outside timing.
  const auto checkpoint=HushModel::load(model);
  PlannedCPU reference(nullptr,PlannedCPU::Transform::Neon);
  std::array<Totals,stages> by_stage;
  Totals all;
  Batches batches;
  NSMutableArray* records=[NSMutableArray arrayWithCapacity:maximum];
  for(auto& l:lanes){
    Hush oracle(checkpoint,reference,true);
    MemoryPool pool;
    NSMutableArray* trace=[NSMutableArray arrayWithCapacity:l.frames.size()];
    const auto first=Probe::first_step(*l.handle);
    uint64_t last=0;
    observe(batches,first,last);
    for(int t=0;t<=int(l.frames.size());++t){
      PCM y{};pool.reset();
      if(t<int(l.frames.size())){
        std::copy_n(l.mix.data()+size_t(t)*hop,hop,y.begin());
        oracle.process(y,reference,pool);
      }else check(oracle.finish(y,reference,pool),"reference flush missing");
      if(!t)continue;
      auto& f=l.frames[t-1];
      const auto& r=f.route;
      observe(batches,r,last);
      for(size_t i=0;i<hop;++i){
        check(std::isfinite(f.computed[i])&&std::isfinite(y[i]),"nonfinite result");
        f.error=std::max(f.error,std::abs(double(f.computed[i])-y[i]));
        float expected=f.outcome==Outcome::Enhanced?f.computed[i]:
                       f.outcome==Outcome::Fallback?l.mix[size_t(t-1)*hop+i]:0.f;
        check(expected==f.delivered[i],"incorrect delivery PCM");
      }
      check(f.outcome!=Outcome::Enhanced || f.ready<=30.000001,"late enhancement");
      [trace addObject:@[@(f.pushed),@(f.ready),@(f.read),@(f.error),@(r.batch_id),
          f.outcome==Outcome::Enhanced?@"enhanced":f.outcome==Outcome::Fallback?@"fallback":@"missing"]];
    }
    Totals each;
    each.add(l,0,int(l.frames.size()));
    auto* row=each.summary();
    [row addEntriesFromDictionary:@{@"stream":@(l.handle->id()),@"epoch":@(l.epoch),
      @"first_tick":@(l.first),@"end_tick":@(l.end),@"input_sha256":digest(l.mix),
      @"first_batch":@(first.batch_id),@"trace":trace}];
    [records addObject:row];
    all.add(l,0,int(l.frames.size()));
    for(int j=l.first/ticks;j<l.end/ticks;++j)by_stage[j].add(l,j*ticks-l.first,(j+1)*ticks-l.first);
  }
  NSMutableArray* series=[NSMutableArray arrayWithCapacity:batches.size()];
  uint64_t seq=0;size_t total=0;
  for(const auto& [id,batch]:batches){
    check(++seq==id && batch.count==batch.width,"missing batch rows");
    total+=batch.width;
    [series addObject:@[@(id),@(batch.width),@(batch.name),@(batch.gpu),@(batch.wall),@(batch.decision)]];
  }
  check(total==all.ready.size()+maximum,"step accounting");
  auto* d=all.interval(marks[0],marks.back(),batches);
  NSMutableArray* windows=[NSMutableArray arrayWithCapacity:stages];
  for(int i=0;i<stages;++i){
    auto* row=by_stage[i].interval(marks[i],marks[i+1],batches);
    row[@"stage"]=@(i);row[@"streams"]=@(widths[i]);[windows addObject:row];
  }
  [d addEntriesFromDictionary:@{@"device":sysinfo("machdep.cpu.brand_string"),@"os":sysinfo("kern.osproductversion"),
    @"mode":@"cooperation",@"shader_only":@(shader),@"ticks":@(ticks),@"stages":windows,
    @"cpu_workers":@(cfg.max_cpu_workers),@"batch_limit":@(cfg.max_batch_size),
    @"hop_ms":@10,@"deadline_ms":@30,@"max_wait_us":@(cfg.max_batch_wait.count()),
    @"guard_us":@(cfg.deadline_guard.count()),@"busy_retries":@(retries),
    @"tensor_available":@(marks.back().m.tensor_available),@"gpu_available":@(marks.back().m.gpu_available),
    @"input_sha256":@[digest(a),digest(b)],@"accuracy_pass":@(all.max_error<=tolerance),
    @"trace_columns":@[@"push_ms",@"ready_ms",@"read_ms",@"error",@"batch_id",@"outcome"],
    @"batch_columns":@[@"batch_id",@"width",@"plan",@"gpu_us",@"execution_us",@"decision_us"],
    @"batches":series,@"lanes":records}];
  if(shader)check(![d[@"tensor_gru_batches"] unsignedLongLongValue] &&
                  ![d[@"tensor_full_batches"] unsignedLongLongValue],"tensor dispatch in shader control");
  return d;
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool{
    try{
      check(argc>=4&&argc<=6,"usage: cooperation MODEL A B [hops=50] [--shader]");
      int ticks=50;
      if(argc>=5&&std::string_view(argv[4])!="--shader"){
        const std::string_view text=argv[4];
        auto r=std::from_chars(text.data(),text.data()+text.size(),ticks);
        check(r.ec==std::errc{}&&r.ptr==text.data()+text.size()&&ticks>=8&&ticks<=200,"expected 8..200 hops");
      }
      bool shader=std::string_view(argv[argc-1])=="--shader";
      check(argc!=6||(shader&&std::string_view(argv[4])!="--shader"),"unknown arguments");
      const auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
      check(a.size()>=hop&&b.size()>=hop&&energy(a)>0&&energy(b)>0,"invalid WAV");
      auto* data=trial(argv[1],a,b,ticks,shader);
      auto* bytes=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(bytes!=nil,"cannot encode report");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
      return [data[@"accuracy_pass"] boolValue]?0:2;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
  }
}
