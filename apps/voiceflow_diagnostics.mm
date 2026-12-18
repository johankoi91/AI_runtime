// Record one contiguous Hush run. The six tracks are from the same stream,
// including the raw model callback and the packet actually read at each deadline.
#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>
#include "runtime/hush_plan.h"
#include "runtime/projection_router.h"
#include "runtime/voice_runtime.h"
#include "runtime/voiceflow_hush.h"

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
constexpr int N=800, lag=3;
constexpr auto budget=lag*hop_period;
constexpr int capacity=24;
using Audio=std::vector<float>;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
double ms(Time a,Time b){return std::chrono::duration<double,std::milli>(b-a).count();}
uint64_t footprint(){
  task_vm_info_data_t mem{};
  mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
  require(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&mem),&n)==KERN_SUCCESS
          && n>=TASK_VM_INFO_REV1_COUNT,"task memory unavailable");
  return mem.phys_footprint;
}
template<class T> NSArray* numbers(const T& values){
  NSMutableArray* out=[NSMutableArray array];
  for(auto value:values)[out addObject:@(value)];
  return out;
}
template<class T> id transition(const T& record){
  if constexpr(requires {record.transition_us;}) {
    if constexpr(requires {record.transition_us.begin();}) return numbers(record.transition_us);
    else return @(record.transition_us);
  }
  return NSNull.null;
}
struct Row {
  Result result;
  Packet packet;
  ProjectionRecord projection{};
  PCM model{};
  Time offered{}, consumed{}, sampled{};
  uint64_t footprint=0;
  int stall=0;
  double blocked=0;
};
struct Capture {
  std::vector<Row> rows=std::vector<Row>(N);
  int raw=0,post=0;
  bool armed=false;
};
// This tap follows Hush's one-hop delay. It sees valid output N while the
// stream is processing input N+1. Stalling here delays publication, not input.
struct DiagnosticTap final : Processor {
  Capture& recording;
  explicit DiagnosticTap(Capture& c):recording(c){}
  StreamSpec spec() const override{return {};}
  void reset() override {}
  void process(PCM&,const Backend&,MemoryPool&) override {
    if(!recording.armed)return;
    auto& row=recording.rows.at(recording.post++);
    if(row.stall){
      auto begin=Clock::now();
      std::this_thread::sleep_for(std::chrono::milliseconds(row.stall));
      row.blocked=ms(begin,Clock::now());
    }
  }
};
double energy(const Audio& x){return std::inner_product(x.begin(),x.end(),x.begin(),0.)/x.size();}
NSString* track(const Audio& audio) {
  require(audio.size()==N*hop,"incomplete audio track");
  NSMutableData* bytes=[NSMutableData dataWithLength:audio.size()*2];
  auto* p=static_cast<uint8_t*>(bytes.mutableBytes);
  for(auto f:audio){
    require(std::isfinite(f),"invalid audio");
    const auto v=static_cast<uint16_t>(static_cast<int16_t>(std::lrint(std::clamp(f,-1.f,1.f)*32767)));
    *p++=v&255;*p++=v>>8;
  }
  return [bytes base64EncodedStringWithOptions:0];
}
NSDictionary* measure(char** argv,int first_delay,int second_delay){
  const auto model=HushModel::load(argv[1]);
  auto main=read_wav_mono16(argv[2]), other=read_wav_mono16(argv[3]);
  require(main.size()>=N*hop && other.size()>=N*hop,"need at least eight seconds per clip");
  main.resize(N*hop);other.resize(N*hop);
  require(energy(main)>1e-10 && energy(other)>1e-10,"silent input");
  // Background is 12 dB below the primary over this exact eight-second cut.
  double gain=std::sqrt(energy(main)/energy(other))*std::pow(10.,-12./20.);
  double peak=0;
  for(size_t i=0;i<main.size();++i)
    peak=std::max(peak,std::abs(double(main[i]))+std::abs(gain*other[i]));
  const double scale=std::min(1.,.92/peak);
  Audio mix(main.size());
  for(size_t i=0;i<mix.size();++i){
    main[i]*=scale;other[i]*=gain*scale;mix[i]=main[i]+other[i];
  }
  auto router=std::make_shared<ProjectionRouter>(model,ProjectionPolicy::RoundRobin);
  auto cpu=std::make_shared<PlannedCPU>(router);
  HushStreamSession probe(model,*cpu);
  require(probe.uses_static_plan(),"static plan unavailable");
  const auto initial=router->profiles();
  RuntimeOptions host;host.cpu_workers=1;host.max_streams=1;host.policy=RoutingPolicy::CPUOnly;
  VoiceRuntime engine(cpu,nullptr,{{"hush/diagnostics",{500,500,0,0,false}}},host);
  Capture capture;
  capture.rows[200].stall=first_delay;
  capture.rows[530].stall=second_delay;
  StreamOptions config;config.late=LateAction::AlignedInput;config.budget=budget;config.capacity=capacity;
  auto stream=engine.open({"hush/diagnostics",[&](const Backend& backend){
    Chain chain;
    chain.emplace_back(std::make_unique<Hush>(model,backend,true,[&](const PCM& audio){
      if(!capture.armed)return;
      auto& row=capture.rows.at(capture.raw++);
      row.model=audio;
      // This router has exactly one client. No other session can overwrite
      // the last decision between HushPlan::run and this synchronous callback.
      const auto now=router->totals();
      require(now.decisions==static_cast<uint64_t>(capture.raw+1),"DF route misalignment");
      row.projection=now.last;
    }));
    chain.emplace_back(std::make_unique<DiagnosticTap>(capture));
    return chain;
  }},config);
  std::array<float,hop*6> zeros{};
  require(stream->push({0,zeros})==Push::Accepted && stream->wait(5s),"cannot prime Hush");
  router->clear_totals();
  auto origin=Clock::now()+50ms;
  stream->reset(origin);capture.armed=true;
  const auto epoch=stream->metrics().epoch;
  int seen=0;
  auto drain=[&]{
    Result r;
    while(stream->poll_trace(r)){
      require(seen<N && r.key==Key{stream->id(),epoch,hop*seen} && r.valid==hop &&
              !r.state_only && !r.window_repaired,"incomplete model observation");
      capture.rows[seen++].result=r;
    }
  };
  for(int tick=0;tick<N+lag;++tick){
    std::this_thread::sleep_until(origin+tick*hop_period);
    drain();
    if(tick>=lag){
      int i=tick-lag;
      auto& row=capture.rows[i];
      require(stream->read(Clock::now(),row.packet)==Read::Ready &&
              row.packet.key==Key{stream->id(),epoch,i*hop} && row.packet.valid==hop &&
              row.packet.deadline==origin+i*hop_period+budget,"delivery clock mismatch");
      row.consumed=Clock::now();
    }
    if(tick<N){
      auto& row=capture.rows[tick];
      AudioBlock input{hop*tick,{mix.data()+hop*tick,hop}};
      row.offered=Clock::now();
      auto status=stream->push(input);
      while(status==Push::Busy && Clock::now()<row.offered+3ms){
        std::this_thread::yield();status=stream->push(input);
      }
      require(status==Push::Accepted,"input rejected");
      row.footprint=footprint();row.sampled=Clock::now();
      if(tick==N-1)require(stream->finish()==Push::Accepted,"drain rejected");
    }
  }
  require(stream->wait(5s),"pending work did not finish");drain();
  const auto metrics=stream->metrics();
  require(seen==N && capture.raw==N && capture.post==N && metrics.delivered==N &&
          !metrics.trace_dropped && !metrics.processing.output_full,"trace loss");
  Audio raw,guarded,delivered;
  NSMutableArray* rows=[NSMutableArray arrayWithCapacity:N];
  NSMutableArray* profiles=[NSMutableArray array];
  for(const auto& p:initial)
    [profiles addObject:@{@"eligible":@(p.eligible),@"reason":@(p.reason.c_str()),
                          @"preference":@(p.preference.c_str()),@"worst_error":@(p.worst_error)}];
  std::array<int,4> routes{};int changes=0;uint64_t copied=0;
  for(int i=0;i<N;++i){
    const auto& row=capture.rows[i];const auto& r=row.result;
    const auto& p=row.projection;const auto& packet=row.packet;
    const auto& sent=packet.delivery;
    const bool enhanced=sent.outcome==Outcome::Enhanced, fallback=sent.outcome==Outcome::Fallback;
    require(!enhanced || (r.ready<=packet.deadline && sent.samples==r.samples),"late enhancement");
    require(!fallback || std::equal(sent.samples.begin(),sent.samples.end(),mix.begin()+hop*i),"unaligned fallback");
    raw.insert(raw.end(),row.model.begin(),row.model.end());
    guarded.insert(guarded.end(),r.samples.begin(),r.samples.end());
    delivered.insert(delivered.end(),sent.samples.begin(),sent.samples.end());
    const bool changed=i>0 && p.executed!=capture.rows[i-1].projection.executed;
    ++routes.at(p.executed);changes+=changed;copied+=p.copy_bytes;
    const auto release=origin+i*hop_period;
    [rows addObject:@{@"frame":@(i),@"sample":@(i*hop),@"release_ms":@(10*i),
      @"enqueue_ms":@(ms(origin,r.enqueued)),@"start_ms":@(ms(origin,r.started)),
      @"ready_ms":@(ms(release,r.ready)),@"consume_ms":@(ms(release,row.consumed)),
      @"wait_us":@(r.route.wait_us),@"execution_us":@(r.route.execution_us),@"queue":@(r.depth),
      @"pool_bytes":@(r.pool_bytes),@"footprint":@(row.footprint),@"memory_ms":@(ms(origin,row.sampled)),
      @"stall_ms":@(row.stall),@"blocked_ms":@(row.blocked),
      @"status":enhanced?@"enhanced":fallback?@"fallback":@"missing",
      @"requested":@(p.requested),@"executed":@(p.executed),@"switched":@(changed),
      @"degraded":@(p.degraded),@"forecast":numbers(p.forecast),@"decision_us":@(p.decision_us),
      @"elapsed_us":@(p.elapsed_us),@"hardware_us":@(p.hardware_us),@"handoff_us":@(p.handoff_us),
      @"transition_us":transition(p),@"copy_bytes":@(p.copy_bytes)}];
  }
  char chip[128]{};size_t size=sizeof chip;
  require(sysctlbyname("machdep.cpu.brand_string",chip,&size,nullptr,0)==0,"device unavailable");
  return @{@"schema":@1,@"run_id":NSUUID.UUID.UUIDString,@"device":@(chip),@"rate":@16000,
    @"hop":@(hop),@"budget_ms":@(budget.count()),@"frames":@(N),@"stream":@(stream->id()),@"epoch":@(epoch),
    @"policy":@"round_robin",@"capacity":@(capacity),@"background_db":@(-12),@"profiles":profiles,
    @"enhanced":@(metrics.enhanced),@"fallback":@(metrics.fallback),@"missing":@(metrics.missing),
    @"routes":numbers(routes),@"switches":@(changes),@"copy_bytes":@(copied),@"rows":rows,
    @"audio":@{@"main":track(main),@"other":track(other),@"mix":track(mix),@"model":track(raw),
               @"guard":track(guarded),@"delivery":track(delivered)}};
}
}
int main(int argc,char** argv){
  @autoreleasepool{
    try{
      int a=40,b=80;
      const char* help="usage: voiceflow_diagnostics MODEL MAIN.wav BACKGROUND.wav [--clean|--stall-ms 0..120]";
      if(argc==5 && std::string(argv[4])=="--clean")a=b=0;
      else if(argc==6 && std::string(argv[4])=="--stall-ms"){
        const auto* end=argv[5]+std::strlen(argv[5]);
        auto result=std::from_chars(argv[5],end,a);
        require(result.ec==std::errc{}&&result.ptr==end&&a>=0&&a<=120,help);
        b=a;
      }else require(argc==4,help);
      auto report=measure(argv,a,b);
      auto bytes=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nil];
      require(bytes!=nil,"cannot serialize trace");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
  }
}
