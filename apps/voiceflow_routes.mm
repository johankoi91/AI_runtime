// One real Hush stream. Cross-device state remains CPU-resident: only the
// fixed 256x640 decoder projection and tanh may be placed on another device.
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/projection_router.h"
#include <libproc.h>
#include <unistd.h>
#include <atomic>

namespace {
using P=ProjectionPolicy;
using L=ProjectionLoad;
constexpr int count=180;
struct Interference {
  std::vector<float> arena=std::vector<float>(16*1024*1024,0.1f);
  std::atomic_uint mode{0},ack{0};
  std::atomic<uint64_t> bytes{0},ops{0};
  std::jthread thread;
  double sink=0;
  Interference():thread([this](std::stop_token stop){
    size_t pos=0; double v=.01;
    while(!stop.stop_requested()){
      auto m=mode.load();
      ack=m;
      if(!m) {std::this_thread::sleep_for(200us);continue;}
      if(m==1){
        for(int k=0;k<16384;++k)v=std::fma(v,.9999999,.00000013);
        ops+=16384;
      }else{
        for(int k=0;k<32768;++k)arena[pos+k]=arena[pos+k]*.99f+.0011f;
        bytes+=32768*2*sizeof(float);
        v+=arena[pos]*.00001;
        pos=(pos+32768)%arena.size();
      }
    }
    sink=v;
  }){}
  ~Interference(){thread.request_stop();thread.join();}
  void change(unsigned m){mode=m;while(ack!=m)std::this_thread::yield();}
};
template<class T> NSArray* nums(const T& v){
  NSMutableArray* a=[NSMutableArray array];for(auto x:v)[a addObject:@(x)];return a;
}
uint64_t joules_nano(){
  rusage_info_v6 u{};
  if(proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&u)))return 0;
  return u.ri_energy_nj;
}
NSArray* profiles(ProjectionRouter& router){
  NSMutableArray* p=[NSMutableArray array];
  for(const auto& x:router.profiles()){
    [p addObject:@{@"eligible":@(x.eligible),@"reason":@(x.reason.c_str()),@"preference":@(x.preference.c_str()),
      @"cold_us":@(x.cold_us),@"worst_error":@(x.worst_error),@"median_us":nums(x.median_us),
      @"copied_us":nums(x.copied_us),@"shared_bytes":@(x.shared_bytes),@"copied_bytes":@(x.copied_bytes)}];
  }
  return p;
}
struct Row {ProjectionRecord record; double ready=0, error=0;unsigned load=0;};
struct Strategy {const char* key;P policy;bool baseline=false;};
NSDictionary* measure(const HushModel& m,const Batch& data,const Batch& ref,
                      const std::shared_ptr<ProjectionRouter>& router,Interference& noise,
                      Strategy strategy,int round) {
  const bool base=strategy.baseline;
  router->set_policy(strategy.policy); router->set_load(L::Alone);
  PlannedCPU cpu(base?nullptr:router);
  HushStreamSession stream(m,cpu);MemoryPool pool;
  check(stream.uses_static_plan(),"static plan unavailable");
  auto run=[&](const AudioFrame& frame){
    pool.reset();return stream.process_audio(frame,"feat_erb","feat_spec","m",cpu,pool);
  };
  for(int i=0;i<6;++i)run(data[i]);
  stream.reset();
  // Warm the one-hop analysis window using the first actual input. Every
  // scored record below is associated with the preceding input's deadline.
  const auto origin=Clock::now();run(data[0]);router->clear_totals();
  std::array<Row,count> rows{};
  double worst=0;
  auto t0=usage();auto e0=joules_nano();auto bytes=noise.bytes.load();auto ops=noise.ops.load();
  int timely=0;
  for(int i=0;i<count;++i) {
    @autoreleasepool {
      // Two previously unseen arrival sequences, held fixed for each pair.
      const unsigned phase[2][6]={{0,1,2,0,2,1},{2,0,1,2,1,0}};
      auto& row=rows[i];row.load=phase[round-1][i/30];
      if(!(i%30)) {noise.change(row.load);router->set_load(L(row.load));}
      std::this_thread::sleep_until(origin+(i+1)*step);
      auto y=run(data[i+1]);
      row.ready=ms(origin+i*step,Clock::now());
      timely+=row.ready<=30;
      row.error=error(ref[i+1].samples(),y.samples());
      worst=std::max(worst,row.error);
      if(!base)row.record=router->totals().last;
    }
  }
  noise.change(0);
  auto t1=usage();auto e1=joules_nano();
  double cost=(t1.user-t0.user+t1.system-t0.system)/(count*.01);
  auto t=router->totals();
  check(base||t.decisions==count,"projection trace mismatch");
  NSMutableArray* trace=[NSMutableArray array];std::array<double,count> delays{};
  for(int i=0;i<count;++i){
    auto& f=rows[i];auto& r=f.record;delays[i]=f.ready;
    if(!base)[trace addObject:@{@"frame":@(i),@"requested":@(r.requested),@"executed":@(r.executed),
      @"load":@(f.load),@"profile_load":@(r.load),@"forecast":nums(r.forecast),
      @"decision_us":@(r.decision_us),@"elapsed_us":@(r.elapsed_us),@"hardware_us":@(r.hardware_us),
      @"handoff_us":@(r.handoff_us),@"copy_bytes":@(r.copy_bytes),@"degraded":@(r.degraded),
      @"held":@(r.held),@"ready_ms":@(f.ready),@"error":@(f.error)}];
  }
  std::sort(delays.begin(),delays.end());
  if(base)t.routes[0]=count;
  return @{@"policy":@(strategy.key),@"round":@(round),@"frames":@(count),@"enhanced":@(timely),
    @"fallback":@0,@"missing":@(count-timely),@"p99_ms":@(delays[(count*99+99)/100-1]),
    @"cpu_ms_per_audio_s":@(cost),@"routes":nums(t.routes),@"switches":@(t.switches),
    @"degraded":@(t.degraded),@"decision_us":@(t.decision_us/count),@"projection_us":@(t.execution_us/count),
    @"error_mae_us":@(t.error_us/count),@"copy_bytes":@(t.copy_bytes),
    @"energy_mj":e0&&e1>e0?(id)@((e1-e0)/1e6):(id)NSNull.null,@"max_error":@(worst),
    @"accuracy_pass":@(worst<=tolerance),@"pressure_bytes":@(noise.bytes.load()-bytes),
    @"compute_fma":@(noise.ops.load()-ops),@"trace":trace};
}
}
int main(int argc,char** argv){
  @autoreleasepool {try{
    check(argc==4,"usage: voiceflow_routes MODEL A.wav B.wav");
    const auto m=HushModel::load(argv[1]);
    auto r=std::make_shared<ProjectionRouter>(m);
    Interference noise;
    for(unsigned i=1;i<=2;++i){
      noise.change(i);std::this_thread::sleep_for(20ms);r->calibrate(L(i));noise.change(0);
    }
    auto a=read_wav_mono16(argv[2]), b=read_wav_mono16(argv[3]);
    check(a.size()>count*hop && b.size()>count*hop,"short input");
    Signal s(a,b,count*hop);
    Batch data, ref;CPUBackend scalar;HushStreamSession reference(m,scalar);MemoryPool pool;
    for(int i=0;i<=count;++i){
      Audio f(hop);
      if(i!=count)std::copy_n(s.mix.data()+i*hop,hop,f.data());
      data.push_back(AudioFrame::mono_16k(std::move(f)));pool.reset();
      ref.push_back(reference.process_audio(data.back(),"feat_erb","feat_spec","m",scalar,pool));
    }
    std::vector<Strategy> modes={{"baseline",P::CPU,true},{"cpu",P::CPU},{"metal",P::Metal},
      {"tensorops",P::TensorOps},{"coreml",P::CoreML},{"round_robin",P::RoundRobin},
      {"queue",P::QueueOnly},{"pressure",P::PressureOnly},{"auto",P::Automatic}};
    NSMutableArray* runs=[NSMutableArray array];
    for(int round=1;round<=2;++round) {
      for(auto mode:modes) {
        auto result=measure(m,data,ref,r,noise,mode,round);[runs addObject:result];
        std::cerr<<mode.key<<" "<<round<<" p99="<<[result[@"p99_ms"] doubleValue]
                 <<" error="<<[result[@"max_error"] doubleValue]<<" degraded="<<[result[@"degraded"] intValue]<<'\n';
      }
      std::reverse(modes.begin(),modes.end());
    }
    auto report=@{@"device":sysinfo("machdep.cpu.brand_string"),@"profiles":profiles(*r),@"runs":runs,
      @"input_sha256":digest(s.mix),@"scope":@"Real Hush 10ms cadence, DF projection + tanh. CPU and energy include the same-process pressure worker. Deadline classification is software readiness. Traffic is a controlled proxy, not a DRAM counter."};
    NSData* json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nil];
    check(json,"JSON serialization failed");
    std::cout.write((const char*)json.bytes,json.length)<<'\n';
  } catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}}
}
