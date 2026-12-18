// Fixed-path Hush pressure sweep. Every cell receives identical PCM and
// advances the same recurrent state. No device choice depends on the load.
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/projection_router.h"
#include <libproc.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <charconv>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using U64 = std::uint64_t;
using P = ProjectionPolicy;
struct Options {
  int frames=60,rounds=2,warmup=8;
  Options(int argc,char** argv){
    check(argc>=4,"usage: voiceflow_pressure MODEL A.wav B.wav [--frames N] [--rounds N] [--warmup N]");
    for(int i=4;i<argc;i+=2){
      check(i+1<argc,"missing option");
      std::string key=argv[i],value=argv[i+1];
      int n=0;
      auto parsed=std::from_chars(value.data(),value.data()+value.size(),n);
      check(parsed.ec==std::errc{}&&parsed.ptr==value.data()+value.size(),"expected integer");
      if(key=="--frames")frames=n;
      else if(key=="--rounds")rounds=n;
      else if(key=="--warmup")warmup=n;
      else throw std::invalid_argument("unknown option: "+key);
    }
    check(frames>=10 && frames<=3000 && rounds>=1 && rounds<=8 && warmup>=0 && warmup<=500,
          "frames 10..3000, rounds 1..8, warmup 0..500");
    check(frames*rounds<=6000,"limit retained trace to 6000 frames per condition");
  }
};

U64 energy_nj(){
#ifdef RUSAGE_INFO_V6
  rusage_info_v6 info{};
  if(!proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&info)))
    return info.ri_energy_nj;
#endif
  return 0;
}
id mj(U64 first,U64 last){
  return first && last>first?(id)@((last-first)/1e6):(id)NSNull.null;
}
double thread_time(){
  timespec t{};
  if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))return -1.;
  return t.tv_sec*1e3+t.tv_nsec*1e-6;
}
id cpu_time(double a,double b){return a>=0 && b>=a?(id)@(b-a):(id)NSNull.null;}
int thermal(){return static_cast<int>(NSProcessInfo.processInfo.thermalState);}
NSString* state(int index){
  switch(index){
    case NSProcessInfoThermalStateNominal:return @"nominal";
    case NSProcessInfoThermalStateFair:return @"fair";
    case NSProcessInfoThermalStateSerious:return @"serious";
    case NSProcessInfoThermalStateCritical:return @"critical";
    default:return @"unknown";
  }
}

// The two stream conditions use the same loop and arithmetic per float.
// Count logical traffic, including stores. No claim about hardware DRAM bytes.
struct Condition {const char* label; int workers; std::size_t bytes;};
constexpr std::size_t small=64*1024,large=64*1024*1024;
constexpr Condition loads[]={
  {"idle",0,0},{"compute",1,0},{"compute",2,0},{"compute",4,0},
  {"small",1,small},{"small",2,small},{"small",4,small},
  {"stream",1,large},{"stream",2,large},{"stream",4,large}
};
struct Path {const char* name;P policy;unsigned index;};
constexpr Path paths[]={{"cpu",P::CPU,0},{"metal",P::Metal,1},
                        {"tensorops",P::TensorOps,2},{"coreml",P::CoreML,3}};

struct alignas(128) Work {
  static constexpr std::size_t chunk=8192;
  std::vector<float> x;
  std::size_t pos=0;
  double v=.019, cpu_start=-1,cpu_end=-1;
  U64 blocks=0,copied=0,fmas=0;
  double start_ms=0,stop_ms=0,stall=0;
  explicit Work(std::size_t bytes):x(bytes/sizeof(float),.071f){}
  void process(){
    if(x.empty()){
      for(std::size_t k=0;k<chunk;++k)v=std::fma(v,.9999997,.00000019);
      fmas+=chunk;
    }else{
      for(std::size_t k=0;k<chunk;++k)x[pos+k]=x[pos+k]*.994f+.0013f;
      v+=x[pos]*1e-6;pos=(pos+chunk)%x.size();
      copied+=2*chunk*sizeof(float);
    }
    ++blocks;
  }
  void execute(Time origin,Time deadline,std::stop_token stop){
    std::this_thread::sleep_until(origin);
    auto previous=Clock::now();start_ms=ms(origin,previous);cpu_start=thread_time();
    stall=std::max(0.,start_ms);
    while(previous<deadline&&!stop.stop_requested()){
      process();
      const auto now=Clock::now();
      stall=std::max(stall,ms(previous,now));
      previous=now;
    }
    cpu_end=thread_time();stop_ms=ms(origin,Clock::now());
  }
  NSDictionary* json()const{
    return @{@"start_ms":@(start_ms),@"end_ms":@(stop_ms),@"thread_cpu_ms":cpu_time(cpu_start,cpu_end),
      @"max_no_progress_ms":@(stall),@"read_write_bytes":@(copied),@"compute_fma":@(fmas),
      @"iterations":@(blocks),@"checksum":@(v)};
  }
};
struct Input {
  Batch blocks;
  Audio mix,reference;
  Input(const Options& o,const HushModel& model,const Audio& a,const Audio& b){
    check(a.size()>=16000 && b.size()>=16000 && energy(a)>0 && energy(b)>0,"invalid sources");
    Signal signal(a,b,o.frames*hop);mix=std::move(signal.mix);
    CPUBackend cpu;
    HushStreamSession stream(model,cpu);MemoryPool pool;
    for(int i=0;i<=o.frames;++i){
      Audio pcm(hop);
      if(i<o.frames)std::copy_n(mix.data()+i*hop,hop,pcm.data());
      blocks.push_back(AudioFrame::mono_16k(std::move(pcm)));pool.reset();
      auto y=stream.process_audio(blocks.back(),"feat_erb","feat_spec","m",cpu,pool);
      if(i)reference.insert(reference.end(),y.samples().begin(),y.samples().end());
    }
    check(reference.size()==mix.size(),"incomplete scalar reference");
  }
};
struct Observation {
  double ready_ms=0,compute_us=0,wake_ms=0,err=0;
  bool covered=false;
  ProjectionRecord projection;
};
struct Sample {double ms;int level;U64 energy;};
NSDictionary* distribution(std::vector<double> x){
  if(x.empty())return @{};
  std::sort(x.begin(),x.end());
  auto q=[&](std::size_t p){return x[(x.size()*p+99)/100-1];};
  return @{@"n":@(x.size()),@"mean":@(std::accumulate(x.begin(),x.end(),0.)/x.size()),
    @"p50":@(q(50)),@"p95":@(q(95)),@"p99":@(q(99)),@"max":@(x.back())};
}
NSDictionary* trial(const HushModel& model,const Input& in,const Options& o,const Path& path,
                    const Condition& load,const std::shared_ptr<ProjectionRouter>& router,int round,int index){
  NSMutableDictionary* d=[@{@"round":@(round),@"order":@(index),@"path":@(path.name),
    @"requested":@(path.index),@"condition":@(load.label),@"workers":@(load.workers),
    @"working_set_per_worker":@(load.bytes),@"total_working_set":@(load.workers*load.bytes),
    @"frames":@(o.frames),@"complete":@NO,@"valid":@NO} mutableCopy];
  auto profile=router->profiles()[path.index];
  if(!profile.eligible){
    d[@"reason"]=@(profile.reason.c_str());return d;
  }
  router->set_policy(path.policy);router->set_load(ProjectionLoad::Alone);
  PlannedCPU cpu(router);
  HushStreamSession stream(model,cpu);MemoryPool pool;
  check(stream.uses_static_plan(),"verified Hush graph required");
  auto step_audio=[&](const AudioFrame& x){
    pool.reset();
    return stream.process_audio(x,"feat_erb","feat_spec","m",cpu,pool);
  };
  auto silence=AudioFrame::mono_16k(Audio(hop,0));
  for(int i=0;i<o.warmup;++i)step_audio(silence);
  stream.reset();
  std::vector<Observation> rows(o.frames);
  std::vector<Sample> thermal_samples;
  thermal_samples.reserve(o.frames/10+3);
  Audio waveform(in.mix.size());
  std::vector<Work> jobs;jobs.reserve(load.workers);
  for(int i=0;i<load.workers;++i)jobs.emplace_back(load.bytes);
  std::vector<std::jthread> workers;
  workers.reserve(load.workers);
  // Both the pressure and the energy sample cover a fixed number of
  // 10 ms periods. Score the first 10 ms interval only once the second
  // input has arrived. Offset the worker stop to cover the final evaluation.
  const auto origin=Clock::now()+40ms;
  const auto end=origin+o.frames*step+5ms;
  for(auto& job:jobs)
    workers.emplace_back([&job,origin,end](std::stop_token stop){job.execute(origin,end,stop);});
  check(Clock::now()<origin,"missed pressure arm time");
  std::this_thread::sleep_until(origin);
  const auto before=usage();const auto t0=thread_time();const auto e0=energy_nj();
  thermal_samples.push_back({ms(origin,Clock::now()),thermal(),e0});
  step_audio(in.blocks.front());
  router->clear_totals();
  unsigned timely=0;
  for(int i=0;i<o.frames;++i) {
    @autoreleasepool {
      const auto release=origin+i*step;
      std::this_thread::sleep_until(release+step);
      const auto begin=Clock::now();
      auto y=step_audio(in.blocks[i+1]);
      const auto ready=Clock::now();
      auto& row=rows[i];
      row.compute_us=ms(begin,ready)*1000;row.ready_ms=ms(release,ready);row.wake_ms=ms(release+step,begin);
      row.projection=router->totals().last;
      timely+=ready<=release+budget;
      check(y.sample_count()==hop,"incomplete model output");
      std::copy_n(y.samples().begin(),hop,waveform.data()+i*hop);
      if((i+1)%10==0)thermal_samples.push_back({ms(origin,Clock::now()),thermal(),energy_nj()});
    }
  }
  for(auto& thread:workers)thread.join();
  std::this_thread::sleep_until(end);
  const auto finish=Clock::now();const auto e1=energy_nj();const auto t1=thread_time();
  const auto after=usage();
  const double elapsed=ms(origin,finish);
  thermal_samples.push_back({elapsed,thermal(),e1});
  auto* activity=[NSMutableArray array];
  double active_begin=0,active_end=elapsed,stall=0,cpu_bg=0;
  bool cpu_bg_valid=true;
  U64 bytes=0,fmas=0;
  for(const auto& job:jobs){
    [activity addObject:job.json()];
    bytes+=job.copied;fmas+=job.fmas;
    active_begin=std::max(active_begin,job.start_ms);active_end=std::min(active_end,job.stop_ms);
    stall=std::max(stall,job.stall);
    if(job.cpu_start>=0 && job.cpu_end>=job.cpu_start)cpu_bg+=job.cpu_end-job.cpu_start;
    else cpu_bg_valid=false;
  }
  auto* sampled=[NSMutableArray array];
  int peak_state=0;
  for(const auto& s:thermal_samples){
    [sampled addObject:@{@"elapsed_ms":@(s.ms),@"thermal_state":state(s.level),
      @"process_energy_mj":mj(e0,s.energy)}];
    peak_state=std::max(peak_state,s.level);
  }
  auto* trace=[NSMutableArray array];
  std::vector<double> ready_times,compute_times,project_times,device_times,wake_times,matched;
  double worst=0;unsigned degraded=0;
  for(int i=0;i<o.frames;++i){
    auto& y=rows[i];const auto& p=y.projection;
    for(std::size_t j=0;j<hop;++j){
      const auto pos=i*hop+j;
      const double err=std::abs(double(waveform[pos])-in.reference[pos]);
      check(std::isfinite(err),"non-finite audio");y.err=std::max(y.err,err);
    }
    worst=std::max(worst,y.err);
    ready_times.push_back(y.ready_ms);wake_times.push_back(y.wake_ms);compute_times.push_back(y.compute_us);
    y.covered=(i+1)*10.+y.wake_ms>=active_begin && i*10.+y.ready_ms<=active_end;
    if(!p.degraded && p.executed==path.index){
      project_times.push_back(p.elapsed_us);
      if(y.covered)matched.push_back(p.elapsed_us);
      if(p.hardware_us>0)device_times.push_back(p.hardware_us);
    }else ++degraded;
    [trace addObject:@{@"frame":@(i),@"ready_ms":@(y.ready_ms),@"compute_us":@(y.compute_us),
      @"wake_lag_ms":@(y.wake_ms),@"max_abs":@(y.err),@"pressure_covered":@(y.covered),
      @"actual":@(p.executed),@"degraded":@(p.degraded),@"projection_us":@(p.elapsed_us),
      @"hardware_us":@(p.hardware_us),@"decision_us":@(p.decision_us),@"copy_bytes":@(p.copy_bytes)}];
  }
  const bool valid=worst<=tolerance && !degraded && !matched.empty() &&
                    (!load.workers || (load.bytes?bytes>0:fmas>0));
  const auto total=router->totals();
  check(total.decisions==unsigned(o.frames),"wrong projection count");
  [d addEntriesFromDictionary:@{@"complete":@YES,@"valid":@(valid),@"accuracy_pass":@(worst<=tolerance),
    @"max_abs":@(worst),@"degraded":@(degraded),@"timely":@(timely),@"missed":@(o.frames-timely),
    @"ready_ms":distribution(ready_times),@"compute_us":distribution(compute_times),
    @"projection_us":distribution(project_times),@"covered_projection_us":distribution(matched),
    @"wake_lag_ms":distribution(wake_times),@"gpu_timestamp_us":distribution(device_times),
    @"elapsed_ms":@(elapsed),@"foreground_thread_cpu_ms":cpu_time(t0,t1),
    @"pressure_threads_cpu_ms":cpu_bg_valid?(id)@(cpu_bg):(id)NSNull.null,
    @"process_cpu_ms":@(after.user-before.user+after.system-before.system),
    @"process_energy_mj":mj(e0,e1),@"peak_thermal_state":state(peak_state),@"samples":sampled,
    @"max_no_progress_ms":@(stall),@"read_write_bytes":@(bytes),@"compute_fma":@(fmas),
    @"read_write_gb_s":@(bytes/(elapsed*1e6)),@"compute_gfma_s":@(fmas/(elapsed*1e6)),
    @"activity":activity,@"trace":trace,@"output_sha256":digest(waveform),
    @"decision_us":@(total.decision_us/o.frames),@"copy_bytes":@(total.copy_bytes)}];
  if(!valid)d[@"reason"]=worst>tolerance?@"accuracy":degraded?@"path_degraded":@"no_matched_activity";
  return d;
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool {
    try{
      Options opts(argc,argv);
      auto m=HushModel::load(argv[1]);
      Input in(opts,m,read_wav_mono16(argv[2]),read_wav_mono16(argv[3]));
      auto router=std::make_shared<ProjectionRouter>(m);
      struct Cell {unsigned l,p;};
      std::vector<Cell> cells;
      for(unsigned i=0;i<std::size(loads);++i)
        for(unsigned j=0;j<std::size(paths);++j)cells.push_back({i,(i+j)%4});
      auto* runs=[NSMutableArray array];auto* profiles=[NSMutableArray array];
      for(const auto& p:router->profiles())
        [profiles addObject:@{@"eligible":@(p.eligible),@"preference":@(p.preference.c_str()),
          @"reason":@(p.reason.c_str()),@"max_abs":@(p.worst_error)}];
      const auto begin=Clock::now();
      for(int round=0;round<opts.rounds;++round){
        int index=0;
        for(const auto& c:cells)@autoreleasepool {
          auto& path=paths[c.p];auto& load=loads[c.l];
          auto* r=trial(m,in,opts,path,load,router,round+1,index++);
          [runs addObject:r];
          std::cerr<<round+1<<" "<<path.name<<" "<<load.label<<" x"<<load.workers
                   <<" p99="<<[r[@"ready_ms"][@"p99"] doubleValue]
                   <<" coverage="<<[r[@"covered_projection_us"][@"n"] intValue]
                   <<" valid="<<[r[@"valid"] boolValue]<<'\n';
        }
        std::reverse(cells.begin(),cells.end());
      }
      NSMutableDictionary* result=[@{@"mode":@"hush_pressure",@"device":sysinfo("machdep.cpu.brand_string"),
        @"os":sysinfo("kern.osproductversion"),@"rounds":@(opts.rounds),@"frames":@(opts.frames),
        @"warmup":@(opts.warmup),@"duration_ms":@(ms(begin,Clock::now())),@"tolerance":@(tolerance),
        @"sample_rate":@16000,@"hop":@160,@"deadline_ms":@30,@"profiles":profiles,
        @"input_sha256":digest(in.mix),@"scalar_output_sha256":digest(in.reference),@"runs":runs,
        @"scope":@"A fixed DF projection plus tanh on a live Hush cadence. Logical software bytes include reads and writes. Cache behavior, frequency, scheduling and thermal state may also affect latency. The counters cannot establish physical DRAM traffic or causation. Process energy includes pressure workers. Thermal values are system categories, not temperatures."} mutableCopy];
      if(@available(macOS 12.0,*))result[@"low_power_mode"]=@(NSProcessInfo.processInfo.lowPowerModeEnabled);
      NSData* json=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nil];
      check(json,"JSON serialization failed");
      std::cout.write(static_cast<const char*>(json.bytes),json.length)<<'\n';
      return 0;
    }catch(const std::exception& e){std::cerr<<"voiceflow_pressure: "<<e.what()<<'\n';return 1;}
  }
}
