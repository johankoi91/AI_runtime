#include <mach/mach_time.h>
#include "ioreport.h"
#include <thread>
#ifdef HUSH_COUNTER_LIST
int main(){
  @autoreleasepool {
    hush_metrics::Counters counters;
    counters.list();
    NSLog(@"%@",counters.metadata());
    for(int i=0;i<2;++i){
      auto start=counters.sample();
      std::this_thread::sleep_for(std::chrono::milliseconds(1100));
      auto stop=counters.sample();
      NSLog(@"%@",counters.delta(start,stop));
    }
  }
}
#else
#import <Metal/Metal.h>
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/hush_device_projection.h"
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <libproc.h>
#include <pthread.h>
#include <atomic>
#include <cstring>
#include <random>
#include <unistd.h>

namespace {
using U64=std::uint64_t;
using hush_metrics::Counters;
constexpr unsigned MiB=1u<<20;
constexpr unsigned frames=40;
constexpr unsigned repeats=32;

// XNU bsd/sys/proc_info_private.h, PROC_PIDTHREADCOUNTS (34). Optional.
// proc_pidinfo returns counters for our calling thread per performance level.
// Reject unfamiliar layouts. No direct syscall, frequency controls or PMU writes.
struct Levels {
  struct Level { U64 instructions,cycles,user,system,energy; };
  std::uint16_t n=0,pad=0;
  std::uint32_t reserved=0;
  Level level[8]{};
  static Levels sample(){
    static const unsigned levels=[]{
      unsigned n=0; size_t len=sizeof(n);
      return sysctlbyname("hw.nperflevels",&n,&len,nullptr,0)?0:n;
    }();
    static thread_local const auto tid=[]{
      uint64_t t=0;
      pthread_threadid_np(nullptr,&t);
      return t;
    }();
    Levels result{};
    if(tid && levels && levels<=8){
      int size=8+int(levels*sizeof(Level));
      if(proc_pidinfo(getpid(),34,tid,&result,size)!=size || result.n!=levels)return {};
    }
    return result;
  }
  NSArray* until(const Levels& end)const{
    auto* a=[NSMutableArray array];
    if(n!=end.n)return a;
    mach_timebase_info_data_t tb{};mach_timebase_info(&tb);
    for(unsigned i=0;i<n;++i){
      const auto& x=level[i]; const auto& y=end.level[i];
      if(y.cycles<x.cycles || y.instructions<x.instructions || y.user<x.user || y.system<x.system)
        return @[];
      const double ns=double(y.user-x.user+y.system-x.system)*tb.numer/tb.denom;
      [a addObject:@{@"level":@(i),@"instructions":@(y.instructions-x.instructions),
         @"cycles":@(y.cycles-x.cycles),@"active_ns":@(ns)}];
    }
    return a;
  }
};

NSDictionary* memory(NSString* phase,id<MTLDevice> gpu){
  task_vm_info_data_t vm{};
  mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
  check(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&count)==KERN_SUCCESS &&
        count>=TASK_VM_INFO_REV3_COUNT,"missing VM ledgers");
  malloc_statistics_t heap{};malloc_zone_statistics(nullptr,&heap);
  return @{@"phase":phase,@"phys_footprint":@(vm.phys_footprint),@"peak":@(vm.ledger_phys_footprint_peak),
    @"resident":@(vm.resident_size),@"virtual":@(vm.virtual_size),@"internal":@(vm.internal),
    @"external":@(vm.external),@"device":@(vm.device),@"reusable":@(vm.reusable),
    @"compressed":@(vm.compressed),@"graphics":@(vm.ledger_tag_graphics_footprint),
    @"graphics_compressed":@(vm.ledger_tag_graphics_footprint_compressed),
    @"graphics_excluded":@(vm.ledger_tag_graphics_nofootprint),
    @"neural":@(vm.ledger_tag_neural_footprint),
    @"neural_compressed":@(vm.ledger_tag_neural_footprint_compressed),
    @"neural_excluded":@(vm.ledger_tag_neural_nofootprint),
    @"heap_in_use":@(heap.size_in_use),@"heap_reserved":@(heap.size_allocated),
    @"metal_allocated":@(gpu.currentAllocatedSize)};
}

struct Session {
  HushStreamSession model;
  MemoryPool pool;
  const Backend& cpu;
  Session(const HushModel& m,const Backend& c):model(m,c),cpu(c){}
  AudioFrame run(const AudioFrame& frame){
    pool.reset();
    return model.process_audio(frame,"feat_erb","feat_spec","m",cpu,pool);
  }
};

NSDictionary* allocation(const HushModel& m,const AudioFrame& pcm,id<MTLDevice> gpu,
                         NSMutableArray* phases){
  PlannedCPU backend;
  auto* paths=[NSMutableArray array];
  U64 bytes=0;
  for(const auto* graph:{&m.encoder,&m.erb_decoder,&m.df_decoder})
    for(const auto& w:graph->initializers)bytes+=w.values.size()*sizeof(float);
  auto plan=HushPlan::compile(m);
  check(bool(plan),"Hush topology");
  const auto workspace=plan->workspace_bytes();plan.reset();
  auto* sessions=[NSMutableArray array];
  {
    std::vector<std::unique_ptr<Session>> all;
    for(int count:{1,8,32}){
      while(int(all.size())<count)all.emplace_back(std::make_unique<Session>(m,backend));
      for(int step=0;step<16;++step)
        for(auto& s:all)check(s->run(pcm).sample_count()==hop,"session warmup");
      U64 peak=0,chunks=0;
      for(auto& s:all){peak+=s->pool.peak_bytes();chunks+=s->pool.chunk_count();}
      [phases addObject:memory([NSString stringWithFormat:@"cpu_%d",count],gpu)];
      [sessions addObject:@{@"streams":@(count),@"workspace":@(workspace*count),
                             @"pool_peak_sum":@(peak),@"pool_chunks":@(chunks)}];
    }
  }
  [phases addObject:memory(@"cpu_released",gpu)];
  {
    std::vector<std::unique_ptr<HushDeviceProjection>> devices;
    int i=0;
    for(auto path:{ProjectionPath::Metal,ProjectionPath::TensorOps,ProjectionPath::CoreML}){
      NSString* label=@[@"metal",@"tensorops",@"coreml"][i++];
      @autoreleasepool {
        auto& p=devices.emplace_back(std::make_unique<HushDeviceProjection>(m,path));
        ProjectionStats stats{};
        std::array<float,256> x{};
        for(int j=0;j<256;++j)x[j]=.1f*std::sin(.37f*j);
        bool ok=p->available() && p->run(x.data(),nullptr,stats,true);
        [paths addObject:@{@"path":label,@"ran":@(ok),@"reason":@(p->reason().c_str())}];
      }
      [phases addObject:memory(label,gpu)];
    }
  }
  [phases addObject:memory(@"paths_released",gpu)];
  return @{@"fp32_initializer_bytes":@(bytes),@"sessions":sessions,@"projection_probes":paths,
     @"snapshots":phases,@"units":@"bytes",
     @"scope":@"CPU stream counts and cumulative device probes are separate phases. Mach ledgers, heap and Metal allocations overlap. Metal allocated size is not a residency counter."};
}

struct alignas(128) Load {
  std::vector<float> data;
  size_t offset=0;
  double checksum=.02;
  std::atomic<U64> iterations{0};
  std::atomic<unsigned> started{0};
  explicit Load(size_t bytes=0):data(bytes/sizeof(float),.12f){}
  void run(std::stop_token stop){
    constexpr size_t block=8192;
    while(!stop.stop_requested()){
      if(data.empty()){
        for(size_t j=0;j<block;++j)checksum=std::fma(checksum,.9999997,.00000019);
      }else{
        auto* p=data.data()+offset;
        for(size_t j=0;j<block;++j)p[j]=p[j]*.994f+.0013f;
        checksum+=p[iterations%block]*1e-6;
        offset=(offset+block)%data.size();
      }
      if(++iterations==1)started=true;
    }
  }
};

struct Probe {
  std::vector<unsigned char> from=std::vector<unsigned char>(16*MiB,53);
  std::vector<unsigned char> to=std::vector<unsigned char>(16*MiB,0);
  unsigned pos=0;
  double speed(){
    auto* volatile copy=&std::memcpy;
    auto begin=Clock::now();
    copy(to.data()+pos,from.data()+pos,MiB);
    double wall=ms(begin,Clock::now());
    pos=(pos+MiB)%from.size();
    return 2.*MiB/(1e6*std::max(1e-6,wall));
  }
};

struct Condition { const char* load; unsigned workers; size_t bytes; bool paced; };
struct Work {
  Batch input;
  Audio reference;
  NSString* input_sha;
  Probe probe;
  PlannedCPU cpu;
  Session session;
  Counters counters;
  Work(const HushModel& m,const Audio& x,const Audio& y):session(m,cpu){
    check(session.model.uses_static_plan(),"expected HushPlan");
    check(x.size()>16000&&y.size()>16000&&energy(x)>0&&energy(y)>0,"need two clips");
    Signal signal(x,y,frames*hop);input_sha=digest(signal.mix);
    CPUBackend scalar;
    Session oracle(m,scalar);
    for(unsigned i=0;i<=frames;++i){
      Audio block(hop);
      if(i<frames)std::copy_n(signal.mix.data()+i*hop,hop,block.data());
      auto& pcm=input.emplace_back(AudioFrame::mono_16k(std::move(block)));
      auto output=oracle.run(pcm);
      if(i)reference.insert(reference.end(),output.samples().begin(),output.samples().end());
      session.run(pcm);
    }
    check(reference.size()==frames*hop,"scalar reference");
  }

  NSDictionary* cell(Condition c,unsigned round,unsigned order){
    const unsigned copies=c.paced?1:repeats;
    std::vector<double> wall,wake;
    wall.reserve(copies*input.size());wake.reserve(copies*input.size());
    Audio output(copies*reference.size());
    std::vector<Load> jobs(c.workers); // initialized below before starting pressure
    for(auto& j:jobs)j.data.resize(c.bytes/sizeof(float),.12f);
    std::vector<std::jthread> threads;
    for(auto& j:jobs)
      threads.emplace_back([&j](std::stop_token stop){j.run(stop);});
    for(auto& j:jobs)while(!j.started)std::this_thread::yield();
    std::this_thread::sleep_for(35ms);

    // Probe in the preceding interval only. The measured audio thread never
    // waits for a producer, copies a probe block or queries device counters.
    std::array<double,6> speed{};
    auto t0=counters.sample();
    for(int tick=0;tick<2;++tick){
      std::this_thread::sleep_for(100ms);
      for(int k=0;k<3;++k)speed[tick*3+k]=probe.speed();
    }
    auto t1=counters.sample();
    int thermal0=int(NSProcessInfo.processInfo.thermalState);
    // Warm the foreground state and exercise the same work before either cadence.
    session.model.reset();
    for(int i=0;i<12;++i)session.run(input[i]);
    auto progress=[&](){
      U64 total=0;
      for(auto& j:jobs)total+=j.iterations.load(std::memory_order_relaxed);
      return total;
    };
    auto start=counters.sample();
    auto first_blocks=progress();
    auto active=Levels::sample();
    const auto origin=Clock::now();
    for(unsigned pass=0;pass<copies;++pass){
      session.model.reset();
      for(unsigned i=0;i<input.size();++i){
        auto release=origin+i*step;
        if(c.paced && i)std::this_thread::sleep_until(release);
        auto begin=Clock::now();
        auto y=session.run(input[i]);
        auto stop=Clock::now();
        wall.push_back(ms(begin,stop)*1000);
        if(c.paced)wake.push_back(ms(release,begin)*1000);
        if(i)std::copy_n(y.samples().begin(),hop,output.data()+(pass*frames+i-1)*hop);
      }
    }
    auto done=Levels::sample();
    auto last_blocks=progress();
    auto elapsed=ms(origin,Clock::now());
    auto end=counters.sample();
    int thermal1=int(NSProcessInfo.processInfo.thermalState);
    for(auto& worker:threads)worker.request_stop();
    for(auto& worker:threads)worker.join();
    double worst=0,checksum=0;
    for(size_t i=0;i<output.size();++i){
      double err=std::abs(double(output[i])-reference[i%reference.size()]);
      check(std::isfinite(err)&&err<=tolerance,"audio error");
      worst=std::max(worst,err);
    }
    U64 blocks=0;
    for(auto& j:jobs){check(j.iterations>1,"worker stalled");blocks+=j.iterations;checksum+=j.checksum;}
    auto numbers=[](const auto& values){
      NSMutableArray* a=[NSMutableArray arrayWithCapacity:values.size()];
      for(auto x:values)[a addObject:@(x)];
      return a;
    };
    auto logical=c.bytes?(last_blocks-first_blocks)*8192*2*sizeof(float):0;
    auto unix_end=NSDate.date.timeIntervalSince1970;
    return @{@"round":@(round),@"order":@(order),@"load":@(c.load),@"threads":@(c.workers),
      @"working_set_each":@(c.bytes),@"cadence":c.paced?@"paced":@"hot",
      @"passes":@(copies),@"wall_us":numbers(wall),@"wake_us":numbers(wake),
      @"interval_ms":@(elapsed),@"worker_logical_bytes":@(logical),
      @"end_unix":@(unix_end - ms(end.time,Clock::now())/1e3),
      @"start_unix":@(unix_end - ms(origin,Clock::now())/1e3),
      @"worker_blocks":@(blocks),@"worker_check":@(checksum),@"max_abs":@(worst),
      @"thermal_before":@(thermal0),@"thermal_after":@(thermal1),
      @"probe_gbs":numbers(speed),@"ahead":counters.delta(t0,t1),@"during":counters.delta(start,end),
      @"foreground":active.until(done),@"output_sha256":digest(output)};
  }
};
}

int main(int argc,char** argv){
  @autoreleasepool {
    try{
      check(argc==4 || (argc==5 && std::strcmp(argv[4],"--smoke")==0),
            "usage: pressure MODEL A.wav B.wav [--smoke]");
      const unsigned rounds=argc==5?1:6;
      auto gpu=MTLCreateSystemDefaultDevice();
      auto* phases=[NSMutableArray arrayWithObject:memory(@"before_model",gpu)];
      auto model=HushModel::load(argv[1]);
      [phases addObject:memory(@"model_loaded",gpu)];
      auto memory_data=allocation(model,AudioFrame::mono_16k(Audio(hop,.01f)),gpu,phases);
      Work work(model,read_wav_mono16(argv[2]),read_wav_mono16(argv[3]));
      std::vector<Condition> cases;
      for(bool paced:{true,false}){
        cases.push_back({"idle",0,0,paced});
        for(unsigned n:{2,6}){
          cases.push_back({"compute",n,0,paced});
          cases.push_back({"cache",n,64*1024,paced});
          cases.push_back({"stream",n,64*MiB,paced});
        }
      }
      constexpr unsigned seed=5330381;
      std::mt19937 rng(seed);
      auto* results=[NSMutableArray array];
      for(unsigned round=1;round<=rounds;++round){
        std::shuffle(cases.begin(),cases.end(),rng);
        unsigned order=0;
        for(auto c:cases)@autoreleasepool {
          auto row=work.cell(c,round,++order);
          [results addObject:row];
          if(order==1)std::cerr<<"round "<<round<<" / "<<rounds<<" "<<c.load<<" counters "
            <<[row[@"during"][@"raw"] count]<<", active levels "<<[row[@"foreground"] count]<<"\n";
        }
      }
      auto* result=@{@"device":sysinfo("machdep.cpu.brand_string"),@"os":sysinfo("kern.osproductversion"),
        @"input_sha256":work.input_sha,@"reference_sha256":digest(work.reference),
        @"memory":memory_data,@"runs":results,@"seed":@(seed),@"rounds":@(rounds),
        @"counter_inventory":work.counters.metadata(),
        @"hop_ms":@10,@"frames":@(frames),@"hot_repeats":@(repeats),
        @"scope":@"Real HushPlan end to end. DCS totals cover the entire system. The memcpy probe precedes inference. The paced run sleeps between hops. The hot control processes the same clip repeatedly without sleeping. Foreground active rate derives from cycles per scheduled nanosecond."};
      NSData* bytes=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nil];
      check(bytes,"invalid JSON");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
      return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
  }
}
#endif
