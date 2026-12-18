// Paired Hush experiments. Start the pressure process before loading the
// network, run both processes on a common monotonic clock, and never time
// JSON construction, waveform comparisons, or the scalar reference.
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/projection_router.h"

#include <crt_externs.h>
#include <libproc.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <charconv>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string_view>

namespace {
using Policy = ProjectionPolicy;
using Load = ProjectionLoad;
using U64 = std::uint64_t;

struct Mode { const char* name; Policy policy; bool bypass=false; };
constexpr Mode modes[] = {
    {"baseline",Policy::CPU,true}, {"cpu",Policy::CPU}, {"metal",Policy::Metal},
    {"tensorops",Policy::TensorOps}, {"coreml",Policy::CoreML},
    {"queue",Policy::QueueOnly}, {"pressure",Policy::PressureOnly},
    {"no_transfer",Policy::NoTransfer}, {"no_hysteresis",Policy::NoHysteresis},
    {"auto",Policy::Automatic}};

// Input k+1 computes output k. Place every pressure transition halfway
// between the two adjacent nominal compute instants. A delayed wake that
// straddles the real boundary is kept in the trace but excluded from pairs.
constexpr auto phase_offset=5ms;

struct Options {
  unsigned seed=24301, frames=180, rounds=2;
  Options(int argc, char** argv) {
    check(argc>=4,"usage: voiceflow_holdout MODEL A.wav B.wav [--seed N] [--frames N] [--rounds N]");
    for(int i=4;i<argc;i+=2) {
      check(i+1<argc,"missing option value");
      const std::string key=argv[i], text=argv[i+1];
      unsigned n=0;
      const auto r=std::from_chars(text.data(),text.data()+text.size(),n);
      check(r.ec==std::errc{} && r.ptr==text.data()+text.size(),"invalid unsigned option value");
      if(key=="--seed")seed=n;
      else if(key=="--rounds")rounds=n;
      else if(key=="--frames")frames=n;
      else throw std::invalid_argument("unknown option: "+key);
    }
    check(frames>=90 && frames<=3000 && rounds>=1 && rounds<=8,"frames must be 90..3000, rounds 1..8");
  }
};

U64 energy_nj() {
#ifdef RUSAGE_INFO_V6
  rusage_info_v6 info{};
  if(!proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&info)))
    return info.ri_energy_nj;
#endif
  return 0;
}
id delta_mj(U64 a,U64 b) { return a && b>a ? (id)@((b-a)/1e6) : (id)NSNull.null; }
double cpu_ms(Usage a,Usage b) {return b.user-a.user+b.system-a.system;}
struct Memory {
  U64 footprint=0,heap=0;
  static Memory sample() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
    check(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&n)==KERN_SUCCESS &&
          n>=TASK_VM_INFO_REV1_COUNT,"cannot measure physical footprint");
    malloc_statistics_t stat{};
    malloc_zone_statistics(nullptr,&stat);
    return {info.phys_footprint,stat.size_in_use};
  }
  NSDictionary* json() const {return @{@"footprint_bytes":@(footprint),@"heap_in_use_bytes":@(heap)};}
};

using Nanoseconds = std::chrono::nanoseconds;
std::int64_t ticks(Time t) {return std::chrono::duration_cast<Nanoseconds>(t.time_since_epoch()).count();}
Time at(std::int64_t n) {return Time(std::chrono::duration_cast<Clock::duration>(Nanoseconds(n)));}
double micros(Time a,Time b) {return std::chrono::duration<double,std::micro>(b-a).count();}

// Private local child protocol. An immediate level is used only for
// calibration. A measured run gets the entire immutable timeline in advance.
struct Segment { unsigned first=0, end=0, load=0; };
struct Command { int level=0;unsigned count=0;std::int64_t start=0; };
struct PressureResult {
  double start_ms=0,end_ms=0,max_gap_ms=0,checksum=0;
  U64 read_write_bytes=0,fmas=0,iterations=0;
};
struct WorkerUsage {Usage begin{},end{};U64 e0=0,e1=0;};

void transfer(int fd,void* ptr,std::size_t size,bool sending) {
  auto* p=static_cast<unsigned char*>(ptr);
  while(size){
    const auto n=sending?write(fd,p,size):read(fd,p,size);
    if(n<0 && errno==EINTR)continue;
    check(n>0,"pressure process disconnected");
    p+=n;size-=n;
  }
}
template<class T> void send_value(int fd,T value){transfer(fd,&value,sizeof(value),true);}
template<class T> T receive(int fd){T x{};transfer(fd,&x,sizeof(x),false);return x;}
void local_socket(int fd) {
  int yes=1;
  check(!setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&yes,sizeof(yes)),"socket setup failed");
}

struct Work {
  std::vector<float> buffer=std::vector<float>(16*1024*1024,.1f); // 64 MiB
  std::size_t pos=0;
  double v=.07;
  void advance(unsigned load,PressureResult& stats) {
    if(load==1){
      for(int i=0;i<8192;++i)v=std::fma(v,.9999997,.00000019);
      stats.fmas+=8192;
    }else{
      constexpr std::size_t chunk=32768;
      for(std::size_t i=0;i<chunk;++i)buffer[pos+i]=buffer[pos+i]*.994f+.0013f;
      v+=buffer[pos]*.000001;pos=(pos+chunk)%buffer.size();
      stats.read_write_bytes+=2*chunk*sizeof(float);
    }
    ++stats.iterations;
  }
};

int pressure_child(){
  constexpr int fd=STDIN_FILENO;
  local_socket(fd);
  Work worker;
  for(;;){
    const auto cmd=receive<Command>(fd);
    if(cmd.level<0)return 0;
    if(!cmd.count){
      check(cmd.level<=2,"bad calibration pressure");
      PressureResult discard;
      if(cmd.level)worker.advance(cmd.level,discard);
      send_value(fd,cmd.level);
      if(cmd.level){
        pollfd p{fd,POLLIN,0};
        while(poll(&p,1,0)==0)worker.advance(cmd.level,discard);
      }
      continue;
    }
    check(cmd.count<=3000,"pressure schedule too long");
    std::vector<Segment> plan(cmd.count);
    transfer(fd,plan.data(),sizeof(Segment)*plan.size(),false);
    std::vector<PressureResult> results(plan.size());
    const Time origin=at(cmd.start);
    send_value(fd,cmd.level);
    std::this_thread::sleep_until(origin+phase_offset);
    WorkerUsage sample;
    sample.e0=energy_nj();sample.begin=usage();
    for(std::size_t i=0;i<plan.size();++i){
      const auto& s=plan[i];auto& result=results[i];
      check(s.load<=2 && s.end>s.first && s.end<=3000,"bad pressure schedule");
      const auto deadline=origin+phase_offset+std::chrono::milliseconds(10*int(s.end));
      auto prev=Clock::now();result.start_ms=ms(origin,prev);
      if(!s.load)std::this_thread::sleep_until(deadline);
      else {
        while(prev<deadline){
          worker.advance(s.load,result);
          const auto completed=Clock::now();
          result.max_gap_ms=std::max(result.max_gap_ms,ms(prev,completed));
          prev=completed;
        }
      }
      result.end_ms=ms(origin,Clock::now());result.checksum=worker.v;
    }
    sample.end=usage();sample.e1=energy_nj();
    send_value(fd,sample);
    transfer(fd,results.data(),results.size()*sizeof(PressureResult),true);
  }
}

class Pressure {
  int fd=-1;
  pid_t pid=-1;
 public:
  explicit Pressure(char* executable) {
    int pair[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"cannot create pressure process socket");
    posix_spawn_file_actions_t actions;
    check(!posix_spawn_file_actions_init(&actions),"spawn init failed");
    check(!posix_spawn_file_actions_addclose(&actions,pair[0]) &&
          !posix_spawn_file_actions_adddup2(&actions,pair[1],STDIN_FILENO) &&
          !posix_spawn_file_actions_addclose(&actions,pair[1]),"spawn file actions failed");
    char flag[]="--pressure-child";
    char* args[]={executable,flag,nullptr};
    const int status=posix_spawnp(&pid,executable,&actions,nullptr,args,*_NSGetEnviron());
    posix_spawn_file_actions_destroy(&actions);
    close(pair[1]);fd=pair[0];
    if(status){close(fd);throw std::runtime_error("cannot spawn independent pressure process");}
    local_socket(fd);
    set(0);
  }
  Pressure(const Pressure&)=delete;
  Pressure& operator=(const Pressure&)=delete;
  ~Pressure(){
    try{send_value(fd,Command{-1,0,0});}catch(...){}
    close(fd);while(waitpid(pid,nullptr,0)<0 && errno==EINTR){}
  }
  void set(int level) {
    send_value(fd,Command{level,0,0});
    check(receive<int>(fd)==level,"pressure level acknowledgement failed");
  }
  void start(const std::vector<Segment>& plan,Time origin) {
    send_value(fd,Command{3,unsigned(plan.size()),ticks(origin)});
    for(auto s:plan)send_value(fd,s);
    check(receive<int>(fd)==3 && Clock::now()<origin,"pressure worker missed arm time");
  }
  WorkerUsage finish(std::vector<PressureResult>& results){
    auto stats=receive<WorkerUsage>(fd);
    transfer(fd,results.data(),results.size()*sizeof(PressureResult),false);
    return stats;
  }
};

template<class T> NSArray* array_json(const T& v) {
  auto* a=[NSMutableArray array];for(auto n:v)[a addObject:@(n)];return a;
}
struct Corpus {
  Batch inputs;
  Audio signal,reference;
  std::vector<Segment> plan;
  unsigned seed, offset_a,offset_b;
  bool swap;
  std::vector<int> gain;
  Corpus(const HushModel& m,const Audio& a,const Audio& b,const Options& opts,unsigned round)
      : seed(opts.seed+0x9e3779b9U*round),swap(round%2==0) {
    std::mt19937 rng(seed);
    offset_a=rng()%a.size();offset_b=rng()%b.size();
    unsigned first=0,prev=3;
    while(first<opts.frames){
      std::array<unsigned,3> order{0,1,2};
      std::shuffle(order.begin(),order.end(),rng);
      if(order.front()==prev)std::swap(order[0],order[1]);
      for(auto load:order){
        if(first==opts.frames)break;
        unsigned end=std::min(opts.frames,first+unsigned(12+rng()%18));
        plan.push_back({first,end,load});gain.push_back(-int(3+rng()%22));
        first=end;prev=load;
      }
    }
    // The held-out signal never enters calibration. Swap the two source
    // roles and vary phase and gain independently of the feature histories.
    const auto ratio=std::sqrt(swap?energy(b)/energy(a):energy(a)/energy(b));
    double g=ratio*std::pow(10.,gain.front()/20.);
    for(std::size_t i=0;i<plan.size();++i){
      const auto target=ratio*std::pow(10.,gain[i]/20.);
      for(unsigned k=plan[i].first;k<plan[i].end;++k){
        for(std::size_t j=0;j<hop;++j){
          const auto t=k*hop+j;
          const double x=a[(offset_a+t)%a.size()],y=b[(offset_b+t)%b.size()];
          const double w=g+(target-g)*(j+1)/hop;
          signal.push_back(float(swap?y+w*x:x+w*y));
        }
        g=target;
      }
    }
    float peak=0;
    for(float x:signal)peak=std::max(peak,std::abs(x));
    for(auto& x:signal)x*=std::min(1.f,.9f/std::max(peak,1e-6f));
    CPUBackend scalar;HushStreamSession reference_stream(m,scalar);MemoryPool pool;
    for(unsigned i=0;i<=opts.frames;++i){
      Audio x(hop);
      if(i<opts.frames)std::copy_n(signal.data()+hop*i,hop,x.data());
      inputs.push_back(AudioFrame::mono_16k(std::move(x)));pool.reset();
      auto y=reference_stream.process_audio(inputs.back(),"feat_erb","feat_spec","m",scalar,pool);
      if(i)reference.insert(reference.end(),y.samples().begin(),y.samples().end());
    }
    check(reference.size()==signal.size(),"incomplete scalar oracle");
  }
};

struct Frame {
  ProjectionRecord r;
  unsigned segment=0;
  double ready=0,start=0,cost=0,abs=0;
};
struct Trial {
  Mode mode;
  std::vector<Frame> frames;
  std::vector<PressureResult> activity;
  ProjectionTotals totals;
  WorkerUsage worker;
  Memory start{},peak{},end{};
  double cpu=0,wall=0,max_error=0,ready_p99=0;
  U64 e0=0,e1=0;
  unsigned timely=0;
  NSString* hash=nil;
  std::string failure;
  explicit Trial(Mode m):mode(m){}
  bool valid()const{return failure.empty() && max_error<=tolerance;}
  bool covered(std::size_t i)const{
    const auto& f=frames.at(i);
    const auto& phase=activity.at(f.segment);
    return phase.start_ms<=10.*i+f.start && 10.*i+f.ready<=phase.end_ms;
  }
};

void run(Trial& result,const Corpus& x,const HushModel& m,
         const std::shared_ptr<ProjectionRouter>& router,Pressure& pressure){
  const auto mode=result.mode;
  const unsigned count=unsigned(x.inputs.size()-1);
  PlannedCPU cpu(mode.bypass?nullptr:router);
  HushStreamSession session(m,cpu);MemoryPool pool;
  check(session.uses_static_plan(),"holdout requires the verified HushPlan");
  auto process=[&](const AudioFrame& f){
    pool.reset();return session.process_audio(f,"feat_erb","feat_spec","m",cpu,pool);
  };
  router->set_policy(Policy::CPU);router->set_load(Load::Alone);
  auto silence=AudioFrame::mono_16k(Audio(hop,0));
  for(int i=0;i<6;++i)process(silence);
  session.reset();router->set_policy(mode.policy);router->reset_learning();
  Audio output(x.signal.size());
  result.frames.resize(count);result.activity.resize(x.plan.size());
  auto& rows=result.frames;
  result.start=result.peak=Memory::sample();
  // A 30 ms arming lead is outside the captured audio and energy windows.
  const auto origin=Clock::now()+30ms;
  pressure.start(x.plan,origin);
  std::this_thread::sleep_until(origin);
  const auto before=usage();
  result.e0=energy_nj();
  try {
    std::size_t stage=0;
    router->set_load(Load(x.plan.front().load));
    process(x.inputs.front()); // first analysis frame primes the overlap
    router->clear_totals();
    for(unsigned i=0;i<count;++i){
      @autoreleasepool {
        const auto release=origin+int(i)*step;
        if(i==x.plan[stage].end){
          ++stage;router->set_load(Load(x.plan[stage].load));
        }
        std::this_thread::sleep_until(release+step);
        Frame& f=rows[i];f.segment=unsigned(stage);
        auto begin=Clock::now();
        auto y=process(x.inputs[i+1]);
        auto ready=Clock::now();
        f.start=ms(release,begin);f.ready=ms(release,ready);f.cost=micros(begin,ready);
        result.timely+=ready<=release+budget;
        if(!mode.bypass)f.r=router->totals().last;
        check(y.sample_count()==hop,"wrong result length");
        std::copy_n(y.samples().begin(),hop,output.data()+i*hop);
        if(i%25==0){
          auto mem=Memory::sample();
          result.peak.footprint=std::max(mem.footprint,result.peak.footprint);
          result.peak.heap=std::max(mem.heap,result.peak.heap);
        }
      }
    }
  } catch(const std::exception& e) {result.failure=e.what();}
  result.wall=ms(origin,Clock::now());result.e1=energy_nj();
  result.cpu=cpu_ms(before,usage());
  result.end=Memory::sample();
  result.peak.footprint=std::max(result.peak.footprint,result.end.footprint);
  result.peak.heap=std::max(result.peak.heap,result.end.heap);
  result.worker=pressure.finish(result.activity);
  if(!result.failure.empty())return;
  result.totals=router->totals();
  if(mode.bypass)result.totals.routes[0]=count;
  else check(result.totals.decisions==count,"projection count");
  result.hash=digest(output);
  std::vector<double> latency;latency.reserve(count);
  for(unsigned i=0;i<count;++i){
    Frame& f=rows[i];
    for(unsigned j=0;j<hop;++j){
      const auto k=i*hop+j;
      check(std::isfinite(output[k]) && std::isfinite(x.reference[k]),"invalid PCM");
      f.abs=std::max(f.abs,std::abs(double(output[k])-x.reference[k]));
    }
    result.max_error=std::max(result.max_error,f.abs);latency.push_back(f.ready);
  }
  std::sort(latency.begin(),latency.end());result.ready_p99=latency[(count*99+99)/100-1];
}

// Use fixed-route replays of exactly the same frame/load as paired estimates.
// A rejected, inaccurate or degraded fixed route has no counterfactual value.
using Controls=std::array<const Trial*,4>;
std::optional<double> fixed(const Controls& controls,unsigned path,std::size_t i){
  const auto* t=controls.at(path);
  if(!t || !t->valid() || !t->covered(i))return {};
  const auto& r=t->frames.at(i).r;
  if(r.degraded || r.executed!=path)return {};
  return r.elapsed_us;
}
NSDictionary* report(const Trial& t,const Corpus& corpus,const Controls& controls,const Trial& no_gate) {
  const auto n=t.frames.size();
  NSMutableDictionary* d=[@{@"policy":@(t.mode.name),@"complete":@(t.failure.empty()),
    @"accuracy_pass":@(t.valid()),@"reason":@(t.failure.c_str()),@"frames":@(n),
    @"completed_by_deadline":@(t.timely),@"missed_or_unfinished":@(n-t.timely),
    @"foreground_cpu_ms":@(t.cpu),@"wall_ms":@(t.wall),
    @"foreground_energy_mj":delta_mj(t.e0,t.e1),
    @"pressure_cpu_ms":@(cpu_ms(t.worker.begin,t.worker.end)),
    @"pressure_energy_mj":delta_mj(t.worker.e0,t.worker.e1),
    @"memory_start":t.start.json(),@"memory_sampled_peak":t.peak.json(),@"memory_end":t.end.json()} mutableCopy];
  if(!t.failure.empty())return d;
  auto* load=[NSMutableArray array];
  for(std::size_t i=0;i<t.activity.size();++i){
    const auto& a=t.activity[i];const auto& s=corpus.plan[i];
    double sec=std::max(0.,a.end_ms-a.start_ms)/1e3;
    [load addObject:@{@"first":@(s.first),@"end":@(s.end),@"load":@(s.load),
      @"gain_db":@(corpus.gain[i]),@"start_ms":@(a.start_ms),@"end_ms":@(a.end_ms),
      @"read_write_bytes":@(a.read_write_bytes),@"fma":@(a.fmas),@"iterations":@(a.iterations),
      @"read_write_gb_s":@(sec>0?a.read_write_bytes/sec/1e9:0),
      @"max_no_progress_ms":@(a.max_gap_ms),@"checksum":@(a.checksum)}];
  }
  double error_sum=0,regret=0,delta=0,transition=0,handoff=0;
  unsigned candidates=0,compared=0,matched=0,changed=0,worse=0;
  auto* trace=[NSMutableArray array];
  for(std::size_t i=0;i<n;++i){
    const auto& f=t.frames[i];const auto& r=f.r;
    NSMutableDictionary* row=[@{@"frame":@(i),@"segment":@(f.segment),
      @"start_ms":@(f.start),@"ready_ms":@(f.ready),@"compute_us":@(f.cost),
      @"pressure_covered":@(t.covered(i)),@"max_abs":@(f.abs)} mutableCopy];
    if(!t.mode.bypass){
      row[@"executed"]=@(r.executed);row[@"requested"]=@(r.requested);
      row[@"profile_load"]=@(r.load);row[@"degraded"]=@(r.degraded);row[@"held"]=@(r.held);
      row[@"forecast_us"]=array_json(r.forecast);row[@"elapsed_us"]=@(r.elapsed_us);
      row[@"decision_us"]=@(r.decision_us);row[@"handoff_us"]=@(r.handoff_us);
      row[@"transition_us"]=@(r.transition_us);row[@"copy_bytes"]=@(r.copy_bytes);
      row[@"hardware_us"]=@(r.hardware_us);transition+=r.transition_us;handoff+=r.handoff_us;
      if(!r.degraded && t.valid()) {
        ++candidates;error_sum+=std::abs(r.forecast[r.executed]-r.elapsed_us);
        const auto chosen=fixed(controls,r.executed,i);
        double best=std::numeric_limits<double>::infinity();unsigned eligible=0;
        for(unsigned p=0;p<4;p++)if(auto v=fixed(controls,p,i)){
          if(r.forecast[p]>=0){best=std::min(best,*v);++eligible;}
        }
        if(t.covered(i) && chosen && eligible>=2){
          ++compared;regret+=*chosen-best;worse+=*chosen>best;
          row[@"paired_regret_us"]=@(*chosen-best);
          if(no_gate.valid() && no_gate.covered(i) && !no_gate.frames[i].r.degraded){
            unsigned ref=no_gate.frames[i].r.executed;
            if(auto v=fixed(controls,ref,i)){
              ++matched;changed+=ref!=r.executed;delta+=*chosen-*v;
              row[@"paired_delta_vs_no_hysteresis_us"]=@(*chosen-*v);
            }
          }
        }
      }
    }
    [trace addObject:row];
  }
  const auto& b=t.totals;
  [d addEntriesFromDictionary:@{@"phases":load,@"trace":trace,@"output_sha256":t.hash,
    @"max_abs":@(t.max_error),@"ready_p99_ms":@(t.ready_p99),@"cpu_ms_per_audio_s":@(t.cpu/(n*.01)),
    @"routes":array_json(b.routes),@"switches":@(b.switches),@"degraded":@(b.degraded),
    @"held":@(b.held),@"decision_us":@(b.decision_us/n),@"projection_us":@(b.execution_us/n),
    @"handoff_us":@(handoff/n),@"predicted_transition_us":@(transition/n),@"copy_bytes":@(b.copy_bytes),
    @"prediction_samples":@(candidates),@"prediction_mae_us":candidates?(id)@(error_sum/candidates):(id)NSNull.null,
    @"paired_samples":@(compared),@"paired_slower":@(worse),
    @"paired_regret_us":compared?(id)@(regret/compared):(id)NSNull.null,
    @"pairs_vs_no_hysteresis":@(matched),@"changed_vs_no_hysteresis":@(changed),
    @"paired_delta_vs_no_hysteresis_us":matched?(id)@(delta/matched):(id)NSNull.null}];
  return d;
}

NSDictionary* run_all(int argc,char** argv){
  Options opts(argc,argv);Pressure pressure(argv[0]);
  auto model=HushModel::load(argv[1]);
  auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
  check(a.size()>=16000 && b.size()>=16000 && energy(a)>0 && energy(b)>0,"invalid speech sources");
  const auto cold=Memory::sample();
  auto router=std::make_shared<ProjectionRouter>(model);
  const auto loaded=Memory::sample();
  for(unsigned mode:{1u,2u}){
    pressure.set(int(mode));std::this_thread::sleep_for(25ms);
    router->calibrate(Load(mode));pressure.set(0);
  }
  const auto calibrated=Memory::sample();
  auto* profiles=[NSMutableArray array];
  for(const auto& p:router->profiles())
    [profiles addObject:@{@"eligible":@(p.eligible),@"reason":@(p.reason.c_str()),
      @"cold_us":@(p.cold_us),@"median_us":array_json(p.median_us),
      @"copied_us":array_json(p.copied_us),@"worst_error":@(p.worst_error)}];
  auto* rounds=[NSMutableArray array];
  std::vector<Mode> order(std::begin(modes),std::end(modes));
  for(unsigned repeat=0;repeat<opts.rounds;++repeat) {
    @autoreleasepool {
      Corpus sound(model,a,b,opts,repeat);
      std::vector<Trial> trials;trials.reserve(order.size());
      for(auto mode:order){
        @autoreleasepool {
          trials.emplace_back(mode);auto& t=trials.back();
          run(t,sound,model,router,pressure);
          std::cerr<<"round "<<repeat+1<<" "<<mode.name<<" cpu="<<t.cpu
                   <<" timely="<<t.timely<<"/"<<opts.frames<<" max_abs="<<t.max_error
                   <<" failure="<<t.failure<<"\n";
        }
      }
      Controls controls{};const Trial* no_gate=nullptr;
      for(const auto& t:trials)if(!t.mode.bypass){
        if(t.mode.policy>=Policy::CPU && t.mode.policy<=Policy::CoreML)
          controls[unsigned(t.mode.policy)-unsigned(Policy::CPU)]=&t;
        if(t.mode.policy==Policy::NoHysteresis)no_gate=&t;
      }
      check(no_gate,"missing no-hysteresis control");
      auto* runs=[NSMutableArray array];
      for(const auto& t:trials)[runs addObject:report(t,sound,controls,*no_gate)];
      [rounds addObject:@{@"round":@(repeat+1),@"seed":@(sound.seed),@"main":sound.swap?@"B":@"A",
        @"offset_a":@(sound.offset_a),@"offset_b":@(sound.offset_b),
        @"input_sha256":digest(sound.signal),@"reference_sha256":digest(sound.reference),@"runs":runs}];
      std::reverse(order.begin(),order.end());
    }
  }
  return @{@"mode":@"projection_holdout",@"device":sysinfo("machdep.cpu.brand_string"),
    @"os":sysinfo("kern.osproductversion"),@"seed":@(opts.seed),@"frames":@(opts.frames),
    @"rounds":@(opts.rounds),@"budget_ms":@30,@"hop":@160,@"rate":@16000,@"tolerance":@(tolerance),
    @"pressure_offset_ms":@(phase_offset.count()),
    @"memory_before_router":cold.json(),@"memory_loaded":loaded.json(),@"memory_calibrated":calibrated.json(),
    @"profiles":profiles,@"holdouts":rounds,
    @"scope":@"One real Hush session, controls share each held-out input and planned pressure timeline. Fresh learning state per strategy. Pressure is a separate timed process. Its logical read/write volume is a proxy. Energy is attributed per process. Completion means software readiness. Paired regret uses independent eligible fixed-path timings on corresponding frames, so it includes timing noise. Memory samples include the process, trace buffers and device resources."};
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool {
    try{
      if(argc==2 && std::string_view(argv[1])=="--pressure-child")return pressure_child();
      auto* result=run_all(argc,argv);
      NSError* error=nil;
      NSData* data=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:&error];
      if(!data)throw std::runtime_error(error.localizedDescription.UTF8String);
      std::cout.write(static_cast<const char*>(data.bytes),data.length)<<'\n';
      return 0;
    }catch(const std::exception& e){
      std::cerr<<"voiceflow_holdout: "<<e.what()<<'\n';
      return 1;
    }
  }
}
