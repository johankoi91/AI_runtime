// Two independently paced software clocks. Each VoiceStream remains serialized
// under its own short I/O lock. No clock waits for the other to advance.
#include "voiceflow_bench.h"
#include "runtime/hush_plan.h"
#include "runtime/voice_admission.h"
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <libproc.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdio>
#include <deque>
#include <mutex>
#include <sstream>

namespace {
constexpr int slots = 12, observation_slots = 64;
constexpr auto batch_plan = 8;
using Count = std::uint64_t;

struct Options {
  int streams=8, seconds=10, workers=4, interval=100;
  bool energy=false, precise=false, adaptive=false;
  std::string scenario="steady", trace, id;
  Options(int argc, char** argv) {
    check(argc>=4,
        "usage: voiceflow_realtime MODEL A.wav B.wav [--streams N] [--seconds N] [--workers N] "
        "[--scenario steady|stall40|stall80|gap] [--background-ms N] [--trace FILE.jsonl] [--run-id ID] "
        "[--energy] [--precise-clock] [--adaptive-workers]");
    for (int i=4; i<argc; ++i) {
      std::string key=argv[i];
      if(key=="--energy"){energy=true;continue;}
      if(key=="--precise-clock"){precise=true;continue;}
      if(key=="--adaptive-workers"){adaptive=true;continue;}
      check(i+1<argc,"missing option value");
      std::string value=argv[++i];
      auto parse=[&] {
        int n=0;
        const auto end=value.data()+value.size();
        auto r=std::from_chars(value.data(),end,n);
        check(r.ec==std::errc{} && r.ptr==end, "expected integer option");
        return n;
      };
      if (key=="--streams") streams=parse();
      else if (key=="--workers") workers=parse();
      else if (key=="--seconds") seconds=parse();
      else if (key=="--background-ms") interval=parse();
      else if (key=="--scenario") scenario=value;
      else if (key=="--run-id") id=value;
      else if (key=="--trace") trace=value;
      else throw std::invalid_argument("unknown option: "+key);
    }
    check(streams>=1 && streams<=384 && workers>=1 && workers<=128, "invalid concurrency");
    check(seconds>=1 && seconds<=86400 && interval>=0 && interval<=3600000, "invalid duration or interval");
    check(scenario=="steady" || scenario=="stall40" || scenario=="stall80" || scenario=="gap",
          "invalid scenario");
    if (id.empty()) id=NSUUID.UUID.UUIDString.UTF8String;
    check(id.size()<=128 && id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")==std::string::npos,
          "run ID must be an ASCII identifier");
  }
  int ticks() const {return seconds*100;}
  int stall() const {return scenario=="gap"?200:scenario=="stall80"?80:scenario=="stall40"?40:0;}
};

// Task-attributed cumulative energy from Darwin. Do not substitute billing
// counters, a CPU-time model, or a whole-machine power sample if unavailable.
std::optional<Count> process_energy(bool requested){
#ifdef RUSAGE_INFO_V6
  if(requested){
    rusage_info_v6 info{};
    if(proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&info))==0)
      return info.ri_energy_nj;
  }
#else
  (void)requested;
#endif
  return std::nullopt;
}

struct Memory {
  Count footprint, rss;
  static Memory read() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
    check(task_info(mach_task_self(), TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&n)==KERN_SUCCESS,
          "cannot sample process footprint");
    return {info.phys_footprint, info.resident_size};
  }
};

// Bounded memory even for hour-long recordings. Quantiles are nearest-rank
// upper bounds in 10 us buckets, with max as a conservative overflow bound.
struct Distribution {
  std::array<Count,16385> bins{};
  Count count=0;
  double sum=0,peak=0;
  void add(double value) {
    check(std::isfinite(value)&&value>=-.001, "invalid timing");
    value=std::max(0.,value);
    ++bins[std::min<std::size_t>(bins.size()-1,static_cast<std::size_t>(std::ceil(value*100)))];
    ++count;sum+=value;peak=std::max(peak,value);
  }
  double percentile(unsigned pct) const {
    Count rank=(count*pct+99)/100;
    for (std::size_t i=0;i+1<bins.size();++i) {
      if (bins[i]>=rank) return std::min(peak,i*.01);
      rank-=bins[i];
    }
    return peak;
  }
  id json() const {
    if (!count) return [NSNull null];
    return @{@"n":@(count),@"mean":@(sum/count),@"p50":@(percentile(50)),
             @"p95":@(percentile(95)),@"p99":@(percentile(99)),@"max":@(peak),
             @"overflow":@(bins.back())};
  }
};

// Clock::time_point and absolute Mach ticks need not have the same epoch or
// unit. Convert a *remaining* interval on each wake, rounding upward. Always
// re-read the audio clock, including after interruption or fallback.
struct Pacer {
  mach_timebase_info_data_t base{};
  Distribution wake;
  bool use_mach;
  Count fallbacks=0,interruptions=0;
  double thread_ms=0;
  explicit Pacer(bool precise):use_mach(precise) {
    if(precise&&(mach_timebase_info(&base)!=KERN_SUCCESS||!base.numer||!base.denom)){
      use_mach=false;++fallbacks;
    }
  }
  static double cpu(){
    struct timespec ts{};
    check(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)==0,"cannot measure pacer CPU time");
    return ts.tv_sec*1000.+ts.tv_nsec/1e6;
  }
  void until(Time deadline){
    for(;;){
      const auto anchor=use_mach?mach_absolute_time():0;
      const auto now=Clock::now();
      if(now>=deadline){wake.add(ms(deadline,now));return;}
      if(!use_mach){std::this_thread::sleep_until(deadline);continue;}
      const auto ns=std::chrono::ceil<std::chrono::nanoseconds>(deadline-now).count();
      // Limit each wait to one second, including very sparse background jobs.
      const auto delta=(std::min<Count>(ns,1000000000ULL)*base.denom+base.numer-1)/base.numer;
      const auto result=mach_wait_until(anchor+delta);
      if(result==KERN_ABORTED)++interruptions;
      else if(result!=KERN_SUCCESS){++fallbacks;use_mach=false;}
    }
  }
  NSDictionary* report()const{
    return @{@"wake_lag_ms":wake.json(),@"thread_cpu_ms":@(thread_ms),
      @"fallbacks":@(fallbacks),@"interruptions":@(interruptions)};
  }
};

struct Pause {
  int at, duration;
  Time begin{},end{};
  bool fired=false;
};
struct Suspend final: Processor {
  Pause& pause;
  std::atomic<bool>& resumed;
  int index=0;
  Suspend(Pause& p,std::atomic<bool>& flag):pause(p),resumed(flag){}
  StreamSpec spec() const override {return {};}
  void process(PCM&,const Backend&,MemoryPool&) override {
    if (index++ != pause.at || pause.fired) return;
    pause.fired=true;
    pause.begin=Clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(pause.duration));
    pause.end=Clock::now();
    resumed.store(true,std::memory_order_release);
  }
  void reset() override {index=0;}
};

enum class Gap { None, Full, Busy, ProducerLate, Reset };
const char* reason(Gap g) {
  switch(g){
    case Gap::Full:return "queue_full";
    case Gap::Busy:return "input_busy";
    case Gap::ProducerLate:return "producer_late";
    case Gap::Reset:return "reset_discard";
    default:return "none";
  }
}
struct Frame {
  int tick=0;
  Count id=0, epoch=0;
  Time offered{}, enqueued{}, started{}, ready{}, read_begin{}, consumed{};
  double forecast=0,backlog=0,wait=0,execution=0;
  std::size_t depth=0, pool=0, worker=0;
  bool accepted=false,discarded=false;
  Gap gap=Gap::None;
  Outcome sent=Outcome::Missing;
};

struct Stats {
  Distribution ready,consume,lateness,arrival,dispatch,wait,execute;
  Count frames=0, enhanced=0,fallback=0,missing=0,accepted=0,discarded=0,late_reads=0,over1ms=0,over10ms=0;
  Count consecutive=0,miss_streak=0,longest=0,longest_miss=0,ready_ok=0;
  std::size_t depth=0,pool=0;
  void add(const Frame& f,Time origin) {
    const auto release=origin+f.tick*step;
    ++frames;
    accepted+=f.accepted;discarded+=f.discarded;
    enhanced+=f.sent==Outcome::Enhanced;
    fallback+=f.sent==Outcome::Fallback;
    missing+=f.sent==Outcome::Missing;
    consecutive=f.sent==Outcome::Fallback?consecutive+1:0;
    miss_streak=f.sent!=Outcome::Enhanced?miss_streak+1:0;
    longest=std::max(longest,consecutive);longest_miss=std::max(longest_miss,miss_streak);
    const auto delta=ms(release+budget,f.consumed);
    consume.add(ms(release,f.consumed));
    lateness.add(delta);late_reads+=delta>0;over1ms+=delta>1;over10ms+=delta>10;
    if(f.offered!=Time{})arrival.add(ms(release,f.offered));
    if(f.ready!=Time{}){
      ready.add(ms(release,f.ready));
      ready_ok+=f.ready<=release+budget;
      dispatch.add(ms(f.enqueued,f.started));
      wait.add(f.wait/1000);
      execute.add(f.execution/1000);
      depth=std::max(depth,f.depth);pool=std::max(pool,f.pool);
    }
  }
  double pct()const{return frames?100.*enhanced/frames:0;}
  NSMutableDictionary* report()const{
    return [@{@"frames":@(frames),@"accepted":@(accepted),@"enhanced":@(enhanced),@"fallback":@(fallback),
      @"missing":@(missing),@"enhanced_pct":@(pct()),@"ready_by_deadline":@(ready_ok),
      @"ready_ms":ready.json(),@"consume_ms":consume.json(),@"consume_late_ms":lateness.json(),
      @"read_after_deadline":@(late_reads),@"consume_over_1ms":@(over1ms),@"consume_over_10ms":@(over10ms),
      @"producer_lag_ms":arrival.json(),@"enqueue_to_start_ms":dispatch.json(),
      @"scheduler_wait_ms":wait.json(),@"execution_ms":execute.json(),
      @"longest_fallback":@(longest),@"longest_unenhanced":@(longest_miss),
      @"discarded":@(discarded),@"queue_depth_peak":@(depth),@"pool_peak_bytes":@(pool)} mutableCopy];
  }
};

// The logger is independent of the audio clocks. Both timing threads enqueue
// small records only. A slow disk cannot silently truncate a run.
struct Writer {
  const Options& options;
  Time origin{};
  std::mutex lock;
  std::vector<Frame> pending,draining;
  std::vector<Stats> streams;
  Stats all;
  std::vector<double> completed_window;
  bool missed=false;
  FILE* file=nullptr;
  explicit Writer(const Options& opts):options(opts),streams(opts.streams){
    pending.reserve(32768);draining.reserve(32768);
    if(opts.adaptive)completed_window.reserve(opts.streams*32);
    if(!opts.trace.empty()){
      file=std::fopen(opts.trace.c_str(),"wx");
      check(file,"cannot create new trace file");
    }
  }
  ~Writer(){if(file)std::fclose(file);}
  void post(const Frame& f){
    std::lock_guard guard(lock);
    check(pending.size()<pending.capacity(),"trace writer too slow");
    pending.push_back(f);
    if(options.adaptive){
      if(f.ready!=Time{})completed_window.push_back(ms(origin+step*f.tick,f.ready));
      missed|=f.sent!=Outcome::Enhanced;
    }
  }
  void drain(){
    {std::lock_guard guard(lock);draining.swap(pending);}
    for(const auto& f:draining){
      auto& stats=streams.at(f.id-1);
      check(f.tick==static_cast<int>(stats.frames),"duplicate or missing delivery");
      stats.add(f,origin);all.add(f,origin);
      if(!file)continue;
      auto time=[&](Time t){return t==Time{}?std::string("null"):std::to_string(ms(origin,t));};
      const auto sent=f.sent==Outcome::Enhanced?"enhanced":f.sent==Outcome::Fallback?"fallback":"missing";
      const char* why=f.gap!=Gap::None?reason(f.gap):f.sent==Outcome::Enhanced?"on_time":
          f.ready!=Time{}&&f.ready>origin+f.tick*step+budget?"late_result":"unavailable_at_read";
      check(std::fprintf(file,
        "{\"run_id\":\"%s\",\"stream\":%llu,\"epoch\":%llu,\"i\":%d,\"sample\":%zu,\"valid\":160,"
        "\"release_ms\":%d,\"offered_ms\":%s,\"enqueued_ms\":%s,\"start_ms\":%s,\"ready_ms\":%s,"
        "\"deadline_ms\":%d,\"read_begin_ms\":%s,\"consume_ms\":%s,\"accepted\":%s,\"discarded\":%s,"
        "\"path\":%s,\"worker\":%zu,\"service_us\":%.6f,\"backlog_us\":%.6f,\"wait_us\":%.6f,"
        "\"exec_us\":%.6f,\"queue\":%zu,\"pool_bytes\":%zu,\"status\":\"%s\",\"reason\":\"%s\"}\n",
        options.id.c_str(),(unsigned long long)f.id,(unsigned long long)f.epoch,f.tick,f.tick*hop,
        f.tick*10,time(f.offered).c_str(),time(f.enqueued).c_str(),time(f.started).c_str(),time(f.ready).c_str(),
        f.tick*10+30,time(f.read_begin).c_str(),time(f.consumed).c_str(),f.accepted?"true":"false",
        f.discarded?"true":"false",f.ready==Time{}?"null":"\"cpu-planned\"",f.worker,
        f.forecast,f.backlog,f.wait,f.execution,f.depth,f.pool,sent,why)>0,"trace write failed");
    }
    draining.clear();
  }
};

// At each 100 ms boundary the producer reads completed observations from the
// previous interval. Never use admission to drop input: if the recommendation
// could not serve all requested sessions, keep the entire worker pool active.
struct WorkerControl {
  struct Decision {
    int tick,active,recommended,admitted,depth;
    bool missed;
    double forecast,p99;
    std::size_t observed;
  };
  const Options& cfg;
  VoiceRuntime& runtime;
  Writer& log;
  VoiceAdmission policy;
  std::vector<double> window;
  std::vector<Decision> history;
  std::vector<Count> ticks_by_active;
  int backlog=0,current=0,changes=0,windows=0;
  static constexpr std::size_t limit=8192;
  WorkerControl(const Options& opt,VoiceRuntime& rt,Writer& writer):
      cfg(opt),runtime(rt),log(writer),policy(opt.workers,opt.streams),ticks_by_active(opt.workers+1){
    if(cfg.adaptive){
      window.reserve(opt.streams*32);
      history.reserve(std::min<std::size_t>(limit,cfg.ticks()/10));
    }
  }
  void update(int tick){
    if(!cfg.adaptive){ticks_by_active[cfg.workers]+=10;return;}
    bool missed;
    window.clear();
    {
      std::lock_guard guard(log.lock);
      window.swap(log.completed_window);
      missed=log.missed;log.missed=false;
    }
    double p99=0;
    if(!window.empty()){
      const auto it=window.begin()+(window.size()*99+99)/100-1;
      std::nth_element(window.begin(),it,window.end());p99=*it;
    }
    const auto forecast=runtime.estimate("hush/1").cpu_us;
    const auto d=policy.update(cfg.streams,forecast,p99,backlog,missed);
    const int active=d.admitted<cfg.streams?cfg.workers:d.workers;
    runtime.set_active_cpu_workers(active);
    check(runtime.active_cpu_workers()==static_cast<std::size_t>(active),"worker change failed");
    if(current&&active!=current)++changes;
    current=active;
    ticks_by_active[active]+=10;
    ++windows;
    if(history.size()<limit)
      history.push_back({tick,active,d.workers,d.admitted,backlog,missed,forecast,p99,window.size()});
    backlog=0;
  }
  NSDictionary* report()const{
    auto* counts=[NSMutableArray array];
    auto* events=[NSMutableArray array];
    Count weighted=0;
    for(int i=1;i<=cfg.workers;++i){
      [counts addObject:@(ticks_by_active[i])];weighted+=i*ticks_by_active[i];
    }
    for(const auto& d:history){
      [events addObject:@{@"tick":@(d.tick),@"active":@(d.active),@"recommended":@(d.recommended),
        @"admitted_estimate":@(d.admitted),@"queue":@(d.depth),@"missed":@(d.missed),
        @"forecast_us":@(d.forecast),@"p99_ms":@(d.p99),@"observations":@(d.observed)}];
    }
    return @{@"policy":cfg.adaptive?@"voice_admission_fixed_demand":@"fixed",
      @"changes":@(changes),@"mean_active":@(double(weighted)/cfg.ticks()),
      @"ticks_by_active":counts,@"decisions":events,@"decision_count":@(windows),
      @"decisions_omitted":@(windows-history.size()),@"requested_frames":@(Count(cfg.streams)*cfg.ticks())};
  }
};

struct Channel {
  const Options& cfg;
  Writer& log;
  int index;
  const Audio& mix;
  std::mutex lock;
  Pause pause;
  std::atomic<bool> resumed{false};
  std::unique_ptr<VoiceStream> stream;
  std::deque<Frame> ledger;
  int first=0, consumed=0, reset_count=0, full_count=0, first_gap=-1;
  Count epoch=0;
  std::size_t sampled=0, high=0;
  int stable=0, recovery=-1;
  Channel(const Options& opts,Writer& writer,int j,const Audio& audio,VoiceRuntime& runtime,
          const HushModel& model):cfg(opts),log(writer),index(j),mix(audio),pause{opts.ticks()/3,j?0:opts.stall()} {
    StreamOptions options;
    options.late=LateAction::AlignedInput;options.capacity=slots;options.observation_capacity=observation_slots;options.budget=budget;
    stream=runtime.open({"hush/1",[this,&model](const Backend& backend){
      Chain chain;
      chain.emplace_back(std::make_unique<Hush>(model,backend,true));
      if(pause.duration) chain.emplace_back(std::make_unique<Suspend>(pause,resumed));
      return chain;
    }},options);
    check(stream->id()==static_cast<Count>(j+1),"unexpected stream ID");
  }
  void prime(){
    std::array<float,6*hop> zeros{};
    Push status=Push::Busy;
    for(int i=0;i<100 && status==Push::Busy;++i)status=stream->push({0,zeros});
    check(status==Push::Accepted,"warm-up failed");
  }
  void start(){
    stream->reset(log.origin);epoch=stream->metrics().epoch;
    check(epoch==2,"warm-up reset failed");
  }
  Frame& frame(int i){
    check(i>=first && i-first<128,"recorder lag exceeded 128 steps");
    while(first+static_cast<int>(ledger.size())<=i){
      Frame f;
      f.tick=first+static_cast<int>(ledger.size());f.id=stream->id();f.epoch=epoch;
      ledger.push_back(f);
    }
    return ledger[i-first];
  }
  void collect(){
    Result r;
    while(stream->poll_trace(r)){
      check(r.key.stream==stream->id()&&r.key.epoch==epoch&&r.key.sample%hop==0&&
            r.valid==hop&&r.route.path==ComputePath::CPU,"result identity mismatch");
      auto& f=frame(static_cast<int>(r.key.sample/hop));
      check(f.accepted&&!f.discarded&&f.ready==Time{}&&f.epoch==epoch,"duplicate or stale trace");
      f.enqueued=r.enqueued;f.started=r.started;f.ready=r.ready;f.pool=r.pool_bytes;
      f.forecast=r.route.service_us.cpu_us;f.backlog=r.route.backlog_us.cpu_us;
      f.wait=r.route.wait_us;f.execution=r.route.execution_us;f.worker=r.route.worker;f.depth=r.depth;
    }
  }
  void publish(){
    while(!ledger.empty()){
      const auto& front=ledger.front();
      if(front.consumed==Time{} || (front.ready==Time{}&&!front.discarded))break;
      if(front.sent==Outcome::Enhanced)
        check(front.ready!=Time{}&&front.ready<=log.origin+step*front.tick+budget,"late replay");
      log.post(front);ledger.pop_front();++first;
    }
  }
  int sample(){
    const auto m=stream->metrics();
    high=std::max(high,m.processing.high_water);
    sampled=std::max(sampled,m.processing.queued);
    check(!m.processing.output_full,"completion buffer overflow");
    check(!m.trace_dropped,"observation ring overflow");
    return static_cast<int>(m.processing.queued);
  }
  void gap(int tick,Gap why){
    collect();sample();
    for(auto& f:ledger){
      if(f.consumed==Time{} || f.ready==Time{}){
        f.discarded=true;
        if(f.gap==Gap::None)f.gap=f.tick==tick?why:Gap::Reset;
        if(f.consumed==Time{})f.sent=Outcome::Missing;
      }
    }
    if(first_gap<0)first_gap=tick;
    ++reset_count;if(why==Gap::Full)++full_count;
    stream->reset(log.origin+(tick+1)*step,(tick+1)*hop);
    check(stream->metrics().epoch==++epoch,"reset did not change epoch");
  }
  int submit(int i){
    std::lock_guard guard(lock);
    if(i<consumed)return 0; // Consumer already recorded a late producer.
    collect();
    auto& f=frame(i);
    f.offered=Clock::now();f.epoch=epoch;
    const std::size_t pos=(i*hop+index*7013)%mix.size();
    PCM pcm{};
    const auto k=std::min(hop,mix.size()-pos);
    std::copy_n(mix.data()+pos,k,pcm.begin());
    if(k<hop)std::copy_n(mix.data(),hop-k,pcm.begin()+k);
    auto state=Push::Busy;
    for(int retry=0;retry<32&&state==Push::Busy;++retry){
      state=stream->push({i*hop,pcm});
      if(state==Push::Busy)std::this_thread::yield();
    }
    if(state==Push::Accepted){
      f.accepted=true;
      if(i+1==cfg.ticks()){
        const auto status=stream->finish();
        if(status==Push::Full)gap(i,Gap::Full);
        else check(status==Push::Accepted,"could not flush tail");
      }
    }else if(state==Push::Full||state==Push::Busy){
      gap(i,state==Push::Full?Gap::Full:Gap::Busy);
    }else{
      stream->wait(0ms);
      throw std::runtime_error("unexpected input rejection");
    }
    const auto depth=sample();publish();return depth;
  }
  void read(int i){
    std::lock_guard guard(lock);
    auto& f=frame(i);
    check(consumed==i && f.consumed==Time{},"consumer order");
    f.read_begin=Clock::now();
    if(!f.accepted&&!f.discarded)gap(i,Gap::ProducerLate);
    if(!f.discarded){
      Packet p;
      const auto status=stream->read(Clock::now(),p);
      f.consumed=Clock::now();
      check(status==Read::Ready && p.key==Key{stream->id(),epoch,i*hop} && p.valid==hop &&
            p.deadline==log.origin+i*step+budget,"packet timeline");
      f.sent=p.delivery.outcome;
    }else f.consumed=Clock::now();
    if(pause.duration && resumed.load(std::memory_order_acquire) && recovery<0 &&
        log.origin+i*step+budget>=pause.end){
      stable=f.sent==Outcome::Enhanced?stable+1:0;
      if(stable==10)recovery=i-9;
    }
    ++consumed;collect();publish();
  }
  void finish(){
    check(stream->wait(5s),"unresolved inference");
    collect();sample();publish();
    check(first==cfg.ticks() && ledger.empty(),"unresolved observations");
  }
  NSDictionary* report()const{
    const auto& s=log.streams[index];
    auto* out=s.report();
    const auto m=stream->metrics();
    out[@"id"]=@(stream->id());out[@"epoch"]=@(epoch);
    out[@"resets"]=@(reset_count);out[@"queue_full"]=@(full_count);
    out[@"first_gap_frame"]=first_gap<0?(id)NSNull.null:(id)@(first_gap);
    out[@"queue_peak"]=@(high);out[@"max_queued_sampled"]=@(sampled);
    out[@"stale_discarded"]=@(m.processing.stale);
    out[@"workspace_peak_bytes"]=@(m.processing.workspace_peak);
    out[@"trace_dropped"]=@(m.trace_dropped);out[@"output_full"]=@(m.processing.output_full);
    if(pause.duration){
      out[@"stall_ms"]=@(pause.duration);out[@"stall_frame"]=@(pause.at);
      out[@"stall_observed"]=@(pause.fired);
      if(pause.fired){
        out[@"stall_start_ms"]=@(ms(log.origin,pause.begin));
        out[@"stall_end_ms"]=@(ms(log.origin,pause.end));
      }
      out[@"first_stable_frame"]=recovery<0?(id)NSNull.null:(id)@(recovery);
      out[@"recovery_ms"]=recovery<0?(id)NSNull.null:(id)@(ms(pause.end,log.origin+recovery*step+budget));
    }
    return out;
  }
};

struct Auxiliary {
  HushStreamSession session;
  MemoryPool pool;
  Batch input;
  const BackgroundBatch plan{{"bg/1","bg/2","bg/4","bg/8"}};
  Count submitted=0,completed=0,by_deadline=0,slices=0,steps=0;
  Time previous{},cutoff{};
  double longest=0,worst_latency=0;
  std::unique_ptr<BackgroundLane> lane;
  Auxiliary(const HushModel& model,const Backend& host,const Audio& audio,VoiceRuntime& runtime)
    :session(model,host),lane(runtime.background()){
    for(std::size_t i=0;i<batch_plan;++i){
      const auto first=audio.begin()+i*hop;
      input.push_back(AudioFrame::mono_16k({first,first+hop}));
    }
  }
  bool offer(Time due){
    if(!lane->try_submit_sliced(plan,[this,due](const Backend& b,BackgroundSlice p){
      const auto first=input.begin()+p.offset;
      pool.reset();
      const auto y=session.process_audio_batch(Batch(first,first+p.steps),"feat_erb","feat_spec","m",b,pool);
      check(y.size()==p.steps,"short background batch");
      for(auto& f:y)check(f.sample_count()==hop&&std::all_of(f.samples().begin(),f.samples().end(),
        [](float x){return std::isfinite(x);}),"invalid background output");
      ++slices;steps+=p.steps;
      if(p.offset+p.steps==batch_plan){
        const auto now=Clock::now();
        ++completed;
        if(now<=cutoff){
          ++by_deadline;longest=std::max(longest,ms(previous,now));previous=now;
        }
        worst_latency=std::max(worst_latency,ms(due,now));
      }
    }))return false;
    ++submitted;return true;
  }
};

Count weight_bytes(const HushModel& model){
  Count bytes=0;
  for(auto* graph:{&model.encoder,&model.erb_decoder,&model.df_decoder})
    for(const auto& tensor:graph->initializers)bytes+=tensor.values.size()*sizeof(float);
  return bytes;
}

struct Sample {double elapsed;Memory memory;};

NSDictionary* measure(const Options& cfg,const char* bundle,const Audio& a,const Audio& b){
  const auto baseline=Memory::read();
  const auto model=HushModel::load(bundle);
  const auto loaded=Memory::read();
  auto cpu=std::make_shared<PlannedCPU>();
  auto plan=HushPlan::compile(model);
  check(bool(plan),"model does not support planned execution");
  const auto workspace=plan->workspace_bytes();
  plan.reset();
  const auto mixA=Signal(a,b,a.size()).mix,mixB=Signal(b,a,b.size()).mix;
  const int ticks=cfg.ticks();
  const auto interval=std::chrono::milliseconds(cfg.interval);
  const int planned=cfg.interval?(1000*cfg.seconds-1)/cfg.interval+1:0;
  RuntimeOptions opts;
  opts.policy=RoutingPolicy::CPUOnly;
  opts.cpu_workers=cfg.workers;opts.max_streams=cfg.streams;opts.online_costs=true;
  CostTable costs{{"hush/1",{500,500,0,0,false}}};
  for(int k:{1,2,4,8})costs.emplace("bg/"+std::to_string(k),ServiceCost{500.*k,500.*k,0,0,false});
  VoiceRuntime runtime(cpu,nullptr,std::move(costs),opts);
  auto log=std::make_unique<Writer>(cfg);
  WorkerControl control(cfg,runtime,*log);
  auto producer=std::make_unique<Pacer>(cfg.precise);
  auto consumer=std::make_unique<Pacer>(cfg.precise);
  auto background_clock=std::make_unique<Pacer>(cfg.precise);
  std::vector<std::unique_ptr<Channel>> streams;
  for(int j=0;j<cfg.streams;++j)
    streams.emplace_back(std::make_unique<Channel>(cfg,*log,j,j%2?mixB:mixA,runtime,model));
  Auxiliary bg(model,*cpu,b,runtime);
  const auto setup=Memory::read();
  auto warm=Clock::now();
  for(auto& c:streams)c->prime();
  for(auto& c:streams)check(c->stream->wait(15s),"prewarm drain timeout");
  const auto warmed=Memory::read();
  const auto warm_ms=ms(warm,Clock::now());
  const auto origin=log->origin=Clock::now()+150ms;
  for(auto& c:streams)c->start();
  const auto cutoff=origin+(ticks-1)*step+budget;
  bg.previous=origin;bg.cutoff=cutoff;
  std::atomic<bool> stop{false};
  std::atomic<int> finished{0};
  std::mutex error_lock;
  std::exception_ptr failure;
  auto fail=[&]{
    std::lock_guard guard(error_lock);
    if(!failure)failure=std::current_exception();
    stop.store(true);
  };
  auto spawn=[&](auto task){
    return std::thread([&,task]{
      @autoreleasepool {
        try{task();}catch(...){fail();}
        ++finished;
      }
    });
  };
  std::vector<std::thread> clocks;
  clocks.reserve(3);
  std::vector<Sample> samples;
  samples.reserve(cfg.seconds+10);
  auto peak=warmed;
  Usage start_cpu{};
  std::optional<Count> energy_start;
  try{
    clocks.emplace_back(spawn([&]{
      const double start=Pacer::cpu();
      for(int i=0;i<ticks&&!stop;++i){
        producer->until(origin+i*step);
        if(i%10==0)control.update(i);
        for(auto& c:streams){
          const int depth=c->submit(i);
          control.backlog=std::max(control.backlog,depth);
        }
      }
      producer->thread_ms=Pacer::cpu()-start;
    }));
    clocks.emplace_back(spawn([&]{
      const double start=Pacer::cpu();
      for(int i=0;i<ticks&&!stop;++i){
        const auto deadline=origin+i*step+budget;
        consumer->until(deadline);
        check(Clock::now()>=deadline,"consumer woke before deadline");
        for(auto& c:streams)c->read(i);
      }
      consumer->thread_ms=Pacer::cpu()-start;
    }));
    clocks.emplace_back(spawn([&]{
      const double start=Pacer::cpu();
      for(int i=0;i<planned&&!stop;++i){
        const auto due=origin+i*interval;
        background_clock->until(due);
        bg.lane->wait();
        check(bg.offer(due),"background rejected after idle");
      }
      bg.lane->wait();
      background_clock->thread_ms=Pacer::cpu()-start;
    }));
    std::this_thread::sleep_until(origin-20ms);
    check(Clock::now()<origin,"missed measurement start");
    energy_start=process_energy(cfg.energy);
    start_cpu=usage();
    Time next=origin;
    while(finished.load()<3&&!stop){
      log->drain();
      const auto now=Clock::now();
      if(now>=next){
        const auto memory=Memory::read();
        samples.push_back({ms(origin,now),memory});
        peak.footprint=std::max(peak.footprint,memory.footprint);
        peak.rss=std::max(peak.rss,memory.rss);
        if(samples.size()%30==0)std::cerr<<"elapsed_s="<<ms(origin,now)/1000<<std::endl;
        next=now+1s;
      }
      std::this_thread::sleep_for(2ms);
    }
  }catch(...){fail();}
  for(auto& clock:clocks)clock.join();
  if(failure)std::rethrow_exception(failure);
  for(auto& c:streams)c->finish();
  const auto end_cpu=usage();
  const auto energy_end=process_energy(cfg.energy);
  const auto end=Clock::now();
  log->drain();
  if(log->file)check(std::fflush(log->file)==0&&!std::ferror(log->file),"trace flush failed");
  const auto final_memory=Memory::read();
  peak.footprint=std::max(peak.footprint,final_memory.footprint);
  peak.rss=std::max(peak.rss,final_memory.rss);
  check(bg.completed==static_cast<Count>(planned)&&bg.submitted==bg.completed&&
        bg.steps==bg.completed*batch_plan&&bg.lane->completed()==bg.completed,"background conservation");
  if(planned)bg.longest=std::max(bg.longest,ms(bg.previous,cutoff));
  auto& overall=log->all;
  check(overall.frames==static_cast<Count>(ticks)*cfg.streams &&
        overall.enhanced+overall.fallback+overall.missing==overall.frames,"delivery conservation");
  auto* rows=[NSMutableArray array];
  double worst=0,lowest=100,worst_consume=0;
  std::size_t worst_id=0,worst_consumer=0,lowest_id=0,workspace_total=0;
  Count resets=0,full=0,max_queue=0;
  overall.longest=overall.longest_miss=0;
  bool ready_pass=true;
  for(auto& c:streams){
    auto& s=log->streams[c->index];
    check(s.frames==static_cast<Count>(ticks)&&s.frames==s.enhanced+s.fallback+s.missing,"stream conservation");
    auto p=s.ready.percentile(99),q=s.consume.percentile(99);
    if(!worst_id||p>worst){worst=p;worst_id=c->stream->id();}
    if(!worst_consumer||q>worst_consume){worst_consume=q;worst_consumer=c->stream->id();}
    if(!lowest_id||s.pct()<lowest){lowest=s.pct();lowest_id=c->stream->id();}
    overall.longest=std::max(overall.longest,s.longest);
    overall.longest_miss=std::max(overall.longest_miss,s.longest_miss);
    resets+=c->reset_count;full+=c->full_count;
    max_queue=std::max<Count>(max_queue,c->sampled);
    workspace_total+=c->stream->metrics().processing.workspace_peak;
    ready_pass&=s.ready.count==s.frames&&s.missing==0&&s.pct()>=99.9&&p<=25;
    [rows addObject:c->report()];
  }
  auto* points=[NSMutableArray array];
  for(const auto& snap:samples)[points addObject:@{@"t_ms":@(snap.elapsed),@"footprint":@(snap.memory.footprint),
                                                    @"rss":@(snap.memory.rss)}];
  const double user=end_cpu.user-start_cpu.user,system=end_cpu.system-start_cpu.system;
  const double seconds=static_cast<double>(cfg.seconds)*cfg.streams;
  const bool has_energy=energy_start&&energy_end&&*energy_end>*energy_start;
  const Count delta=has_energy?*energy_end-*energy_start:0;
  const auto energy_status=!cfg.energy?@"disabled":has_energy?@"ok":@"unavailable";
  const auto& focus=*streams.front();
  const BOOL injected=cfg.stall()&&focus.pause.fired;
  const BOOL gap_observed=focus.full_count>0 && focus.epoch>2;
  const BOOL recovered=injected && focus.recovery>=0 && (cfg.scenario!="gap" || gap_observed);
  auto* summary=overall.report();
  summary[@"worst_ready_stream"]=@(worst_id);
  summary[@"max_stream_p99_ms"]=@(worst);
  summary[@"worst_consume_stream"]=@(worst_consumer);
  summary[@"max_stream_consume_p99_ms"]=@(worst_consume);
  summary[@"lowest_enhanced_stream"]=@(lowest_id);
  summary[@"min_stream_enhanced_pct"]=@(lowest);
  summary[@"resets"]=@(resets);summary[@"queue_full"]=@(full);
  summary[@"max_queued_sampled"]=@(max_queue);
  const auto model_bytes=weight_bytes(model);
  auto* memory=@{@"units":@"bytes",@"baseline_footprint":@(baseline.footprint),
    @"model_loaded_footprint":@(loaded.footprint),@"setup_footprint":@(setup.footprint),
    @"after_warmup_footprint":@(warmed.footprint),@"end_footprint":@(final_memory.footprint),
    @"sampled_peak_footprint":@(peak.footprint),@"sampled_peak_rss":@(peak.rss),
    @"growth_after_warmup":@(static_cast<long long>(final_memory.footprint)-static_cast<long long>(warmed.footprint)),
    @"shared_initializer_bytes":@(model_bytes),@"plan_workspace_bytes_per_stream":@(workspace),
    @"all_plan_workspace_bytes":@(workspace*streams.size()),@"sum_foreground_pool_peaks":@(workspace_total),
    @"background_pool_peak":@(bg.pool.peak_bytes()),@"aligned_input_capacity_bytes":@(slots*sizeof(PCM)*streams.size()),
    @"trace_ring_capacity_bytes":@(observation_slots*sizeof(Result)*streams.size()),
    @"completion_capacity_bytes":@(observation_slots*sizeof(Result)*streams.size()),
    @"observation_slots":@(observation_slots),
    @"recorder_histogram_bytes":@(sizeof(Stats)*(streams.size()+1)),
    @"recorder_queue_capacity_bytes":@((log->pending.capacity()+log->draining.capacity())*sizeof(Frame)),
    @"recording_pcm_bytes":@0,@"source_mix_bytes":@((mixA.size()+mixB.size())*sizeof(float)),
    @"samples":points};
  std::cerr<<cfg.scenario<<" x"<<cfg.streams<<" ready_p99="<<overall.ready.percentile(99)
           <<" consume_p99="<<overall.consume.percentile(99)<<" fallback="<<overall.fallback
           <<" missing="<<overall.missing<<" resets="<<resets<<" background="<<bg.completed<<std::endl;
  return @{@"mode":@"realtime",@"run_id":@(cfg.id.c_str()),@"device":sysinfo("machdep.cpu.brand_string"),
    @"os":sysinfo("kern.osproductversion"),@"backend":@"cpu-planned",@"scenario":@(cfg.scenario.c_str()),
    @"input_sha256":@[digest(a),digest(b)],@"sessions":@(cfg.streams),@"seconds":@(cfg.seconds),
    @"planned_ticks":@(ticks),@"cpu_workers":@(cfg.workers),@"capacity":@(slots),@"budget_ms":@(budget.count()),
    @"rate":@16000,@"hop":@(hop),@"warmup_ms":@(warm_ms),@"warmup_steps":@6,
    @"clock_model":@"independent_producer_consumer",@"quantile_bucket_ms":@0.01,
    @"precise_clock":@(cfg.precise),@"adaptive_workers":@(cfg.adaptive),
    @"timer":cfg.precise?@"mach_wait_until":@"sleep_until",
    @"pacing":@{@"producer":producer->report(),@"consumer":consumer->report(),
      @"background":background_clock->report()},
    @"worker_control":control.report(),
    @"wall_ms":@(ms(origin,end)),@"user_ms":@(user),@"system_ms":@(system),
    @"cpu_ms_per_audio_s":@((user+system)/seconds),@"audio_s":@(seconds),
    @"energy_scope":@"process_only",@"energy_source":@"proc_pid_rusage.v6.ri_energy_nj",
    @"energy_status":energy_status,@"process_energy_nj":has_energy?(id)@(delta):(id)NSNull.null,
    @"process_energy_mj_per_audio_s":has_energy?(id)@(delta/1e6/seconds):(id)NSNull.null,
    @"trace_enabled":@(log->file!=nullptr),@"trace_rows":@(log->file?overall.frames:0),
    @"ready_passed":@(ready_pass&&bg.by_deadline==bg.completed),
    @"recovered":cfg.stall()?(id)@(recovered):(id)NSNull.null,@"gap_observed":@(gap_observed),
    @"background":@{@"interval_ms":@(cfg.interval),@"planned":@(planned),@"submitted":@(bg.submitted),
      @"completed":@(bg.completed),@"by_last_deadline":@(bg.by_deadline),@"slices":@(bg.slices),
      @"steps":@(bg.steps),@"max_batch_latency_ms":@(bg.worst_latency),@"longest_no_progress_ms":@(bg.longest)},
    @"memory":memory,@"summary":summary,@"streams":rows};
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool {
    try{
      Options options(argc,argv);
      const auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
      check(a.size()>=hop*8&&b.size()>=hop*8&&energy(a)>1e-10&&energy(b)>1e-10,"invalid input WAV");
      auto* data=measure(options,argv[1],a,b);
      auto* json=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(json!=nil,"cannot encode realtime report");
      std::cout.write(static_cast<const char*>(json.bytes),json.length)<<'\n';
      check(std::cout.good(),"cannot write realtime report");
    }catch(const std::exception& e){
      std::cerr<<"voiceflow_realtime: "<<e.what()<<'\n';return 1;
    }
  }
}
