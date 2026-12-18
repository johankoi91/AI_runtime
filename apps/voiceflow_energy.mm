#include "voiceflow_energy_common.h"
namespace {
struct Options {
  int seconds=0,rounds=2,streams=32;
  bool probe=false;
  Options(int argc,char** argv){
    check(argc>=4,"usage: voiceflow_energy MODEL A.wav B.wav [--ane-probe] [--seconds 6] [--rounds 2] [--streams 32]");
    for(int i=4;i<argc;++i){
      std::string key=argv[i];
      if(key=="--ane-probe"){probe=true;continue;}
      check(++i<argc,"missing option");
      const std::string value=argv[i];
      int n=0;
      auto result=std::from_chars(value.data(),value.data()+value.size(),n);
      check(result.ec==std::errc{} && result.ptr==value.data()+value.size() && n>0,"invalid option");
      if(key=="--seconds")seconds=n;
      else if(key=="--rounds")rounds=n;
      else if(key=="--streams")streams=n;
      else throw std::invalid_argument("unknown option: "+key);
    }
    if(!seconds)seconds=probe?3:6;
    check(seconds<=120 && rounds<=8 && streams<=128 && (probe||streams*seconds<=1500),
          "seconds 1..120, rounds 1..8, streams 1..128, at most 1500 audio seconds");
  }
};
template<class T> NSArray* array_of(const T& data){
  auto* a=[NSMutableArray array];for(auto v:data)[a addObject:@(v)];return a;
}
double quantile(const std::vector<double>& sorted,unsigned pct){
  return sorted.empty()?0:sorted[(sorted.size()*pct+99)/100-1];
}
void sorted_times(NSMutableDictionary* d,std::vector<double>& times){
  std::sort(times.begin(),times.end());
  d[@"p50_ms"]=@(quantile(times,50));d[@"p95_ms"]=@(quantile(times,95));
  d[@"p99_ms"]=@(quantile(times,99));d[@"max_ms"]=@(quantile(times,100));
}

// Distinct offsets and exchanged roles. Materialize the same inputs once for
// every strategy, including a silent hop to emit the outstanding final frame.
struct TrackData {
  Batch pcm;
  Audio reference;
  NSString* input_hash=nil;
  NSString* reference_hash=nil;
  TrackData(const HushModel& m,const Audio& a,const Audio& b,int channel,int n){
    const auto& x=channel%2?b:a;const auto& y=channel%2?a:b;
    const double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    Audio mixed(n*hop);
    for(std::size_t k=0;k<mixed.size();++k)
      mixed[k]=float(.72*(x[(k+7013*channel)%x.size()]+ratio*y[(k+3931*channel)%y.size()]));
    input_hash=digest(mixed);
    CPUBackend scalar;HushStreamSession session(m,scalar);MemoryPool pool;
    pcm.reserve(n+1);reference.reserve(n*hop);
    for(int i=0;i<=n;++i){
      Audio samples(hop);
      if(i<n)std::copy_n(mixed.data()+i*hop,hop,samples.data());
      pcm.push_back(AudioFrame::mono_16k(std::move(samples)));pool.reset();
      auto output=session.process_audio(pcm.back(),"feat_erb","feat_spec","m",scalar,pool);
      if(i)reference.insert(reference.end(),output.samples().begin(),output.samples().end());
    }
    check(reference.size()==mixed.size(),"invalid scalar reference");
    reference_hash=digest(reference);
  }
};
struct Stream {
  HushStreamSession session;
  MemoryPool pool;
  Audio output;
  std::vector<double> ready;
  explicit Stream(const HushModel& m,const Backend& cpu,int n)
    :session(m,cpu),output(n*hop),ready(n){
    check(session.uses_static_plan(),"Hush static plan is required");
  }
  AudioFrame compute(const AudioFrame& x,const Backend& cpu) {
    pool.reset();return session.process_audio(x,"feat_erb","feat_spec","m",cpu,pool);
  }
};
struct Mode {const char* name;P policy;bool bypass=false;};
constexpr Mode modes[]={{"baseline",P::CPU,true},{"cpu",P::CPU},{"auto",P::Automatic},
                        {"round_robin",P::RoundRobin},{"coreml",P::CoreML}};

NSDictionary* paced(const HushModel& m,const Options& o,const std::vector<TrackData>& input,
                    const std::shared_ptr<ProjectionRouter>& router,const Mode mode,
                    int round,int order,os_log_t log){
  const int n=o.seconds*100,count=n*o.streams;
  const auto memory_before=footprint();
  PlannedCPU cpu(mode.bypass?nullptr:router);
  std::vector<std::unique_ptr<Stream>> streams;streams.reserve(o.streams);
  router->set_load(ProjectionLoad::Alone);router->set_policy(P::CPU);
  const auto silence=AudioFrame::mono_16k(Audio(hop));
  for(int j=0;j<o.streams;++j){
    auto stream=std::make_unique<Stream>(m,cpu,n);
    for(int k=0;k<6;++k)stream->compute(silence,cpu);
    stream->session.reset();
    streams.push_back(std::move(stream));
  }
  router->set_policy(mode.policy);router->reset_learning();router->clear_totals();
  Window measurement(log);
  std::vector<U64> memory(o.seconds);
  std::this_thread::sleep_for(300ms);
  measurement.start(mode.name,round,order);
  for(int i=0;i<=n;++i){
    @autoreleasepool {
      if(i)std::this_thread::sleep_until(measurement.origin+i*step);
      // Rotate the first scheduled stream to share serial dispatch delays.
      for(int slot=0;slot<o.streams;++slot){
        int j=(i+slot)%o.streams;
        auto& s=*streams[j];
        auto y=s.compute(input[j].pcm[i],cpu);
        const auto ready=Clock::now();
        check(y.sample_count()==hop,"unexpected output frame length");
        if(!i)continue;
        s.ready[i-1]=ms(measurement.origin+(i-1)*step,ready);
        std::copy_n(y.samples().begin(),hop,s.output.data()+(i-1)*hop);
      }
      if(i>0 && i%100==0)memory[i/100-1]=footprint();
    }
  }
  measurement.finish();
  auto* d=measurement.report(mode.name,round,order);
  auto totals=router->totals();
  if(mode.bypass)totals.routes[0]=count+o.streams;
  else check(totals.decisions==U64(count+o.streams),"missing projection");
  auto* per_stream=[NSMutableArray array];
  std::vector<double> all;all.reserve(count);
  int timely=0,within20=0,overdue=0,max_streak=0,unfinished=0;
  double max_abs=0,worst_p99=0;
  for(int j=0;j<o.streams;++j){
    auto& s=*streams[j];
    const double err=error(input[j].reference,s.output);
    max_abs=std::max(max_abs,err);
    int ok=0,twenty=0,streak=0,longest=0,drain=0;
    for(int i=0;i<n;++i){
      double r=s.ready[i];
      check(std::isfinite(r)&&r>=9.99,"invalid result clock");
      ok+=r<=30.;twenty+=r<=20.;
      drain+=10.*i+r>10.*(n-1)+30.;
      if(r<=30.)streak=0;else ++streak;
      longest=std::max(longest,streak);
    }
    all.insert(all.end(),s.ready.begin(),s.ready.end());
    timely+=ok;within20+=twenty;overdue+=n-ok;unfinished+=drain;
    max_streak=std::max(longest,max_streak);
    NSMutableDictionary* row=[@{@"stream":@(j+1),@"frames":@(n),@"within_20ms":@(twenty),
      @"timely":@(ok),@"missed":@(n-ok),@"unfinished_at_last_deadline":@(drain),
      @"max_consecutive_late":@(longest),@"max_abs_error":@(err),
      @"input_sha256":input[j].input_hash,@"reference_sha256":input[j].reference_hash,
      @"output_sha256":digest(s.output),@"ready_ms":array_of(s.ready)} mutableCopy];
    sorted_times(row,s.ready);
    worst_p99=std::max(worst_p99,[row[@"p99_ms"] doubleValue]);
    [per_stream addObject:row];
  }
  sorted_times(d,all);
  auto* shares=[NSMutableArray array];
  for(auto v:totals.routes)[shares addObject:@(double(v)/(count+o.streams))];
  const bool fixed_valid=mode.policy!=P::CoreML || totals.routes[3]==U64(count+o.streams);
  const auto max_memory=std::max({measurement.start_memory,measurement.end_memory,
                                  *std::max_element(memory.begin(),memory.end())});
  [d addEntriesFromDictionary:@{@"sessions":@(o.streams),@"frames":@(count),@"complete":@YES,
    @"audio_s":@(count*.01),@"within_20ms":@(within20),@"timely":@(timely),@"missed":@(overdue),
    @"unfinished":@(unfinished),@"unfinished_at_last_deadline":@(unfinished),@"unfinished_after_drain":@0,
    @"max_consecutive_late":@(max_streak),@"max_stream_p99_ms":@(worst_p99),
    @"accuracy_pass":@(max_abs<=tolerance),@"max_abs_error":@(max_abs),@"fixed_path_pass":@(fixed_valid),
    @"all_ready_by_deadline":@(timely==count),@"streams":per_stream,
    @"cpu_ms_per_audio_s":@(measurement.cpu_ms()/(count*.01)),
    @"energy_mj_per_audio_s":measurement.e0&&measurement.e1>measurement.e0?
      (id)@((measurement.e1-measurement.e0)/1e6/(count*.01)):(id)NSNull.null,
    @"before_setup_footprint_bytes":@(memory_before),@"sampled_peak_bytes":@(max_memory),
    @"per_second_footprint_bytes":array_of(memory),@"routes":array_of(totals.routes),
    @"projection_shares":shares,@"projection_count":@(count+o.streams),
    @"switches":@(totals.switches),@"degraded":@(totals.degraded),
    @"decision_wall_us":@(totals.decision_us),@"execution_wall_us":@(totals.execution_us),
    @"copy_bytes":@(totals.copy_bytes)}];
  return d;
}

// Extract real DF GRU outputs once. The independent ANE recording repeatedly
// places exactly this stateless projection and tanh, with no 10 ms waits.
using Input256=std::array<float,256>;
using Output640=std::array<float,640>;
struct Probe {
  std::vector<Input256> activations;
  std::vector<Output640> gold;
  const float* weights;
  HushDeviceProjection device;
  double worst=0;
  bool eligible=false;
  std::string reason;
  Probe(const HushModel& m,const Audio& a,const Audio& b)
      :weights(m.df_decoder.initializer(m.df_decoder.nodes.at(find_hush_df_projection(m.df_decoder).value().nodes.front()).inputs.at(1)).values.data()),
       device(m,ProjectionPath::CoreML){
    auto plan=HushPlan::compile(m);check(bool(plan),"unsupported Hush model");
    HushFrontend frontend(m.config);Signal signal(a,b,64*hop);
    for(unsigned i=0;i<64;++i){
      auto begin=signal.mix.begin()+i*hop;
      auto f=frontend.process(AudioFrame::mono_16k(Audio(begin,begin+hop)));
      float mask[32],coefs[640];
      plan->run(f.erb.data<float>(),f.df.data<float>(),mask,coefs);
      OnnxStreamState enc,erb,df;plan->export_state(enc,erb,df);
      const auto& state=df.recurrent.at("/df_gru/gru/GRU_2");
      check(state.numel()==256,"unexpected DF recurrent state");
      Input256 activation{};
      std::copy_n(state.data<float>(),256,activation.data());activations.push_back(activation);
      Output640 ref{};cpu(activation,ref);gold.push_back(ref);
    }
    if(!device.available()){reason=device.reason();return;}
    for(unsigned i=0;i<activations.size();++i){
      ProjectionStats stats;
      if(!device.run(activations[i].data(),nullptr,stats,true)||!stats.activated){
        reason=device.reason();return;
      }
      const float* y=device.output_data();check(y,"missing Core ML output");
      for(int j=0;j<640;++j){
        double delta=std::abs(double(y[j])-gold[i][j]);
        check(std::isfinite(delta),"non-finite Core ML probe output");
        worst=std::max(worst,delta);
      }
    }
    eligible=worst<=tolerance;
    if(!eligible)reason="Core ML projection failed the precision gate";
  }
  void cpu(const Input256& x,Output640& y) const {
    hush_ops::project(x.data(),weights,y.data(),1,256,640,false);
    for(float& v:y)v=std::tanh(v);
  }
};

NSDictionary* high_rate(Probe& probe,const Options& o,int selected,int round,int order,os_log_t log){
  const char* key=selected==0?"idle":selected==1?"cpu":"coreml";
  const bool permitted=selected!=2 || probe.eligible;
  Output640 y{};
  Window span(log);U64 calls=0,bytes=0;double checksum=0;
  bool failed=false;
  std::this_thread::sleep_for(1s); // unscored idle guard between intervals
  span.start(key,round,order);
  const auto limit=span.origin+std::chrono::seconds(o.seconds);
  if(!selected || !permitted)std::this_thread::sleep_until(limit);
  else {
    while(Clock::now()<limit){
      @autoreleasepool {
        const auto i=calls%probe.activations.size();const auto& x=probe.activations[i];
        const float* result=nullptr;
        if(selected==1){
          probe.cpu(x,y);result=y.data();
        }else{
          ProjectionStats stats;
          if(!probe.device.run(x.data(),nullptr,stats,true)||!stats.activated){
            failed=true;break;
          }
          result=probe.device.output_data();bytes+=stats.input_bytes+stats.output_bytes;
        }
        checksum+=result[calls%640];++calls;
      }
    }
  }
  span.finish();
  auto* d=span.report(key,round,order);
  const bool ok=permitted && !failed && (!selected || calls>0);
  [d addEntriesFromDictionary:@{@"complete":@(ok),@"calls":@(calls),@"checksum":@(checksum),
    @"calls_per_s":@(calls/[d[@"duration_s"] doubleValue]),@"copy_bytes":@(bytes),
    @"routes":@[@(selected==1?calls:0),@0,@0,@(selected==2?calls:0)],
    @"accuracy_pass":@(selected!=2 || probe.eligible),@"projection_max_abs":@(probe.worst),
    @"reason":failed?@(probe.device.reason().c_str()):permitted?@"":@(probe.reason.c_str())}];
  return d;
}
} // namespace

int main(int argc,char** argv) {
  @autoreleasepool {try{
    Options o(argc,argv);
    const auto m=HushModel::load(argv[1]);
    const auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
    check(a.size()>=16000 && b.size()>=16000 && energy(a)>0 && energy(b)>0,"invalid test speech");
    auto log=os_log_create("org.voiceflow.hardware","pointsOfInterest");
    NSMutableArray* runs=[NSMutableArray array];
    NSMutableDictionary* result=[@{@"mode":o.probe?@"ane_probe":@"paced_energy",
      @"device":sysinfo("machdep.cpu.brand_string"),@"os":sysinfo("kern.osproductversion"),
      @"pid":@(getpid()),@"rounds":@(o.rounds),@"seconds":@(o.seconds),@"runs":runs,
      @"cpu_energy_scope":@"Process user + system CPU and task-attributed ri_energy_nj. A separate rail recording is needed for device-level conclusions.",
      @"signpost":@"VoiceFlowEnergy",@"signpost_subsystem":@"org.voiceflow.hardware",
      @"tolerance":@(tolerance)} mutableCopy];
    if(o.probe){
      Probe probe(m,a,b);
      result[@"activation_count"]=@(probe.activations.size());
      result[@"coreml_preference"]=@(probe.device.preferred_device().c_str());
      result[@"guard_idle_s"]=@1;
      result[@"scope"]=@"Continuous DF projection + tanh. Fixed, precomputed real Hush activations. Idle has no submissions. An unavailable Core ML interval is marked incomplete and must not be compared.";
      for(int r=0;r<o.rounds;++r)for(int i=0;i<3;++i){
        auto* d=high_rate(probe,o,r%2?2-i:i,r+1,i,log);[runs addObject:d];
        std::cerr<<"probe "<<r+1<<" "<<[d[@"policy"] UTF8String]<<" calls="<<[d[@"calls"] unsignedLongLongValue]<<"\n";
      }
      std::this_thread::sleep_for(1s);
    } else {
      result[@"scope"]=@"All streams share one serial foreground thread. Start order rotates each tick. Software readiness includes the next input hop. One additional hop per stream drains the synthesis window. All late work is charged to the run.";
      result[@"sessions"]=@(o.streams);result[@"budget_ms"]=@30;result[@"target_ms"]=@20;
      result[@"hop"]=@160;result[@"rate"]=@16000;
      std::vector<TrackData> input;input.reserve(o.streams);
      for(int i=0;i<o.streams;++i)input.emplace_back(m,a,b,i,o.seconds*100);
      auto router=std::make_shared<ProjectionRouter>(m);
      const auto profiles=router->profiles();auto* names=[NSMutableArray array];
      for(const auto& p:profiles)[names addObject:@{@"eligible":@(p.eligible),
          @"preference":@(p.preference.c_str()),@"reason":@(p.reason.c_str())}];
      result[@"profiles"]=names;
      std::vector<Mode> order(std::begin(modes),std::end(modes));
      for(int r=0;r<o.rounds;++r){
        int i=0;
        for(auto mode:order)@autoreleasepool{
          auto* d=paced(m,o,input,router,mode,r+1,i++,log);[runs addObject:d];
          std::cerr<<"paced "<<r+1<<" "<<mode.name<<" timely="<<[d[@"timely"] intValue]
                   <<"/"<<[d[@"frames"] intValue]<<" p99="<<[d[@"p99_ms"] doubleValue]
                   <<" max_error="<<[d[@"max_abs_error"] doubleValue]<<"\n";
        }
        std::reverse(order.begin(),order.end());
      }
    }
    NSData* json=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nil];
    check(json,"cannot serialize energy report");
    std::cout.write(static_cast<const char*>(json.bytes),json.length)<<'\n';return 0;
  } catch(const std::exception& e){std::cerr<<"voiceflow_energy: "<<e.what()<<'\n';return 1;}}
}
