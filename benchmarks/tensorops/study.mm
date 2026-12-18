// Experimental dispatch is compiled into this executable only.
#include "voiceflow_energy_common.h"
#include "runtime/hush_df_metal.h"
#include "runtime/detail/hush_dft_accelerate.h"
#include "study_context.h"
#include <bit>

namespace {
using Sync=HushStreamSession;
struct Mode { const char* name; unsigned mask; bool split; };
constexpr Mode cases[]={
  {"shader",0,false},{"out_half",32,false},{"gru_half",31,false},{"all_half",63,false},
  {"out_split",32,true},{"df_split",28,true},{"gru_split",31,true},
  {"all_split",63,true},{"enc_erb_split",3,true},
  {"out_float",32,false},{"gru_float",31,false},{"all_float",63,false}
};
struct Source {
  Batch samples;
  Audio oracle;
  Source(const HushModel& m,const Audio& a,const Audio& b,int j,int ticks){
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    const double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    PlannedCPU cpu(nullptr,PlannedCPU::Transform::Neon);
    Sync reference(m,cpu);
    MemoryPool pool;
    for(int t=0;t<=ticks;++t){
      Audio data(hop);
      if(t<ticks)for(size_t k=0;k<hop;++k) {
        auto i=t*hop+k;
        data[k]=float(.72*(x[(i+j*7013)%x.size()]+ratio*y[(i+j*3931)%y.size()]));
      }
      samples.push_back(AudioFrame::mono_16k(std::move(data)));
      pool.reset();
      auto pcm=reference.process_audio(samples.back(),"feat_erb","feat_spec","m",cpu,pool);
      if(t)oracle.insert(oracle.end(),pcm.samples().begin(),pcm.samples().end());
    }
  }
};
struct Stream {
  Sync session;
  SpeechGuard guard;
  MemoryPool pool;
  explicit Stream(const HushPlan& plan,const PlannedCPU& cpu):session(plan,cpu){}
  void reset(){session.reset();guard.reset();}
};
double max_delta(const float* a,const float* b,size_t size){
  double d=0;
  for(size_t i=0;i<size;++i){
    check(std::isfinite(a[i])&&std::isfinite(b[i]),"invalid values");
    d=std::max(d,std::abs(double(a[i])-b[i]));
  }
  return d;
}
struct Validation {
  double state=0,projection=0,pcm=0,wet=0;
  NSString* hash=nil;
};
struct Experiment {
  int count,ticks;
  PlannedCPU cpu{nullptr,PlannedCPU::Transform::Fast};
  HushDFMetal device;
  vf_tensor::Kernels half,split;
  std::unique_ptr<vf_tensor::Kernels> fp32;
  std::vector<Source> sources;
  std::vector<std::unique_ptr<Stream>> streams;
  std::vector<Sync::Lane> lanes;
  std::vector<AudioFrame> frames;
  Audio pcm,guarded;
  // Validation buffer: the five new GRU states and both decoder projections.
  Audio golden;
  std::array<Validation,std::size(cases)> validation{};
  Experiment(const HushModel& m,const Audio& a,const Audio& b,id<MTLDevice> gpu,int n,int steps)
     :count(n),ticks(steps),device(m,n),half(gpu,m,n,false),split(gpu,m,n,true),
      lanes(n),pcm(n*steps*hop),guarded(pcm.size()),golden((steps+1)*n*2048){
    device.enable_full();
    auto plan=HushPlan::compile(m);
    check(bool(plan),"no static plan");
    for(int j=0;j<n;++j){
      sources.emplace_back(m,a,b,j,steps);
      streams.push_back(std::make_unique<Stream>(*plan,cpu));
    }
  }
  void step_audio(int t){
    for(int j=0;j<count;++j){
      auto& s=*streams[j];
      s.pool.reset();
      lanes[j]={&s.session,&sources[j].samples[t],&s.pool};
    }
    check(Sync::process_synchronized(lanes,device,frames,Sync::BatchPolicy::MetalAllGRU),
          "unexpected CPU replay");
    if(t)for(int j=0;j<count;++j){
      PCM dry,wet;
      auto offset=((t-1)*count+j)*hop;
      std::copy_n(sources[j].samples[t-1].samples().begin(),hop,dry.begin());
      std::copy_n(frames[j].samples().begin(),hop,wet.begin());
      std::copy_n(wet.begin(),hop,pcm.data()+offset);
      streams[j]->guard.apply(dry,wet);
      std::copy_n(wet.begin(),hop,guarded.data()+offset);
    }
  }
  void select(Mode m){
    vf_tensor::study={m.split?&split:(fp32?fp32.get():&half),m.mask};
    for(auto& s:streams)s->reset();
  }
  void counters(Mode m){
    const auto& probe=vf_tensor::study;
    check(probe.recurrent==uint64_t(ticks+1)*std::popcount(m.mask&31u) &&
          probe.projections==uint64_t(ticks+1)*((m.mask>>5)&1u),"unexpected TensorOps dispatch count");
  }
  void compare(int index,int t){
    auto& v=validation[index];
    float* g=golden.data()+t*count*2048;
    auto record=[&](const float* values,int width,double& d){
      if(index==0)std::copy_n(values,count*width,g);
      d=std::max(d,max_delta(values,g,count*width));g+=count*width;
    };
    record(device.extra_next(),512,v.state);
    record(device.next(),768,v.state);
    record(device.erb_projection(),128,v.projection);
    record(device.projection(),640,v.projection);
  }
  NSDictionary* qualify(int index){
    const Mode mode=cases[index];
    auto& v=validation[index];
    select(mode);
    for(int t=0;t<=ticks;++t) { @autoreleasepool{step_audio(t);compare(index,t);} }
    counters(mode);
    for(int j=0;j<count;++j){
      SpeechGuard guard;
      for(int t=0;t<ticks;++t){
        PCM dry,ref;
        auto offset=(t*count+j)*hop;
        std::copy_n(sources[j].samples[t].samples().begin(),hop,dry.begin());
        std::copy_n(sources[j].oracle.begin()+t*hop,hop,ref.begin());
        v.pcm=std::max(v.pcm,max_delta(pcm.data()+offset,ref.data(),hop));
        guard.apply(dry,ref);
        v.wet=std::max(v.wet,max_delta(guarded.data()+offset,ref.data(),hop));
      }
    }
    v.hash=digest(pcm);
    auto& k=*vf_tensor::study.kernel;
    return @{@"path":@(mode.name),@"mask":@(mode.mask),@"split":@(mode.split),
      @"max_state":@(v.state),@"max_projection":@(v.projection),@"max_pcm":@(v.pcm),
      @"max_protected":@(v.wet),@"samples":@(pcm.size()),@"pcm_sha256":v.hash,
      @"passed":@(v.state<=2e-4 && v.projection<=2e-4 && v.pcm<=tolerance && v.wet<=tolerance),
      @"padded_columns":@(mode.mask?k.matmul_threads(count):0),
      @"extra_weight_bytes":@(mode.mask?k.weight_bytes():0),
      @"extra_workspace_bytes":@(mode.mask?k.workspace_bytes():0)};
  }
  NSDictionary* trial(int index,int round,int order,bool paced){
    const auto mode=cases[index];
    select(mode);
    for(int i=0;i<8;++i)step_audio(i);
    select(mode);
    std::vector<double> gpu(ticks+1),wall(ticks+1),ready(ticks);
    Window w(OS_LOG_DEFAULT);
    if(paced)std::this_thread::sleep_for(100ms);
    w.start(mode.name,round,order);
    for(int t=0;t<=ticks;++t){
      @autoreleasepool{
        if(paced&&t)std::this_thread::sleep_until(w.origin+t*step);
        const auto start=Clock::now();
        step_audio(t);
        const auto end=Clock::now();
        gpu[t]=device.gpu_us();
        wall[t]=ms(start,end)*1000;
        if(t)ready[t-1]=ms(w.origin+(t-1)*step,end);
      }
    }
    w.finish();
    counters(mode);
    check([digest(pcm) isEqual:validation[index].hash],"different PCM in timed pass");
    auto* row=w.report(mode.name,round,order);
    auto record=[&](NSString* key,const auto& data){
      NSMutableArray* values=[NSMutableArray array];
      for(auto x:data)[values addObject:@(x)];
      row[key]=values;
    };
    record(@"gpu_us",gpu);record(@"hop_us",wall);
    if(paced)record(@"ready_ms",ready);
    row[@"commands"]=@(ticks+1);
    row[@"tensor_gru_calls"]=@(vf_tensor::study.recurrent);
    row[@"tensor_out_calls"]=@(vf_tensor::study.projections);
    row[@"pcm_sha256"]=validation[index].hash;
    return row;
  }
};
}
int main(int argc,char** argv){
  @autoreleasepool{
    try{
      check(argc==8||(argc==9&&std::string(argv[8])=="--fp32"),"usage: study model a.wav b.wav streams ticks rounds hot|paced [--fp32]");
      auto model=HushModel::load(argv[1]);
      auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
      const int n=std::stoi(argv[4]),ticks=std::stoi(argv[5]),rounds=std::stoi(argv[6]);
      bool paced=std::string(argv[7])=="paced";
      check(n>=1&&n<=128&&ticks>=8&&ticks<=400&&rounds>=1&&rounds<=9&&
        (paced||std::string(argv[7])=="hot"),"invalid parameters");
      auto gpu=MTLCreateSystemDefaultDevice();
      check(gpu!=nil&&[gpu.name isEqualToString:@"Apple M5 Pro"],"requires Apple M5 Pro");
      Experiment e(model,a,b,gpu,n,ticks);
      NSMutableArray *checks=[NSMutableArray array],*trials=[NSMutableArray array];
      if(argc==9)e.fp32=std::make_unique<vf_tensor::Kernels>(gpu,model,n,false,true);
      for(int i=0;i<int(std::size(cases));++i){
        if(i && (e.fp32?i<9:i>=9))continue;
        auto d=e.qualify(i);
        [checks addObject:d];
        std::cerr<<cases[i].name<<" state="<<e.validation[i].state<<" pcm="<<e.validation[i].pcm<<std::endl;
      }
      e.golden.clear(); e.golden.shrink_to_fit();
      // Preserve failed precision cases in the exploratory run. Only compare
      // compensated variants and the production reference under pacing.
      std::vector<int> modes=paced?std::vector<int>{0,4,5,6,7,8}:std::vector<int>{0,1,2,3,4,5,6,7,8};
      if(e.fp32)modes={0,9,10,11};
      for(int r=0;r<rounds;++r)for(int k=0;k<int(modes.size());++k){
        int mode=modes[(k+r)%modes.size()];
        [trials addObject:e.trial(mode,r+1,k+1,paced)];
      }
      NSDictionary* result=@{@"device":gpu.name,@"os":sysinfo("kern.osproductversion"),@"streams":@(n),
        @"ticks":@(ticks),@"rounds":@(rounds),@"paced":@(paced),@"reference":@"HushPlan Neon CPU, FP32",
        @"input_sha256":@[digest(a),digest(b)],@"checks":checks,@"trials":trials};
      NSData* bytes=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nullptr];
      check(bytes!=nil,"no valid result");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
    }catch(const std::exception& ex){std::cerr<<ex.what()<<std::endl;return 1;}
  }
}
