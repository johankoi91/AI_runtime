#define ACCELERATE_NEW_LAPACK
// Reuse the energy recorder's clock pair, usage accounting and signposts.
// Build as a separate executable; no production inference paths are modified.
#include "voiceflow_energy_common.h"
#include "../src/hush_coreml_model.h"
#include "runtime/graph_partition.h"
#import <Accelerate/Accelerate.h>

namespace {
constexpr int channels_in=256, channels_out=640, digits=12;
struct BatchOptions {
  int width=32,seconds=3,rounds=2;
  bool raw_only=false,always=false,cpu_tanh=false;
  BatchOptions(int argc,char** argv){
    check(argc>=4,"usage: voiceflow_ane_batch MODEL A.wav B.wav [--width 32|64] [--seconds 3] [--rounds 2] [--raw-only|--always-compensate] [--cpu-tanh]");
    for(int i=4;i<argc;++i){
      std::string k=argv[i];
      if(k=="--raw-only"){raw_only=true;continue;}
      if(k=="--always-compensate"){always=true;continue;}
      if(k=="--cpu-tanh"){cpu_tanh=true;continue;}
      check(++i<argc,"missing option value");
      const std::string s=argv[i];int n=0;
      auto r=std::from_chars(s.data(),s.data()+s.size(),n);
      check(r.ec==std::errc{} && r.ptr==s.data()+s.size(),"expected an integer option");
      if(k=="--width")width=n;
      else if(k=="--seconds")seconds=n;
      else if(k=="--rounds")rounds=n;
      else throw std::invalid_argument("unknown option: "+k);
    }
    check((width==32||width==64)&&seconds>=1&&seconds<=120&&rounds>=1&&rounds<=8&&
          !(raw_only&&always),"invalid batch options");
  }
};

struct BatchSet {
  int width;
  std::vector<float> w;
  std::vector<Audio> x,gold;
  BatchSet(const HushModel& m,const Audio& a,const Audio& b,int count):width(count){
    auto part=find_hush_df_projection(m.df_decoder);
    check(part && !part->nodes.empty(),"DF terminal projection is unsupported");
    auto& mat=m.df_decoder.initializer(m.df_decoder.nodes.at(part->nodes.front()).inputs.at(1));
    check(mat.values.size()==channels_in*channels_out,"DF projection dimensions");
    w=mat.values;
    const int batches=64/width;
    x.assign(batches,Audio(channels_in*width));
    gold.assign(batches,Audio(channels_out*width));
    // Each lane has its own actual 24-hop speech history. The 32-wide run
    // alternates two adjacent activations of each independent stream.
    for(int lane=0;lane<width;++lane){
      auto plan=HushPlan::compile(m);check(bool(plan),"unsupported graph");
      HushFrontend front(m.config);
      const auto& main_audio=lane%2?b:a;const auto& bg=lane%2?a:b;
      const auto ratio=std::sqrt(energy(main_audio)/energy(bg))*std::pow(10.,-18./20.);
      for(int t=0;t<24+batches;++t){
        Audio audio(hop);
        for(unsigned j=0;j<hop;++j){
          const auto pos=t*hop+j;
          audio[j]=float(.72*(main_audio[(pos+7013*lane)%main_audio.size()]+ratio*bg[(pos+3931*lane)%bg.size()]));
        }
        auto f=front.process(AudioFrame::mono_16k(std::move(audio)));
        float mask[32],coefs[640];
        plan->run(f.erb.data<float>(),f.df.data<float>(),mask,coefs);
        if(t<24)continue;
        OnnxStreamState enc,erb,df;plan->export_state(enc,erb,df);
        const auto& h=df.recurrent.at("/df_gru/gru/GRU_2");
        check(h.numel()==channels_in,"unexpected terminal GRU size");
        for(int i=0;i<channels_in;++i)x[t-24][i*width+lane]=h.data<float>()[i];
      }
    }
    for(int bidx=0;bidx<batches;++bidx)
      for(int j=0;j<channels_out;++j)for(int z=0;z<width;++z){
        double sum=0;
        for(int k=0;k<channels_in;++k)sum+=double(w[k*channels_out+j])*x[bidx][k*width+z];
        gold[bidx][j*width+z]=float(std::tanh(sum));
      }
  }
  void cpu(const Audio& input,Audio& out)const{
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,channels_out,width,channels_in,1.f,
                w.data(),channels_out,input.data(),width,0.f,out.data(),width);
    for(float& y:out)y=std::tanh(y);
  }
};

// Balanced base-four digits in [-2,2]. The absolute sum of each integer
// 256-term dot product is <=1024, representable even with FP16 accumulation.
// Model output is dequantized and activated on the host after reduction.
double unit_scale(const Audio& a){
  double peak=0;
  for(float v:a)peak=std::max(peak,std::abs(double(v)));
  return peak?std::exp2(std::ceil(std::log2(peak))):1.;
}
Bytes graph_bytes(const BatchSet& data,int levels,double scale,bool fused){
  const int out=channels_out*levels;
  auto feature=[&](const char* name,int c){
    auto dims=integer(1,1)+integer(1,c)+integer(1,1)+integer(1,data.width)+integer(2,MLMultiArrayDataTypeFloat32);
    return field(1,name)+field(3,field(5,dims));
  };
  Audio kernel(out*channels_in);
  for(int k=0;k<channels_in;++k)for(int j=0;j<channels_out;++j){
    float v=data.w[k*channels_out+j];
    if(levels==1)kernel[j*channels_in+k]=v;
    else{
      double r=v/scale;
      for(int d=0;d<levels;++d){
        double n=std::nearbyint(r);r=(r-n)*4.;
        kernel[(d*channels_out+j)*channels_in+k]=float(n);
      }
    }
  }
  const auto conv=integer(1,out)+integer(2,channels_in)+integer(10,1)+integer(20,1)+integer(20,1)+
    integer(30,1)+integer(30,1)+integer(40,1)+integer(40,1)+field(50,{})+field(90,floats(kernel));
  Bytes net=field(1,field(1,"df_batch")+field(2,"x")+field(3,fused?"v":"y")+field(100,conv));
  if(fused)net+=field(1,field(1,"df_tanh")+field(2,"v")+field(3,"y")+field(130,field(30,{})));
  return integer(1,4)+field(2,field(1,feature("x",channels_in))+field(10,feature("y",out)))+
         field(500,net+integer(5,1));
}
struct MLBatch {
  const int width,levels;
  const bool fused;
  double scale;
  Audio in,out,residual;
  ModelFiles files;
  MLModel* model=nil;
  MLDictionaryFeatureProvider* provider=nil;
  MLMultiArray* backing=nil;
  MLPredictionOptions* options=nil;
  NSDictionary* plan=nil;
  U64 predictions=0;
  MLBatch(const BatchSet& data,bool compensate,bool cpu_tanh)
      :width(data.width),levels(compensate?digits:1),fused(!compensate&&!cpu_tanh),
       scale(compensate?unit_scale(data.w):1.),in(channels_in*width),out(channels_out*width*levels),
       residual(channels_in*width){
    auto* config=[MLModelConfiguration new];
    if(@available(macOS 13,*))config.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    else throw std::runtime_error("Core ML CPU and Neural Engine requires macOS 13");
    files.compile(graph_bytes(data,levels,scale,fused));
    NSError* e=nil;
    model=[MLModel modelWithContentsOfURL:files.compiled configuration:config error:&e];
    if(!model)fail("load Hush DF batch",e);
    plan=compute_plan(files.compiled,config);
    auto wrap=[&](Audio& a,int c){
      NSError* error=nil;
      auto* v=[[MLMultiArray alloc] initWithDataPointer:a.data() shape:@[@1,@(c),@1,@(width)]
        dataType:MLMultiArrayDataTypeFloat32 strides:@[@(width*c),@(width),@(width),@1]
        deallocator:nil error:&error];
      if(!v)fail("bind batch storage",error);
      return v;
    };
    auto* x=wrap(in,channels_in);backing=wrap(out,channels_out*levels);
    provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:
      @{@"x":[MLFeatureValue featureValueWithMultiArray:x]} error:&e];
    if(!provider)fail("Core ML input feature",e);
    options=[MLPredictionOptions new];options.outputBackings=@{@"y":backing};
  }
  void predict(){
    NSError* e=nil;
    auto result=[model predictionFromFeatures:provider options:options error:&e];
    if(!result)fail("predict Hush DF batch",e);
    ++predictions;
    MLMultiArray* y=[result featureValueForName:@"y"].multiArrayValue;
    check(y && y.dataType==MLMultiArrayDataTypeFloat32 && [y.shape isEqualToArray:backing.shape],
          "wrong batch output shape");
    if(y==backing)return;
    auto* dst=out.data();const int n=channels_out*levels,w=width;
    [y getBytesWithHandler:^(const void* bytes,NSInteger) {
      auto* src=static_cast<const float*>(bytes);
      NSInteger channel=y.strides[1].integerValue,column=y.strides[3].integerValue;
      for(int j=0;j<n;++j)for(int z=0;z<w;++z)dst[j*w+z]=src[j*channel+z*column];
    }];
  }
  void apply(const Audio& input,Audio& result){
    if(levels==1){
      std::copy(input.begin(),input.end(),in.begin());predict();
      std::copy(out.begin(),out.end(),result.begin());
      if(!fused)for(float& y:result)y=std::tanh(y);
      return;
    }
    const double input_scale=unit_scale(input);
    for(std::size_t i=0;i<in.size();++i)residual[i]=float(input[i]/input_scale);
    std::fill(result.begin(),result.end(),0.f);
    for(int a=0;a<levels;++a){
      for(std::size_t i=0;i<in.size();++i){
        in[i]=std::nearbyint(residual[i]);residual[i]=(residual[i]-in[i])*4.f;
      }
      predict();
      for(int b=0;b<levels;++b){
        float factor=float(std::ldexp(scale*input_scale,-2*(a+b)));
        auto* ptr=out.data()+result.size()*b;
        for(std::size_t j=0;j<result.size();++j)result[j]+=factor*ptr[j];
      }
    }
    for(float& y:result)y=std::tanh(y);
  }
};
struct Accuracy {
  double maximum=0;U64 checked=0,violations=0,nonfinite=0;
  void add(const Audio& gold,const Audio& output){
    for(std::size_t j=0;j<gold.size();++j){
      double e=std::abs(double(gold[j])-output[j]);++checked;
      if(!std::isfinite(e)){++nonfinite;++violations;continue;}
      violations+=e>tolerance;maximum=std::max(maximum,e);
    }
  }
  bool pass()const{return checked && !violations;}
  NSDictionary* json()const{
    return @{@"checked":@(checked),@"violations":@(violations),@"nonfinite":@(nonfinite),
             @"max_abs":@(maximum),@"pass":@(pass())};
  }
};
struct BatchPath {
  std::string name,reason;
  std::unique_ptr<MLBatch> model;
  Accuracy preflight;
  bool idle=false;
  void evaluate(const BatchSet& data,std::size_t i,Audio& out){
    if(model)model->apply(data.x[i],out);else data.cpu(data.x[i],out);
  }
  BatchPath(const BatchSet& data,const char* policy,bool cpu_tanh):name(policy){
    idle=name=="idle";if(idle)return;
    try{
      @try {
        if(name!="cpu")model=std::make_unique<MLBatch>(data,name=="coreml_compensated",cpu_tanh);
        Audio output(channels_out*data.width);
        for(std::size_t i=0;i<8;++i)@autoreleasepool{
          auto k=i%data.x.size();evaluate(data,k,output);preflight.add(data.gold[k],output);
        }
      } @catch(NSException* e){reason=e.reason.UTF8String?:"Core ML setup exception";}
    }catch(const std::exception& e){reason=e.what();}
  }
};

NSDictionary* observe(const BatchSet& data,BatchPath& p,const BatchOptions& opts,int round,int order,os_log_t log){
  Audio y(channels_out*data.width);
  Window w(log);
  Accuracy acc;
  U64 loops=0;double checksum=0;
  const auto start_count=p.model?p.model->predictions:0;
  std::this_thread::sleep_for(1s);
  w.start(p.name.c_str(),round,order);
  const auto end=w.origin+std::chrono::seconds(opts.seconds);
  if(p.idle||!p.reason.empty())std::this_thread::sleep_until(end);
  else {
    try {
      @try{
        while(Clock::now()<end)@autoreleasepool{
          auto i=loops%data.x.size();
          p.evaluate(data,i,y);acc.add(data.gold[i],y);
          if(std::isfinite(y[loops%y.size()]))checksum+=y[loops%y.size()];
          ++loops;
        }
      }@catch(NSException* e){p.reason=e.reason.UTF8String?:"Core ML execution exception";}
    }catch(const std::exception& e){p.reason=e.what();}
  }
  w.finish();
  const auto complete=p.reason.empty() && (p.idle||loops);
  const auto qualified=complete && !p.idle && p.preflight.pass() && acc.pass();
  auto* r=w.report(p.name.c_str(),round,order);
  const double duration=[r[@"duration_s"] doubleValue];
  auto* reason=p.reason.empty()?(p.idle||qualified?@"":@"accuracy_gate_failed"):@(p.reason.c_str());
  [r addEntriesFromDictionary:@{@"complete":@(complete),@"qualified":@(qualified),@"reason":reason,
    @"width":@(data.width),@"calls":@(loops),@"coreml_calls":@(p.model?p.model->predictions-start_count:0),
    @"streams_processed":@(loops*data.width),@"calls_per_s":@(loops/duration),
    @"projections_per_s":@(loops*data.width/duration),@"checksum":@(checksum),
    @"us_per_batch":loops?(id)@(duration*1e6/loops):(id)NSNull.null,@"preflight":p.preflight.json(),
    @"accuracy_pass":p.idle?(id)NSNull.null:(id)@(qualified),@"max_abs_error":@(acc.maximum),
    @"violations":@(acc.violations),@"nonfinite":@(acc.nonfinite),@"checked":@(acc.checked),
    @"device_plan":p.model?p.model->plan:@{},@"compensation_digits":@(p.model?p.model->levels:0),
    @"tanh_in_graph":@(p.model&&p.model->fused)}];
  return r;
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool {try{
    BatchOptions opts(argc,argv);
    auto m=HushModel::load(argv[1]);
    auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
    check(a.size()>=16000&&b.size()>=16000&&energy(a)>0&&energy(b)>0,"insufficient speech input");
    BatchSet data(m,a,b,opts.width);
    std::vector<std::unique_ptr<BatchPath>> paths;
    for(auto* name:{"idle","cpu","coreml"})paths.emplace_back(std::make_unique<BatchPath>(data,name,opts.cpu_tanh));
    if(opts.always||(!opts.raw_only&&!paths.back()->preflight.pass()))
      paths.emplace_back(std::make_unique<BatchPath>(data,"coreml_compensated",true));
    auto log=os_log_create("org.voiceflow.hardware","pointsOfInterest");
    auto* runs=[NSMutableArray array];auto* hashes=[NSMutableArray array];
    for(const auto& x:data.x)[hashes addObject:digest(x)];
    for(int round=1;round<=opts.rounds;++round){
      int order=0;
      for(auto& p:paths)@autoreleasepool {
        auto* row=observe(data,*p,opts,round,order++,log);[runs addObject:row];
        std::cerr<<round<<" "<<p->name<<" calls="<<[row[@"calls"] unsignedLongLongValue]
                 <<" max_abs="<<[row[@"max_abs_error"] doubleValue]<<" violations="
                 <<[row[@"violations"] unsignedLongLongValue]<<" "<<[row[@"reason"] UTF8String]<<"\n";
      }
      std::reverse(paths.begin(),paths.end());
    }
    std::this_thread::sleep_for(1s);
    auto* d=@{@"mode":@"ane_batch",@"device":sysinfo("machdep.cpu.brand_string"),@"pid":@(getpid()),
      @"os":sysinfo("kern.osproductversion"),@"width":@(opts.width),@"rounds":@(opts.rounds),
      @"seconds":@(opts.seconds),@"activation_count":@64,@"warmup_calls":@8,@"guard_idle_s":@1,
      @"tolerance":@(tolerance),@"input_sha256":hashes,@"runs":runs,@"signpost":@"VoiceFlowEnergy",
      @"scope":@"Independent Hush histories. 1x1 convolution with width equal to the number of streams. Every output is compared to a Float64 dot product and tanh. Raw precision failures are retained for diagnostics and excluded from qualified routes. Reported timing includes validation. Core ML preference alone does not prove ANE execution."};
    auto* bytes=[NSJSONSerialization dataWithJSONObject:d options:NSJSONWritingSortedKeys error:nil];
    check(bytes,"cannot serialize batch report");
    std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
    return 0;
  }catch(const std::exception& e){std::cerr<<"voiceflow_ane_batch: "<<e.what()<<'\n';return 1;}}
}
