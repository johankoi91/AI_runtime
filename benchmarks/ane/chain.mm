// A separate executable. No experimental path is registered in the app.
#include "voiceflow_energy_common.h"
#include "runtime/hush_df_metal.h"
#include "ane_io.h"
#include "bridge.h"
#include <filesystem>
#include <map>

namespace {
using ML=vfane::Model;
using Sync=HushStreamSession;
using namespace std::chrono_literals;
struct Route : vfane::Override {
  int n;
  bool tile;
  ML *encoder, *decoder, *gru;
  Audio h01,h234,gains,df;
  double enc_ms=0,dec_ms=0,gru_ms=0;
  Route(int count, bool tiled,ML* a,ML* b,ML* c)
    :n(count),tile(tiled),encoder(a),decoder(b),gru(c),
     h01(n*512),h234(n*768),gains(n*128),df(n*640){
    enc=a;dec=b;recurrent=c;
    extra=h01.data();states=h234.data();erb=gains.data();projection=df.data();
    if(a){
      check(a->input_count("erb")==size_t(n*96)&&a->input_count("spec")==size_t(n*384)&&
            a->output_count("c0")==size_t(n*1024)&&a->output_count("c1")==size_t(n*512),"encoder dimensions");
    }
    if(b)check(b->input_count("x")==size_t(n*128)&&b->output_count("mask")==size_t(n*32),"decoder dimensions");
    if(c)check(c->input_count("x")==size_t(n*128)&&c->output_count("proj")==size_t(n*640),"GRU dimensions");
    if(a||b)for(int j=0;j<4;++j){
      auto sz=size_t(n*16)*(j==0?32:j==1?16:8);const char* key=names[j];
      if(a)check(a->output_count(key)==sz,"skip output");
      if(b)check(b->input_count(key)==sz,"skip input");
    }
  }
  static constexpr const char* names[]={"e0","e1","e2","e3"};
  static constexpr int widths[]={32,16,8,8};
  using Ptr=float* vfane::Row::*;
  static constexpr Ptr skips[]={&vfane::Row::e0,&vfane::Row::e1,&vfane::Row::e2,&vfane::Row::e3};
  template<bool Read>
  void copy(Ptr key,int channels,int width,ML* graph,const char* name){
    auto a=Read?const_cast<float*>(graph->output(name)):graph->input(name);
    for(int s=0;s<n;++s){
      auto b=rows[s].*key;
      const int block=tile?width:channels*width;
      for(int c=0;c<(tile?channels:1);++c){
        auto p=a+(tile?(c*n+s)*width:s*block);
        if constexpr(Read) std::copy_n(p,block,b+c*block);
        else std::copy_n(b+c*block,block,p);
      }
    }
  }
  void encode(size_t count)override{
    auto start=Clock::now();check(count==size_t(n),"batch width mismatch");
    copy<false>(&vfane::Row::erb,3,32,encoder,"erb");
    copy<false>(&vfane::Row::spec,6,64,encoder,"spec");
    encoder->predict();
    for(int i=0;i<4;++i)copy<true>(skips[i],16,widths[i],encoder,names[i]);
    copy<true>(&vfane::Row::c0,16,64,encoder,"c0");
    copy<true>(&vfane::Row::c1,16,32,encoder,"c1");
    enc_ms+=ms(start,Clock::now());
  }
  void decode(size_t count,const float* src)override{
    auto start=Clock::now();check(count==size_t(n),"decoder count");
    float* x=decoder->input("x");
    for(int s=0;s<n;++s)for(int i=0;i<16;++i)for(int k=0;k<8;++k)
      x[(tile?i*n+s:s*16+i)*8+k]=src[s*128+16*k+i];
    for(int i=0;i<4;++i)copy<false>(skips[i],16,widths[i],decoder,names[i]);
    decoder->predict();copy<true>(&vfane::Row::mask,1,32,decoder,"mask");
    dec_ms+=ms(start,Clock::now());
  }
  void recur(size_t count,const float* x,const float* a,const float* b)override{
    auto start=Clock::now();check(count==size_t(n),"recurrent count");
    auto pack=[&](const char* name,const float* src,int cols,int stride){
      float* dst=gru->input(name);
      check(gru->input_count(name)==size_t(n*cols),"recurrent input");
      for(int k=0;k<cols;++k)for(int s=0;s<n;++s)dst[k*n+s]=src[s*stride+k];
    };
    auto unpack=[&](const char* name,float* dst,int cols,int stride){
      auto* src=gru->output(name);
      check(gru->output_count(name)==size_t(n*cols),"recurrent output");
      for(int s=0;s<n;++s)for(int k=0;k<cols;++k)dst[s*stride+k]=src[k*n+s];
    };
    pack("x",x,128,128);
    for(int i=0;i<5;++i){
      char key[]={'h',char('0'+i),0};
      pack(key,i<2?a+i*256:b+(i-2)*256,256,i<2?512:768);
    }
    gru->predict();
    for(int i=0;i<5;++i){
      char key[]={'y',char('0'+i),0};
      unpack(key,i<2?h01.data()+i*256:h234.data()+(i-2)*256,256,i<2?512:768);
    }
    unpack("erb",gains.data(),128,128);unpack("proj",df.data(),640,640);
    gru_ms+=ms(start,Clock::now());
  }
};

struct Source {
  Batch data;
  Audio oracle;
  Source(const HushModel& m,const Audio& a,const Audio& b,int j,int ticks){
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    PlannedCPU cpu(nullptr,PlannedCPU::Transform::Neon);
    Sync ref(m,cpu);MemoryPool pool;
    for(int i=0;i<=ticks;++i){
      Audio pcm(hop);
      if(i<ticks)for(size_t k=0;k<hop;++k)
        pcm[k]=float(.72*(x[(i*hop+k+j*7013)%x.size()]+ratio*y[(i*hop+k+j*3931)%y.size()]));
      data.push_back(AudioFrame::mono_16k(std::move(pcm)));pool.reset();
      auto raw=ref.process_audio(data.back(),"feat_erb","feat_spec","m",cpu,pool);
      if(i)oracle.insert(oracle.end(),raw.samples().begin(),raw.samples().end());
    }
  }
};
struct Session {
  Sync model;
  MemoryPool pool;
  SpeechGuard guard;
  Session(const HushPlan& p,PlannedCPU& cpu):model(p,cpu){}
};
struct Test {
  int n,ticks;
  PlannedCPU cpu{nullptr,PlannedCPU::Transform::Fast};
  HushDFMetal gpu;
  std::vector<Source> src;
  std::vector<std::unique_ptr<Session>> sessions;
  std::vector<Sync::Lane> batch;
  std::vector<AudioFrame> outputs;
  Audio raw,wet,ref_states;
  double max_state=0,max_proj=0;
  Test(const HushModel& m,const Audio& a,const Audio& b,int count,int frames)
      :n(count),ticks(frames),gpu(m,n),batch(n),raw(n*ticks*hop),wet(raw.size()),
       ref_states(size_t(n)*(ticks+1)*2048){
    gpu.enable_full();
    auto p=HushPlan::compile(m);check(bool(p),"missing plan");
    for(int i=0;i<n;++i){
      src.emplace_back(m,a,b,i,ticks);sessions.push_back(std::make_unique<Session>(*p,cpu));
    }
  }
  void reset(Route& r){
    for(auto& s:sessions){s->model.reset();s->guard.reset();}
    r.enc_ms=r.dec_ms=r.gru_ms=0;
  }
  void tick(int t,Route& r,bool capture,bool baseline){
    @autoreleasepool{
      for(int i=0;i<n;++i){
        auto& lane=*sessions[i];lane.pool.reset();
        batch[i]={&lane.model,&src[i].data[t],&lane.pool};
      }
      vfane::experiment=&r;
      check(Sync::process_synchronized(batch,gpu,outputs,Sync::BatchPolicy::MetalAllGRU),"unexpected GPU fallback");
      vfane::experiment=nullptr;
      if(capture){
        auto* p=ref_states.data()+size_t(t)*n*2048;
        auto compare=[&](const float* data,int cols,double& worst){
          for(int k=0;k<n*cols;++k){
            check(std::isfinite(data[k]),"nonfinite state");
            if(baseline)p[k]=data[k];
            worst=std::max(worst,std::abs(double(p[k])-data[k]));
          }p+=n*cols;
        };
        compare(r.recurrent?r.extra:gpu.extra_next(),512,max_state);
        compare(r.recurrent?r.states:gpu.next(),768,max_state);
        compare(r.recurrent?r.erb:gpu.erb_projection(),128,max_proj);
        compare(r.recurrent?r.projection:gpu.projection(),640,max_proj);
      }
      if(!t)return;
      for(int i=0;i<n;++i){
        PCM dry,y;auto off=(size_t(i)*ticks+t-1)*hop;
        std::copy_n(outputs[i].samples().begin(),hop,y.begin());
        std::copy_n(src[i].data[t-1].samples().begin(),hop,dry.begin());
        std::copy_n(y.begin(),hop,raw.data()+off);
        sessions[i]->guard.apply(dry,y);
        std::copy_n(y.begin(),hop,wet.data()+off);
      }
    }
  }
  NSDictionary* qualify(Route& r,bool baseline){
    max_state=max_proj=0;reset(r);
    for(int i=0;i<=ticks;++i)tick(i,r,true,baseline);
    double er=0,ew=0;
    for(int j=0;j<n;++j){
      SpeechGuard guard;
      for(int i=0;i<ticks;++i){
        PCM dry,y;
        std::copy_n(src[j].data[i].samples().begin(),hop,dry.begin());
        std::copy_n(src[j].oracle.data()+i*hop,hop,y.begin());
        size_t off=(size_t(j)*ticks+i)*hop;
        for(size_t k=0;k<hop;++k)er=std::max(er,std::abs(double(y[k])-raw[off+k]));
        guard.apply(dry,y);
        for(size_t k=0;k<hop;++k)ew=std::max(ew,std::abs(double(y[k])-wet[off+k]));
      }
    }
    return @{@"state":@(max_state),@"projection":@(max_proj),@"raw":@(er),@"protected":@(ew),
      @"samples":@(raw.size()),@"sha256":digest(raw),@"wet_sha256":digest(wet),
      @"pass":@(max_state<=2e-4&&max_proj<=2e-4&&er<=5e-5&&ew<=5e-5)};
  }
  NSDictionary* measure(Route& route,NSString* name,int round,int order,NSDictionary* validation,bool paced){
    reset(route);
    for(int i=0;i<6;++i)tick(i,route,false,false);
    reset(route);
    Window clock(OS_LOG_DEFAULT);
    std::vector<double> wall(ticks+1),hw(ticks+1),ready(ticks);
    if(paced)std::this_thread::sleep_for(120ms);
    clock.start(name.UTF8String,round,order);
    for(int i=0;i<=ticks;++i){
      if(i&&paced)std::this_thread::sleep_until(clock.origin+i*step);
      auto start=Clock::now();tick(i,route,false,false);auto finish=Clock::now();
      wall[i]=ms(start,finish)*1000;hw[i]=route.recurrent?0:gpu.gpu_us();
      if(i&&paced)ready[i-1]=ms(clock.origin+(i-1)*step,finish);
    }
    clock.finish();
    auto row=clock.report(name.UTF8String,round,order);
    row[@"cpu_ms_per_audio_s"]=@(clock.cpu_ms()*100/n/ticks);
    row[@"encoder_us"]=@(route.enc_ms*1000/(ticks+1));
    row[@"decoder_us"]=@(route.dec_ms*1000/(ticks+1));
    row[@"recurrent_us"]=@(route.gru_ms*1000/(ticks+1));
    row[@"metal_commands"]=@(route.recurrent?0:ticks+1);
    row[@"coreml_calls"]=@((route.enc+route.dec+route.recurrent)*(ticks+1));
    row[@"sha256"]=digest(raw);row[@"wet_sha256"]=digest(wet);
    row[@"identical"]=@([row[@"sha256"] isEqual:validation[@"sha256"]]&&
                         [row[@"wet_sha256"] isEqual:validation[@"wet_sha256"]]);
    auto array=[](const auto& v){
      auto a=[NSMutableArray array];for(double x:v)[a addObject:@(x)];return a;
    };
    row[@"wall_us"]=array(wall);row[@"gpu_us"]=array(hw);
    if(paced)row[@"ready_ms"]=array(ready);
    std::cerr<<n<<" "<<round<<" "<<name.UTF8String<<" cpu="<<[row[@"cpu_ms_per_audio_s"] doubleValue]<<" match="<<[row[@"identical"] boolValue]<<std::endl;
    return row;
  }
};
} // namespace

int main(int argc,char** argv){
 @autoreleasepool{
  try{
    check(argc==9,"chain MODEL A B N ticks rounds hot|paced PATH_LIST");
    auto model=HushModel::load(argv[1]);
    auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
    int n=std::stoi(argv[4]),ticks=std::stoi(argv[5]),rounds=std::stoi(argv[6]);
    bool paced=std::string(argv[7])=="paced";
    check(n>=1&&n<=128&&ticks>=10&&ticks<=3000&&rounds>=1&&rounds<=12,"invalid study size");
    Test test(model,a,b,n,ticks);
    std::map<std::string,std::unique_ptr<ML>> models;
    auto get=[&](std::string tag,bool host){
      auto key=tag+(host?"-cpu":"-ane");
      auto& entry=models[key];
      if(!entry)entry=std::make_unique<ML>("ane/"+tag+".mlpackage",
          host?MLComputeUnitsCPUOnly:MLComputeUnitsCPUAndNeuralEngine);
      return entry.get();
    };
    NSMutableDictionary* checks=[NSMutableDictionary dictionary];
    NSMutableDictionary* model_info=[NSMutableDictionary dictionary];
    NSMutableArray* runs=[NSMutableArray array];
    std::vector<std::unique_ptr<Route>> paths;
    std::vector<std::string> names;
    std::string list=argv[8];
    for(size_t i=0;i<list.size();){
      auto pos=list.find(',',i);
      auto name=list.substr(i,pos-i);names.push_back(name);
      bool host=name.ends_with("_cpu"),tile=!name.starts_with("batch");
      auto part=host?name.substr(0,name.size()-4):name;
      if(!tile)part=part.substr(6);
      auto conv=[&](std::string key){
        std::string root=part.starts_with("ml")?"models/":"nn/";
        return get(root+key+"-"+(tile?"tile":"batch")+"-"+std::to_string(n)+(root=="nn/"?"-fp32":"-fp16"),host);
      };
      bool both=part=="both"||part=="full";
      bool ml=part=="mlenc"||part=="mldec";
      bool enc=both||part=="enc"||part=="mlenc";
      bool dec=both||part=="dec"||part=="mldec";
      bool rec=part=="rnn"||part=="rnn32"||part=="full";
      check(enc||dec||rec||(name=="shader"&&paths.empty()),"unknown path");
      check(!paths.empty()||name=="shader","need Shader first");
      auto& r=paths.emplace_back(std::make_unique<Route>(n,tile,enc?conv("enc"):nullptr,dec?conv("dec"):nullptr,
          rec?get("models/recurrent-tile-"+std::to_string(n)+(part=="rnn32"?"-fp32":"-fp16"),host):nullptr));
      auto* q=test.qualify(*r,paths.size()==1);
      checks[@(name.c_str())]=q;
      std::cerr<<name<<" state="<<[q[@"state"] doubleValue]<<" raw="<<[q[@"raw"] doubleValue]<<" protected="<<[q[@"protected"] doubleValue]<<std::endl;
      if(pos==std::string::npos)break;
      i=pos+1;
    }
    for(int i=0;i<rounds;++i)for(int j=0;j<int(paths.size());++j){
      auto k=(i+j)%paths.size();
      [runs addObject:test.measure(*paths[k],@(names[k].c_str()),i+1,j+1,checks[@(names[k].c_str())],paced)];
    }
    for(auto& [name,m]:models)model_info[@(name.c_str())]=m->info();
    auto result=@{@"device":sysinfo("machdep.cpu.brand_string"),@"os":sysinfo("kern.osproductversion"),
       @"streams":@(n),@"ticks":@(ticks),@"rounds":@(rounds),@"paced":@(paced),@"runs":runs,
       @"inputs":@[digest(a),digest(b)],@"models":model_info,@"checks":checks};
    auto* data=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nullptr];
    check(data!=nil,"invalid output");std::cout.write(static_cast<const char*>(data.bytes),data.length)<<'\n';
  }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
 }
}
