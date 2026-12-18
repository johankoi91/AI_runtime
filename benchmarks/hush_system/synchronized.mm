// Synchronized independent audio lanes. Measure a full hop, including
// feature extraction, state, synthesis, guard and the final flush.
#include "voiceflow_energy_common.h"
#include "runtime/hush_df_metal.h"
#include "runtime/detail/hush_dft_accelerate.h"

namespace {
struct Lane {
  HushStreamSession session;
  MemoryPool pool;
  SpeechGuard guard;
  Audio output;
  explicit Lane(const HushModel& m, PlannedCPU& cpu, int n)
      :session(m,cpu),output(n*hop) { check(session.uses_static_plan(),"no HushPlan"); }
};
using Signals = std::vector<Batch>;
Signals signals(const Audio& a,const Audio& b,int count,int n){
  Signals tracks(count);
  for(int j=0;j<count;++j){
    const auto& x=j%2?b:a;
    const auto& y=j%2?a:b;
    double ratio=std::sqrt(energy(x)/energy(y))*std::pow(10.,-18./20.);
    for(int i=0;i<=n;++i){
      Audio z(hop);
      if(i<n)for(size_t k=0;k<hop;++k){
        auto pos=i*hop+k;
        z[k]=float(.72*(x[(pos+j*7013)%x.size()]+ratio*y[(pos+j*3931)%y.size()]));
      }
      tracks[j].push_back(AudioFrame::mono_16k(std::move(z)));
    }
  }
  return tracks;
}
using Outputs=std::vector<Audio>;
Outputs reference(const HushModel& m,const Signals& tracks){
  CPUBackend cpu;
  Outputs result;
  for(const auto& track:tracks){
    HushStreamSession session(m,cpu);
    MemoryPool pool;
    auto& dst=result.emplace_back();
    for(std::size_t i=0;i<track.size();++i){
      pool.reset();
      auto y=session.process_audio(track[i],"feat_erb","feat_spec","m",cpu,pool);
      if(i)dst.insert(dst.end(),y.samples().begin(),y.samples().end());
    }
  }
  return result;
}
NSDictionary* measure(const HushModel& m,HushDFMetal& device,const Signals& tracks,
                      const Outputs& gold,int mode,int round,int order,bool paced){
  const char* names[]={"scalar_dft","neon","neon_metal","switch","auto","vdsp_cpu","vdsp_df","vdsp_all","neon_all","vdsp_alternate","inverse_only"};
  const int count=int(tracks.size()),n=int(tracks[0].size()-1);
  using Transform=PlannedCPU::Transform;
  const bool fast=mode==5||mode==6||mode==7||mode==9;
  if(fast||mode==10) check(detail::hush_dft_accelerate_available(),"vDSP unavailable");
  PlannedCPU cpu(nullptr,fast?Transform::Fast:mode==10?Transform::FastInverse:
                 mode==0?Transform::Scalar:Transform::Neon);
  std::vector<std::unique_ptr<Lane>> streams;
  std::vector<HushStreamSession::Lane> batch(count);
  std::vector<AudioFrame> frames;
  for(int j=0;j<count;++j)streams.push_back(std::make_unique<Lane>(m,cpu,n));
  int launches=0,all_launches=0;
  double gpu=0;
  auto step_audio=[&](int i){
    frames.clear();
    for(int j=0;j<count;++j){
      auto& l=*streams[j];l.pool.reset();
      batch[j]={&l.session,&tracks[j][i],&l.pool};
    }
    const bool full=mode==7||mode==8||(mode==9&&i%2==1);
    if(mode==2||mode==4||mode==6||full||(mode==3&&i%2==1)){
      using Policy=HushStreamSession::BatchPolicy;
      bool used=HushStreamSession::process_synchronized(batch,device,frames,full?Policy::MetalAllGRU:mode==4?Policy::Automatic:Policy::Metal);
      check(used==(mode!=4||count==8||count==32),"unanticipated DF lane selection");
      if(used){gpu+=device.gpu_us();++launches;all_launches+=full;}
    }else{
      for(auto& item:batch)frames.push_back(item.session->process_audio(*item.input,"feat_erb","feat_spec","m",cpu,*item.pool));
    }
    if(i)for(int j=0;j<count;++j)
      std::copy_n(frames[j].samples().begin(),hop,streams[j]->output.data()+(i-1)*hop);
  };
  for(int k=0;k<8;++k)step_audio(k);
  for(auto& l:streams)l->session.reset();
  gpu=0;launches=0;all_launches=0;
  Window window(OS_LOG_DEFAULT);
  std::vector<double> ready(n);
  Outputs guarded(count,Audio(n*hop));
  if(paced)std::this_thread::sleep_for(250ms);
  window.start(names[mode],round,order);
  for(int i=0;i<=n;++i){
    @autoreleasepool{
      if(paced&&i)std::this_thread::sleep_until(window.origin+step*i);
      step_audio(i);
      if(i){
        for(int j=0;j<count;++j){
          PCM dry,wet;
          std::copy_n(tracks[j][i-1].samples().begin(),hop,dry.begin());
          std::copy_n(frames[j].samples().begin(),hop,wet.begin());
          streams[j]->guard.apply(dry,wet);
          std::copy_n(wet.begin(),hop,guarded[j].data()+(i-1)*hop);
        }
        ready[i-1]=ms(window.origin+(i-1)*step,Clock::now());
      }
    }
  }
  window.finish();
  double raw_error=0,guard_error=0;
  for(int j=0;j<count;++j){
    check(streams[j]->session.frame_index()==std::size_t(n+1),"history step mismatch");
    raw_error=std::max(raw_error,error(gold[j],streams[j]->output));
    SpeechGuard guard;
    Audio ref(n*hop);
    for(int i=0;i<n;++i){
      PCM dry,wet;
      std::copy_n(tracks[j][i].samples().begin(),hop,dry.begin());
      std::copy_n(gold[j].data()+i*hop,hop,wet.begin());
      guard.apply(dry,wet);
      std::copy_n(wet.begin(),hop,ref.data()+i*hop);
    }
    guard_error=std::max(guard_error,error(ref,guarded[j]));
  }
  auto* row=window.report(names[mode],round,order);
  row[@"raw_error"]=@(raw_error);row[@"protected_error"]=@(guard_error);
  row[@"gpu_us"]=@(gpu);row[@"gpu_commands"]=@(launches);
  row[@"streams"]=@(count);row[@"steps"]=@(n+1);row[@"frames"]=@(n*count);
  row[@"cpu_ms_per_audio_s"]=@(window.cpu_ms()/(n*.01*count));
  row[@"five_gru_commands"]=@(all_launches);
  row[@"average_cpu_cores"]=@(window.cpu_ms()/ms(window.origin,window.stop));
  row[@"gpu_resource_bytes"]=@(device.allocated_bytes());
  row[@"shared_dft_bytes"]=@(detail::hush_dft_simd_bytes);
  if(paced){
    NSMutableArray* trace=[NSMutableArray array];
    for(auto t:ready)[trace addObject:@(t)];
    row[@"ready_ms"]=trace;
    std::sort(ready.begin(),ready.end());
    row[@"ready_p99_ms"]=@(ready[(n*99+99)/100-1]);
    row[@"late_frames"]=@((ready.end()-std::upper_bound(ready.begin(),ready.end(),30.))*count);
  }
  std::cerr<<count<<" "<<names[mode]<<" CPU="<<window.cpu_ms()/(n*.01*count)
           <<" raw="<<raw_error<<" guard="<<guard_error<<" gpu/step="<<gpu/(n+1)<<std::endl;
  check(raw_error<=5e-5 && guard_error<=5e-5,"Hush PCM mismatch");
  return row;
}
} // namespace
int main(int argc,char** argv){
  @autoreleasepool{
    try{
      check(argc==4||argc==7||argc==8,"synchronized MODEL A B [streams seconds rounds]");
      const auto model=HushModel::load(argv[1]);
      const auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
      check(!a.empty()&&!b.empty(),"missing source");
      bool timed=argc>=7;
      bool automatic=argc==8 && std::string(argv[7])=="--auto";
      bool study=argc==8 && std::string(argv[7])=="--cpu-study";
      check(argc!=8 || automatic || study,"unknown option");
      int n=timed?std::stoi(argv[5])*100:32,rounds=timed?std::stoi(argv[6]):1;
      check(n>=8&&n<=3000&&rounds>0&&rounds<=12,"invalid test size");
      auto counts=timed?std::vector<int>{std::stoi(argv[4])}:std::vector<int>{1,3,7,8,32,128};
      NSMutableArray* results=[NSMutableArray array];
      for(int count:counts){
        check(count>0&&count<=128,"invalid sessions");
        HushDFMetal device(model,count);
        if (study||!timed) device.enable_full();
        auto tracks=signals(a,b,count,n);
        auto gold=reference(model,tracks);
        const std::vector<int> modes=!timed?std::vector<int>{0,1,2,3,4,5,6,7,8,9,10}:
            study?std::vector<int>{4,5,6,7}:automatic?std::vector<int>{1,4}:std::vector<int>{0,1,2};
        for(int r=0;r<rounds;++r)for(int k=0;k<int(modes.size());++k) {
          int mode=modes[(r+k)%modes.size()];
          [results addObject:measure(model,device,tracks,gold,mode,r+1,k+1,timed)];
        }
      }
      auto* data=[NSJSONSerialization dataWithJSONObject:@{@"device":sysinfo("machdep.cpu.brand_string"),
        @"os":sysinfo("kern.osproductversion"),@"paced":@(timed),@"runs":results,
        @"input_sha256":@[digest(a),digest(b)]} options:NSJSONWritingSortedKeys error:nullptr];
      check(data!=nil,"invalid report");
      std::cout.write(static_cast<const char*>(data.bytes),data.length)<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
  }
}
