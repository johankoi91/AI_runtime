// Compare independent real audio histories while changing the GPU plan and
// the physical row assigned to each stream. The oracle always uses Shader.
#include "runtime/hush_df_metal.h"
#include "runtime/hush_plan.h"
#include "runtime/hush_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace runtime;
using Plan = HushGPUPlan;
using Sync = HushStreamSession;
using Audio = std::vector<float>;
constexpr auto full = Sync::BatchPolicy::MetalAllGRU;
constexpr int hop = 160;

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
template<class F> void rejected(F fn) {
  try { fn(); }
  catch (const std::logic_error&) { return; }
  throw std::runtime_error("unsafe Metal submission accepted");
}

struct Comparison {
  std::array<double,5> states{};
  double erb=0, projection=0, pcm=0;
  size_t rows=0, samples=0;

  static void compare(double& worst,const float* a,const float* b,size_t n) {
    for (size_t k=0;k<n;++k) {
      const double error=std::abs(double(a[k])-b[k]);
      require(std::isfinite(error),"nonfinite result");
      worst=std::max(worst,error);
    }
  }
  void check_row(HushDFMetal& a,int i,HushDFMetal& b,int j) {
    for(int layer=0;layer<5;++layer){
      auto state=[layer](HushDFMetal& device,int row){
        return layer<2 ? device.extra_next()+row*512+layer*256
                       : device.next()+row*768+(layer-2)*256;
      };
      compare(states[layer],state(a,i),state(b,j),256);
    }
    compare(erb,a.erb_projection()+128*i,b.erb_projection()+128*j,128);
    compare(projection,a.projection()+640*i,b.projection()+640*j,640);
    ++rows;
  }
  void finish() const {
    std::cout<<"Hush production GPU plans: rows="<<rows<<" samples="<<samples<<" states";
    for(double e:states)std::cout<<" "<<e;
    std::cout<<" erb="<<erb<<" projection="<<projection<<" pcm="<<pcm<<"\n";
    require(*std::max_element(states.begin(),states.end())<=2e-4 &&
            erb<=2e-4 && projection<=2e-4 && pcm<=5e-5,"cooperative graph tolerance");
  }
};

struct Stream {
  Sync mixed;
  std::unique_ptr<Sync> reference;
  MemoryPool pool{16384}, ref_pool{16384};
  AudioFrame frame;
  size_t steps=0;
  Stream(const HushPlan& plan,PlannedCPU& cpu)
      : mixed(plan,cpu),reference(std::make_unique<Sync>(plan,cpu)) {}
};

void exercise(const HushModel& model,HushDFMetal& gpu,const Audio& a,const Audio& b) {
  require(!a.empty()&&!b.empty(),"missing audio");
  auto plan=HushPlan::compile(model);
  require(bool(plan),"invalid Hush checkpoint");
  PlannedCPU cpu(nullptr,PlannedCPU::Transform::Fast);
  HushDFMetal shader(model,128);
  shader.enable_full();
  std::vector<std::unique_ptr<Stream>> streams;
  for(int i=0;i<128;++i)streams.push_back(std::make_unique<Stream>(*plan,cpu));
  Comparison delta;
  std::mt19937 rng(90210);
  enum class Step { Audio, Partial, Flush };
  auto advance=[&](int n,Plan requested,Plan expected,Step phase=Step::Audio) {
    std::vector<Sync::Lane> input(n),reference(n);
    std::vector<int> order(n);
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    for(int i=0;i<n;++i) {
      auto& s=*streams[i];
      s.pool.reset();
      s.ref_pool.reset();
      Audio pcm(hop);
      int valid=phase==Step::Partial?i+1:phase==Step::Flush?0:hop;
      for(int k=0;k<valid;++k){
        const auto pos=s.steps*hop+k;
        pcm[k]=.57f*a[(pos+i*7013)%a.size()]+.18f*b[(pos+i*3931)%b.size()];
      }
      s.frame=AudioFrame::mono_16k(std::move(pcm));
      reference[i]={s.reference.get(),&s.frame,&s.ref_pool};
    }
    for(int j=0;j<n;++j){
      auto& s=*streams[order[j]];
      input[j]={&s.mixed,&s.frame,&s.pool};
    }
    std::vector<AudioFrame> actual, golden;
    require(Sync::process_synchronized(reference,shader,golden,full,Plan::Shader) &&
            shader.last_plan()==Plan::Shader,"Shader oracle unavailable");
    require(Sync::process_synchronized(input,gpu,actual,full,requested) &&
            gpu.last_plan()==expected,"unexpected selected GPU plan");
    require(actual.size()==input.size()&&golden.size()==input.size(),"lane count mismatch");
    for(int j=0;j<n;++j){
      int i=order[j];
      auto& s=*streams[i];
      ++s.steps;
      require(s.mixed.frame_index()==s.steps && s.reference->frame_index()==s.steps,
              "history advanced incorrectly");
      delta.check_row(gpu,j,shader,i);
      require(actual[j].sample_count()==hop&&golden[i].sample_count()==hop,"bad hop");
      Comparison::compare(delta.pcm,actual[j].samples().data(),golden[i].samples().data(),hop);
      if(s.steps>1)delta.samples+=phase==Step::Flush ? i+1 : hop;
    }
  };

  // The same request works on Shader before qualification and during isolation.
  advance(32,Plan::TensorGRU,Plan::Shader);
  gpu.enable_tensor();
  require(gpu.tensor_enabled(),"TensorOps unavailable after setup");
  const auto bytes=gpu.allocated_bytes();
  gpu.enable_tensor();
  require(gpu.allocated_bytes()==bytes,"duplicate setup changed GPU footprint");

  // Lock all shared input regions until wait(), even after hardware completion.
  auto& first=*streams[0];
  const auto steps=first.mixed.frame_index();
  Sync::Lane in{&first.mixed,&first.frame,&first.pool};
  std::vector<AudioFrame> out;
  gpu.submit_full(32,Plan::TensorGRU);
  for(Plan p:{Plan::TensorGRU,Plan::TensorFull,Plan::Shader}){
    rejected([&]{Sync::process_synchronized({&in,1},gpu,out,full,p);});
    rejected([&]{gpu.submit_full(1,p);});
  }
  gpu.wait();
  require(first.mixed.frame_index()==steps && out.empty(),"busy call consumed audio");

  // All nine directed transitions, including the three self-transitions.
  constexpr Plan sequence[]={Plan::Shader,Plan::Shader,Plan::TensorGRU,Plan::Shader,
      Plan::TensorFull,Plan::TensorGRU,Plan::TensorGRU,Plan::TensorFull,Plan::TensorFull};
  for(int n:{1,8,15,24,28,31,32,33,48,63,64,65,96,128,31,65,33,128}){
    for(Plan p:sequence)advance(n,p,p);
    advance(n,Plan::Shader,Plan::Shader);
    if(n==64){
      for(int i=1;i<n;i+=3){
        auto& s=*streams[i];
        s.mixed.reset();
        s.reference=std::make_unique<Sync>(*plan,cpu);
        s.steps=0;
      }
    }
  }
  gpu.quarantine_tensor();
  require(!gpu.tensor_enabled()&&gpu.healthy(),"TensorOps isolation affected Shader");
  for(Plan p:{Plan::TensorGRU,Plan::TensorFull}){
    rejected([&]{gpu.submit_full(32,p);});
    advance(32,p,Plan::Shader);
  }
  gpu.enable_tensor();
  advance(128,Plan::TensorGRU,Plan::TensorGRU,Step::Partial);
  advance(128,Plan::TensorFull,Plan::TensorFull,Step::Flush);
  delta.finish();
}
} // namespace

int main(int argc,char** argv){
  try{
    require(argc==4,"usage: hush_cooperation_tests MODEL A B");
    auto model=runtime::HushModel::load(argv[1]);
    runtime::HushDFMetal device(model,128);
    if(!device.tensor_supported()){
      std::cout<<"Metal TensorOps unavailable\n";
      return 77;
    }
    device.enable_full();
    exercise(model,device,runtime::read_wav_mono16(argv[2]),runtime::read_wav_mono16(argv[3]));
    return 0;
  }catch(const std::exception& e){
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
