// One command queue for the explicit GPU workload. The Core ML workload
// uses separate synthetic inputs and never consumes that command's output.
#include "voiceflow_energy_common.h"
#include "ane_io.h"
#include "runtime/hush_df_metal.h"
#include <atomic>
#include <exception>
#include <vector>

namespace {
constexpr int n=32;
using ML=vfane::Model;
enum Kind { Idle, Metal, Solo, Serial, Overlap, Stress };
struct Case { Kind kind; int path; std::string name; };
constexpr const char* labels[]={"cpu","ane","gpu"};
constexpr MLComputeUnits units[]={MLComputeUnitsCPUOnly,MLComputeUnitsCPUAndNeuralEngine,MLComputeUnitsCPUAndGPU};
constexpr const char* phases[]={"idle","metal","solo","serial","overlap","stress"};

void fill(float* data,size_t count,unsigned seed) {
  for(size_t j=0;j<count;++j){
    seed=seed*1664525u+1013904223u;
    data[j]=float(int(seed>>8)-8388608)/16777216.f;
  }
}
Audio hidden(HushDFMetal& gpu){
  Audio a;
  auto append=[&](const float* p,int width){a.insert(a.end(),p,p+n*width);};
  append(gpu.next(),768);append(gpu.extra_next(),512);
  append(gpu.projection(),640);append(gpu.erb_projection(),128);
  return a;
}
Audio encoded(ML& model){
  const auto* y=model.output("e3");
  return Audio(y,y+n*16*8);
}

struct Study {
  HushDFMetal gpu;
  std::array<std::unique_ptr<ML>,3> models;
  std::array<Audio,3> references;
  Audio gpu_ref;
  int seconds;
  std::array<size_t,3> paired{};
  Study(const HushModel& m,const char* path,int duration):gpu(m,n),seconds(duration) {
    gpu.enable_full();
    fill(gpu.encoded(),n*128,11);
    fill(gpu.extra_previous(),n*512,12);
    fill(gpu.previous(),n*768,13);
    for(int i=0;i<12;++i){gpu.submit_full(n);gpu.wait();}
    gpu_ref=hidden(gpu);
    check(energy(gpu_ref)>0,"invalid GPU output");
    for(int k=0;k<3;++k){
      auto& x=models[k];
      x=std::make_unique<ML>(path,units[k]);
      auto* shapes=x->info();
      check([shapes[@"inputs"][@"erb"] isEqual:(@[@1,@3,@32,@32])] &&
            [shapes[@"inputs"][@"spec"] isEqual:(@[@1,@6,@32,@64])] &&
            [shapes[@"outputs"][@"e3"] isEqual:(@[@1,@16,@32,@8])],
            "expected enc-tile-32");
      fill(x->input("erb"),x->input_count("erb"),1);
      fill(x->input("spec"),x->input_count("spec"),2);
      for(int i=0;i<12;++i)x->predict();
      references[k]=encoded(*x);
      check(energy(references[k])>0,"invalid Core ML output");
      // Calibrate a workload once for both orders of each paired comparison.
      // Use a median of warm segments to avoid a cold first command.
      std::array<double,5> rate{};
      for(double& hz:rate){
        auto start=Clock::now();
        for(int i=0;i<32;++i){
          @autoreleasepool{gpu.submit_full(n);x->predict();gpu.wait();}
        }
        hz=32000./ms(start,Clock::now());
      }
      std::sort(rate.begin(),rate.end());
      paired[k]=std::max<size_t>(1,size_t(std::ceil(seconds*rate[2])));
      std::cerr<<labels[k]<<" fixed_pairs="<<paired[k]<<std::endl;
    }
  }

  NSDictionary* measure(const Case& c,int round,int order) {
    ML* model=c.path<0?nullptr:models[c.path].get();
    const bool fixed=c.kind==Serial||c.kind==Overlap;
    const auto count=fixed?paired[c.path]:0;
    const bool has_gpu=c.kind==Metal||fixed||c.kind==Stress;
    double gpu_us=0;
    size_t gpu_calls=0;
    std::vector<double> wall;
    wall.reserve(std::max(count,size_t(seconds)*100000));
    std::atomic<bool> stop{false},ready{false};
    std::thread background;
    std::exception_ptr failed;
    Window w(OS_LOG_DEFAULT);
    std::this_thread::sleep_for(150ms);
    // Stress uses an independent GPU producer. Its startup and drain count
    // toward wall and process CPU, and all completed commands are included.
    w.start(c.name.c_str(),round,order);
    if(c.kind==Stress){
      background=std::thread([&]{
        try{
          do{
            @autoreleasepool{
              gpu.submit_full(n);ready.store(true);gpu.wait();
              ++gpu_calls;gpu_us+=gpu.gpu_us();
            }
          }while(!stop.load());
        }catch(...){failed=std::current_exception();ready.store(true);}
      });
      while(!ready.load())std::this_thread::sleep_for(20us);
    }
    auto join=[&]{
      if(background.joinable()){stop.store(true);background.join();}
    };
    try{
      auto end=w.origin+std::chrono::seconds(seconds);
      if(c.kind==Idle)std::this_thread::sleep_until(end);
      else do{
        auto begin=Clock::now();
        @autoreleasepool{
          if(c.kind==Metal||fixed)gpu.submit_full(n);
          if(c.kind==Metal||c.kind==Serial)gpu.wait();
          if(model)model->predict();
          if(c.kind==Overlap)gpu.wait();
          if(c.kind==Metal||fixed){++gpu_calls;gpu_us+=gpu.gpu_us();}
        }
        wall.push_back(ms(begin,Clock::now())*1000);
      }while(fixed?wall.size()<count:Clock::now()<end);
    }catch(...){join();throw;}
    join();
    w.finish();
    if(failed)std::rethrow_exception(failed);
    double duration=ms(w.origin,w.stop)/1000.;
    auto* row=w.report(c.name.c_str(),round,order);
    const auto calls=wall.size(),ml_calls=model?calls:0;
    check((c.kind==Idle||calls>0)&&(!has_gpu||gpu_calls>0),"empty measurement");
    check(!fixed||(count==calls && calls==gpu_calls),"paired count mismatch");
    auto sum=std::accumulate(wall.begin(),wall.end(),0.);
    std::sort(wall.begin(),wall.end());
    auto q=[&](size_t p){return calls?wall[(calls*p+99)/100-1]:0.;};
    const Audio y=model?encoded(*model):Audio{};
    const auto drift=model?error(references[c.path],y):0.;
    const auto err=model?error(references[0],y):0.;
    const auto gpu_err=has_gpu?error(gpu_ref,hidden(gpu)):0.;
    [row addEntriesFromDictionary:@{
      @"kind":@(phases[c.kind]),@"units":c.path<0?@"none":@(labels[c.path]),
      @"calls":@(calls),@"ml_calls":@(ml_calls),@"gpu_calls":@(gpu_calls),
      @"ml_batches_per_s":@(ml_calls/duration),@"gpu_batches_per_s":@(gpu_calls/duration),
      @"wall_us":@(calls?1e6*duration/calls:0.),@"iteration_mean_us":@(calls?sum/calls:0.),
      @"p50_us":@(q(50)),@"p99_us":@(q(99)),@"max_us":@(q(100)),
      @"cpu_us_per_iteration":@(calls?w.cpu_ms()*1000/calls:0.),
      @"gpu_total_us":@(gpu_us),@"gpu_mean_us":@(gpu_calls?gpu_us/gpu_calls:0.),
      @"max_abs":@(err),@"same_path_drift":@(drift),@"gpu_drift":@(gpu_err),
      @"e3_sha256":model?digest(y):@"",@"consistent":@(drift<=2e-4&&gpu_err<=2e-4)}];
    std::cerr<<round<<" "<<c.name<<" calls="<<calls<<" gpu="<<gpu_calls
             <<" wall_us="<<(calls?1e6*duration/calls:0.)<<" p99_us="<<q(99)<<std::endl;
    return row;
  }
};
int positive(const char* text,int max){
  int v=0;const char* end=text+std::char_traits<char>::length(text);
  auto r=std::from_chars(text,end,v);
  check(r.ec==std::errc{}&&r.ptr==end&&v>=1&&v<=max,"invalid duration or rounds");
  return v;
}
} // namespace

int main(int argc,char** argv) {
  @autoreleasepool{
    try{
      check(argc>=3&&argc<=5,"usage: concurrency MODEL enc-tile-32.mlpackage [seconds=2] [rounds=2]");
      const int seconds=argc>=4?positive(argv[3],20):2;
      const int rounds=argc==5?positive(argv[4],6):2;
      auto model=HushModel::load(argv[1]);Study study(model,argv[2],seconds);
      std::vector<Case> tests={{Idle,-1,"idle"},{Metal,-1,"metal"}};
      for(int k=0;k<3;++k)for(Kind q:{Solo,Serial,Overlap,Stress})
        tests.push_back({q,k,std::string(labels[k])+"_"+phases[q]});
      NSMutableArray* rows=[NSMutableArray array];
      for(int r=0;r<rounds;++r){
        for(size_t j=0;j<tests.size();++j){
          @autoreleasepool{
            auto& task=tests[r%2?tests.size()-1-j:j];
            [rows addObject:study.measure(task,r+1,int(j)+1)];
          }
        }
      }
      NSMutableDictionary* meta=[NSMutableDictionary dictionary];
      for(int i=0;i<3;++i)meta[@(labels[i])]=study.models[i]->info();
      NSDictionary* data=@{
        @"device":sysinfo("machdep.cpu.brand_string"),@"os":sysinfo("kern.osproductversion"),
        @"width":@(n),@"seconds":@(seconds),@"rounds":@(rounds),@"models":meta,@"runs":rows,
        @"scope":@"Independent, fixed synthetic nonzero activations. Real Hush encoder convolutions and full 5-GRU Metal graph. This is not a causal audio chain. Serial and overlap have identical task counts per configuration. Stress process CPU includes the concurrent GPU feeder. Hardware placement is advisory.",
        @"accuracy_scope":@"Final E3 max_abs versus Core ML CPUOnly on the same model; drift versus each path warmup. Final GPU state and projection versus warmed GPU results. No speech-quality or all-frame test in this experiment."};
      auto* bytes=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      check(bytes!=nil,"invalid report");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
  }
}
