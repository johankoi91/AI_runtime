/*
 * Fixed-signature Core ML comparison. Inputs are already resident in the
 * external adapter. Wall and process CPU include submission, completion
 * and any required output copies. Compilation and scoring are separate.
 */
#include "ane_io.h"
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
using namespace vfane;
constexpr int rounds=4, warm=4, repeats=12;
constexpr double bound=2e-4;
using Outputs = std::map<std::string,std::vector<float>>;

void require(bool ok,const char* why){
  if(!ok)throw std::runtime_error(why);
}
NSString* sys(const char* key){
  char text[128]{};
  size_t len=sizeof(text);
  require(sysctlbyname(key,text,&len,nullptr,0)==0,"missing hardware information");
  return @(text);
}
double cpu_us(){
  struct rusage v{};
  require(!getrusage(RUSAGE_SELF,&v),"getrusage failed");
  return 1e6*(v.ru_utime.tv_sec+v.ru_stime.tv_sec)+v.ru_utime.tv_usec+v.ru_stime.tv_usec;
}
double percentile(std::vector<double> times,int pct){
  std::sort(times.begin(),times.end());
  return times.at((times.size()*pct+99)/100-1);
}

struct Signature {
  int n;
  std::string dir,part,layout;
  std::string path(const char* precision)const{
    return dir+"/"+part+"-"+layout+"-"+std::to_string(n)+"-"+precision+".mlpackage";
  }
  void fill(Model& net,NSDictionary* inputs,int example)const{
    // Hash semantic indices, independent of physical layout. In the tiled
    // case the first convolution flattens the three causal rows as channels.
    for(NSString* key in inputs){
      auto size=net.input_count(key.UTF8String);
      auto width=[inputs[key][3] unsignedIntegerValue];
      const size_t channels=size/(width*n);
      require(channels*width*n==size,"bad channel count");
      float* data=net.input(key.UTF8String);
      unsigned seed=0x814f3acbu+unsigned(example)*1000003u;
      for(auto c:std::string(key.UTF8String))seed=seed*33+unsigned(c);
      for(int j=0;j<n;++j)for(size_t k=0;k<channels;++k)for(size_t f=0;f<width;++f){
        seed=1664525u*seed+1013904223u;
        auto offset=layout=="tile"?(k*n+j)*width+f:(j*channels+k)*width+f;
        float x=(float(seed>>9)+.5f)/8388608.f;
        data[offset]=part=="dec"?x:x*2.f-1.f;
      }
    }
  }
};

struct Candidate {
  std::unique_ptr<Model> model;
  NSMutableDictionary* row=[NSMutableDictionary dictionary];
  NSMutableArray* timed=[NSMutableArray array];
  std::vector<double> samples;
  std::map<std::string,double> errors;
  double process_cpu=0;
  size_t copies=0,bytes=0;

  template<class F>
  void attempt(F f){
    if(row[@"failure"])return;
    @autoreleasepool {
      @try {
        try { f(); }
        catch(const std::exception& e){row[@"failure"]=@(e.what());}
      } @catch(NSException* e){row[@"failure"]=e.reason ?: @"Objective-C exception";}
    }
  }
  void prepare(const Signature& s,const char* precision,MLComputeUnits units){
    [row addEntriesFromDictionary:@{@"part":@(s.part.c_str()),@"batch":@(s.n),
      @"layout":@(s.layout.c_str()),@"precision":@(precision),@"units":io::units_name(units),
      @"model":@(s.path(precision).c_str()),@"rounds":timed}];
    attempt([&]{
      model=std::make_unique<Model>(s.path(precision),units);
      NSDictionary* info=model->info();
      for(NSString* k in @[@"compile_us",@"load_us",@"plan_us",@"inputs",@"outputs",@"input_bytes",@"output_bytes"])
        row[k]=info[k];
      NSDictionary* plan=info[@"plan"];
      row[@"plan_status"]=plan[@"status"];
      row[@"preferred_counts"]=plan[@"preferred_counts"] ?: @{};
      if(plan[@"reason"])row[@"plan_error"]=plan[@"reason"];
    });
  }
  void measure(const Signature& s,int round,int order,const Outputs& ref){
    attempt([&]{
      require(!ref.empty(),"CPU-only FP32 reference unavailable");
      s.fill(*model,row[@"inputs"],round);
      for(int i=0;i<warm;++i)model->predict();
      NSDictionary* before=model->info();
      std::array<double,repeats> wall{};
      double begin=cpu_us();
      for(auto& us:wall){
        const auto time=io::Clock::now();
        model->predict();
        us=io::micros(time);
      }
      double cost=cpu_us()-begin;
      NSDictionary* after=model->info();
      auto delta=[&](NSString* key){
        return [after[key] unsignedLongLongValue]-[before[key] unsignedLongLongValue];
      };
      require(delta(@"calls")==repeats,"wrong prediction count");
      require([row[@"outputs"] count]==ref.size(),"wrong output count");
      NSMutableDictionary* diffs=[NSMutableDictionary dictionary];
      for(const auto& [key,truth]:ref){
        require(truth.size()==model->output_count(key.c_str()),"wrong output size");
        auto* data=model->output(key.c_str());
        double worst=0;
        for(size_t j=0;j<truth.size();++j){
          require(std::isfinite(data[j])&&std::isfinite(truth[j]),"non-finite activation");
          worst=std::max(worst,std::abs(double(data[j])-truth[j]));
        }
        errors[key]=std::max(errors[key],worst);
        diffs[@(key.c_str())]=@(worst);
      }
      NSMutableArray* values=[NSMutableArray arrayWithCapacity:repeats];
      for(auto t:wall)[values addObject:@(t)];
      samples.insert(samples.end(),wall.begin(),wall.end());
      process_cpu+=cost;copies+=delta(@"copied_outputs");bytes+=delta(@"copied_bytes");
      [timed addObject:@{@"round":@(round+1),@"order":@(order+1),@"calls":@(repeats),
        @"wall_us":values,@"cpu_us":@(cost),@"copied_bytes":@(delta(@"copied_bytes")),
        @"copied_outputs":@(delta(@"copied_outputs")),@"by_output":diffs}];
    });
  }
  NSDictionary* result(){
    row[@"ok"]=@(!row[@"failure"] && timed.count==rounds);
    row[@"calls"]=@(samples.size());
    row[@"copied_bytes"]=@(bytes);row[@"copied_outputs"]=@(copies);
    if(model){
      auto* info=model->info();
      row[@"output_backings"]=info[@"output_backings"];
      row[@"backing_error"]=info[@"backing_error"];
    }
    if(!samples.empty()){
      row[@"wall_p50_us"]=@(percentile(samples,50));
      row[@"wall_p95_us"]=@(percentile(samples,95));
      row[@"cpu_us_per_call"]=@(process_cpu/samples.size());
      NSMutableDictionary* scores=[NSMutableDictionary dictionary];
      double max_abs=0;
      for(const auto& [key,err]:errors){
        scores[@(key.c_str())]=@(err);
        max_abs=std::max(max_abs,err);
      }
      row[@"by_output"]=scores;row[@"max_abs_error"]=@(max_abs);
      row[@"accuracy_pass"]=@(timed.count==rounds && max_abs<=bound);
    }
    return row;
  }
};

void compare(const Signature& s,NSMutableArray* rows){
  std::array<Candidate,4> cases;
  for(int i=0;i<4;++i)
    cases[i].prepare(s,i<2?"fp32":"fp16",i&1?MLComputeUnitsCPUAndNeuralEngine:MLComputeUnitsCPUOnly);
  for(int r=0;r<rounds;++r){
    Outputs ref;
    auto& oracle=cases[0];
    oracle.attempt([&]{
      s.fill(*oracle.model,oracle.row[@"inputs"],r);
      oracle.model->predict();
      for(NSString* key in oracle.row[@"outputs"]){
        const auto* value=oracle.model->output(key.UTF8String);
        ref[key.UTF8String]={value,value+oracle.model->output_count(key.UTF8String)};
      }
    });
    if(oracle.row[@"failure"])ref.clear();
    for(int k=0;k<4;++k)cases[(r+k)%4].measure(s,r,k,ref);
  }
  for(auto& c:cases){
    [rows addObject:c.result()];
    if(c.row[@"failure"])std::cerr<<[c.row[@"failure"] UTF8String]<<std::endl;
  }
}
} // namespace

int main(int argc,char** argv){
  @autoreleasepool{
    try{
      require(argc==2,"usage: scan MODELS_DIR");
      NSString* chip=sys("machdep.cpu.brand_string");
      require([chip isEqualToString:@"Apple M5 Pro"],"requires M5 Pro");
      NSMutableArray* rows=[NSMutableArray array];
      for(int n:{1,4,8,16,32,64,128})for(const char* layout:{"batch","tile"})
        for(const char* part:{"stem","enc","dec"}){
          @autoreleasepool{
            std::cerr<<part<<" "<<layout<<" "<<n<<std::endl;
            compare({n,argv[1],part,layout},rows);
          }
        }
      NSDictionary* data=@{@"device":chip,@"os":sys("kern.osproductversion"),
        @"round_count":@(rounds),@"calls_per_round":@(repeats),@"warmup_per_round":@(warm),
        @"max_abs_limit":@(bound),@"rows":rows,
        @"reference":@"Separate CPUOnly FP32 prediction of the same shape before each round",
        @"input":@"4 deterministic dense synthetic inputs, matched lane-by-lane across layouts",
        @"scope":@"Resident FP32 inputs. Timed synchronous calls include any output copies. Check every element after each repeated input. CPU is process user+system. Plan preference is not hardware attribution."};
      auto* bytes=[NSJSONSerialization dataWithJSONObject:data options:NSJSONWritingSortedKeys error:nullptr];
      require(bytes!=nil,"invalid JSON");
      std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
  }
}
