// Fixed-shape Core ML probes with a CPU control and adjacent idle windows.
#include "voiceflow_energy_common.h"
#include "ane_io.h"
#include <filesystem>

int main(int argc,char** argv){
 @autoreleasepool{
  try{
    check(argc>=3,"usage: probe SECONDS MODEL...");
    const int seconds=std::stoi(argv[1]);
    NSMutableArray* rows=[NSMutableArray array];
    NSMutableDictionary* plans=[NSMutableDictionary dictionary];
    int order=0;
    for(int idx=1;idx<argc;++idx){
      @autoreleasepool{
        bool idle=idx==1;
        std::string file=idle?"idle":std::filesystem::path(argv[idx]).stem().string();
        for(int cpu=0;cpu<2;++cpu){
          if(cpu&&idle)break;
          std::string name=file+(idle?"":cpu?"-cpu":"-ane");
          std::unique_ptr<vfane::Model> model;
          std::vector<std::string> keys;
          try{
            if(!idle){
              model=std::make_unique<vfane::Model>(argv[idx],cpu?MLComputeUnitsCPUOnly:MLComputeUnitsCPUAndNeuralEngine);
              auto info=model->info();
              for(NSString* k in info[@"inputs"]){
                auto count=model->input_count(k.UTF8String);
                auto* x=model->input(k.UTF8String);
                for(size_t i=0;i<count;++i)x[i]=.2f*std::sin(.017f*i+.37f);
              }
              for(NSString* k in info[@"outputs"])keys.emplace_back(k.UTF8String);
              for(int i=0;i<8;++i)model->predict();
            }
          }catch(const std::exception& e){
            plans[@(name.c_str())]=@{@"error":@(e.what())};std::cerr<<name<<" "<<e.what()<<std::endl;continue;
          }
          Window w(OS_LOG_DEFAULT);int calls=0;
          std::this_thread::sleep_for(250ms);
          w.start(name.c_str(),1,++order);
          auto end=w.origin+std::chrono::seconds(seconds);
          if(idle)std::this_thread::sleep_until(end);
          else while(Clock::now()<end){model->predict();++calls;}
          w.finish();
          auto row=w.report(name.c_str(),1,order);
          row[@"calls"]=@(calls);
          if(model){
            auto info=model->info();
            double sum=0;
            for(auto& k:keys){
              auto* y=model->output(k.c_str());
              for(size_t i=0;i<model->output_count(k.c_str());++i)sum+=y[i]*y[i];
            }
            check(std::isfinite(sum)&&sum>0,"invalid output");
            row[@"energy_checksum"]=@(sum);
            row[@"mean_us"]=@(1e6*[row[@"duration_s"] doubleValue]/calls);
            row[@"cpu_us"]=@(w.cpu_ms()*1000./calls);
            plans[@(name.c_str())]=info;
            std::cerr<<name<<" "<<[row[@"mean_us"] doubleValue]<<" "<<[row[@"cpu_us"] doubleValue]<<" "<<[info[@"plan"][@"preferred_counts"] description].UTF8String<<std::endl;
          }
          [rows addObject:row];
        }
      }
    }
    auto data=[NSJSONSerialization dataWithJSONObject:@{@"runs":rows,@"models":plans,@"device":sysinfo("machdep.cpu.brand_string"),@"seconds":@(seconds)} options:NSJSONWritingSortedKeys error:nullptr];
    check(data!=nil,"invalid JSON"); std::cout.write((const char*)data.bytes,data.length)<<'\n';
  }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
 }
}
