#pragma once

// Standalone Core ML benchmark adapter. Each prediction uses one Model on
// one thread. The compiled plan reports preferences, not measured execution.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace vfane {
namespace io {
using Clock=std::chrono::steady_clock;
inline double micros(Clock::time_point start){
  return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}
[[noreturn]] inline void failure(const char* what,NSError* e){
  throw std::runtime_error(std::string(what)+": "+(e?e.localizedDescription.UTF8String:"unknown error"));
}

inline NSString* units_name(MLComputeUnits u){
  switch(u){
    case MLComputeUnitsCPUOnly:return @"cpuOnly";
    case MLComputeUnitsCPUAndGPU:return @"cpuAndGPU";
    case MLComputeUnitsCPUAndNeuralEngine:return @"cpuAndNeuralEngine";
    case MLComputeUnitsAll:return @"all";
    default:return @"unknown";
  }
}

inline void visit(MLComputePlan* plan,MLModelStructureProgramBlock* block,NSString* path,
                  NSMutableArray* rows,NSMutableDictionary* counts) API_AVAILABLE(macos(14.4)){
  for(MLModelStructureProgramOperation* op in block.operations){
    MLComputePlanDeviceUsage* usage=[plan computeDeviceUsageForMLProgramOperation:op];
    auto* cost=[plan estimatedCostOfMLProgramOperation:op];
    NSMutableArray* supported=[NSMutableArray array];
    for(id dev in usage.supportedComputeDevices)[supported addObject:NSStringFromClass([dev class])];
    id preferred=usage.preferredComputeDevice;
    NSString* p=preferred?NSStringFromClass([preferred class]):@"unknown";
    counts[p]=@([counts[p] unsignedIntegerValue]+1);
    NSString* name=op.outputs.firstObject.name ?: op.operatorName;
    [rows addObject:@{@"function":path,@"name":name,@"type":op.operatorName,
      @"preferred":p,@"supported":supported,@"weight":cost?(id)@(cost.weight):NSNull.null}];
    NSUInteger idx=0;
    for(MLModelStructureProgramBlock* nested in op.blocks)
      visit(plan,nested,[path stringByAppendingFormat:@"/%@/%lu",name,(unsigned long)idx++],rows,counts);
  }
}

inline NSDictionary* inspect(NSURL* url,MLModelConfiguration* config){
  if(@available(macOS 14.4,*)){
    __block MLComputePlan* plan=nil;
    __block NSError* failure=nil;
    auto ready=dispatch_semaphore_create(0);
    [MLComputePlan loadContentsOfURL:url configuration:config
        completionHandler:^(MLComputePlan* p,NSError* e){
          plan=p; failure=e; dispatch_semaphore_signal(ready);
        }];
    if(dispatch_semaphore_wait(ready,dispatch_time(DISPATCH_TIME_NOW,30LL*NSEC_PER_SEC)))
      return @{@"status":@"timeout"};
    if(!plan)return @{@"status":@"unavailable",@"reason":failure.localizedDescription ?: @"unknown"};
    auto* functions=plan.modelStructure.program.functions;
    NSMutableArray* rows=[NSMutableArray array];
    NSMutableDictionary* counts=[NSMutableDictionary dictionary];
    for(MLModelStructureNeuralNetworkLayer* layer in plan.modelStructure.neuralNetwork.layers){
      auto* usage=[plan computeDeviceUsageForNeuralNetworkLayer:layer];
      auto* supported=[NSMutableArray array];
      for(id dev in usage.supportedComputeDevices)[supported addObject:NSStringFromClass([dev class])];
      id preferred=usage.preferredComputeDevice;
      NSString* p=preferred?NSStringFromClass([preferred class]):@"unknown";
      counts[p]=@([counts[p] unsignedIntegerValue]+1);
      [rows addObject:@{@"function":@"neuralNetwork",@"name":layer.name,@"type":layer.type,
                        @"preferred":p,@"supported":supported,@"weight":NSNull.null}];
    }
    for(NSString* key in [functions.allKeys sortedArrayUsingSelector:@selector(compare:)])
      visit(plan,functions[key].block,key,rows,counts);
    return @{@"status":rows.count?@"available":@"no_program_operations",
             @"layers":rows,@"preferred_counts":counts};
  }
  return @{@"status":@"requires_macos_14_4"};
}

struct Compiled {
  NSURL* url=nil;
  ~Compiled(){if(url)[NSFileManager.defaultManager removeItemAtURL:url error:nullptr];}
};

struct Tensor {
  NSString* name=nil;
  MLMultiArray* array=nil;
  std::array<size_t,4> dims{},stride{};
  size_t count=1;
  float* data=nullptr;
  Tensor(MLFeatureDescription* spec):name(spec.name){
    auto* c=spec.multiArrayConstraint;
    if(spec.type!=MLFeatureTypeMultiArray || c.dataType!=MLMultiArrayDataTypeFloat32 ||
       c.shape.count!=4)throw std::runtime_error("expected rank-four Float32 array "+std::string(name.UTF8String));
    for(int i=3;i>=0;--i){
      auto d=c.shape[i].longLongValue;
      if(d<=0 || size_t(d)>(1u<<28)/count)throw std::runtime_error("invalid Core ML tensor dimension");
      dims[i]=size_t(d);stride[i]=count;count*=dims[i];
    }
    void* raw=nullptr;
    if(posix_memalign(&raw,getpagesize(),count*sizeof(float)))throw std::bad_alloc();
    // Retain the backing through the Core ML array's entire lifetime.
    std::shared_ptr<void> storage(raw,std::free);
    data=static_cast<float*>(raw);
    std::memset(data,0,count*sizeof(float));
    NSError* e=nil;
    array=[[MLMultiArray alloc] initWithDataPointer:data shape:c.shape dataType:MLMultiArrayDataTypeFloat32
      strides:@[@(stride[0]),@(stride[1]),@(stride[2]),@1]
      deallocator:^(void*){(void)storage.get();} error:&e];
    if(!array)failure("bind Core ML tensor",e);
  }
  // Output backing is a request. Handle returned views with padded strides.
  bool read(MLMultiArray* src) const {
    if(src==array)return false;
    if(!src || src.dataType!=MLMultiArrayDataTypeFloat32 || ![src.shape isEqualToArray:array.shape])
      throw std::runtime_error("unexpected output shape or precision for "+std::string(name.UTF8String));
    __block bool ok=false;
    [src getBytesWithHandler:^(const void* bytes,NSInteger length){
      if(!bytes || length<0)return;
      const auto size=size_t(length)/sizeof(float);
      std::array<size_t,4> step{};
      size_t span=1;
      auto* strides=src.strides;
      for(int i=0;i<4;++i){
        auto n=strides[i].longLongValue;
        if(n<0 || size<span || (dims[i]>1 && size_t(n)>(size-span)/(dims[i]-1)))return;
        step[i]=size_t(n);
        span+=(dims[i]-1)*step[i];
      }
      if(span>size)return;
      auto* values=static_cast<const float*>(bytes);
      if(step==stride)std::memmove(data,values,count*sizeof(float));
      else{
        size_t dst=0;
        for(size_t a=0;a<dims[0];++a)for(size_t b=0;b<dims[1];++b)
          for(size_t c=0;c<dims[2];++c)for(size_t d=0;d<dims[3];++d)
            data[dst++]=values[a*step[0]+b*step[1]+c*step[2]+d*step[3]];
      }
      ok=true;
    }];
    if(!ok)throw std::runtime_error("invalid Core ML output buffer");
    return true;
  }
};
} // namespace io

class Model {
  using Tensors=std::map<std::string,io::Tensor,std::less<>>;
  io::Compiled compiled;
  Tensors inputs,outputs;
  MLModel* model=nil;
  MLDictionaryFeatureProvider* provider=nil;
  MLPredictionOptions* options=nil;
  NSDictionary* plan=nil;
  NSString* label=nil;
  NSString* source=nil;
  NSString* backing_error=nil;
  size_t calls=0,attempts=0,copied=0,copy_bytes=0;
  double compile_us=0,load_us=0,plan_us=0;

  static const io::Tensor& find(const Tensors& dict,const char* key){
    auto it=dict.find(key);
    if(it==dict.end())throw std::invalid_argument(std::string("unknown feature ")+key);
    return it->second;
  }
 public:
  Model(const Model&)=delete;
  Model& operator=(const Model&)=delete;
  Model(const std::string& path,MLComputeUnits units){
    @autoreleasepool{
      NSError* e=nil;
      auto* url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
      source=url.lastPathComponent;
      label=io::units_name(units);
      auto* config=[MLModelConfiguration new];
      config.computeUnits=units;
      auto t=io::Clock::now();
      compiled.url=[MLModel compileModelAtURL:url error:&e];
      compile_us=io::micros(t);
      if(!compiled.url)io::failure("compile Core ML model",e);
      t=io::Clock::now();
      model=[MLModel modelWithContentsOfURL:compiled.url configuration:config error:&e];
      load_us=io::micros(t);
      if(!model)io::failure("load Core ML model",e);
      t=io::Clock::now();
      plan=io::inspect(compiled.url,config);
      plan_us=io::micros(t);
      NSMutableDictionary* feed=[NSMutableDictionary dictionary];
      NSMutableDictionary* backing=[NSMutableDictionary dictionary];
      auto* desc=model.modelDescription;
      for(NSString* name in desc.inputDescriptionsByName){
        auto& a=inputs.try_emplace(name.UTF8String,desc.inputDescriptionsByName[name]).first->second;
        feed[name]=[MLFeatureValue featureValueWithMultiArray:a.array];
      }
      for(NSString* name in desc.outputDescriptionsByName){
        auto& a=outputs.try_emplace(name.UTF8String,desc.outputDescriptionsByName[name]).first->second;
        backing[name]=a.array;
      }
      if(inputs.empty()||outputs.empty())throw std::runtime_error("missing Core ML inputs or outputs");
      provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&e];
      if(!provider)io::failure("bind Core ML inputs",e);
      options=[MLPredictionOptions new];
      options.outputBackings=backing;
    }
  }
  float* input(const char* key){return find(inputs,key).data;}
  const float* output(const char* key)const{return find(outputs,key).data;}
  size_t input_count(const char* key)const{return find(inputs,key).count;}
  size_t output_count(const char* key)const{return find(outputs,key).count;}
  void predict(){
    @autoreleasepool{
      NSError* e=nil;
      ++attempts;
      id<MLFeatureProvider> result=[model predictionFromFeatures:provider options:options error:&e];
      if(!result && calls==0 && options.outputBackings.count){
        backing_error=e.localizedDescription ?: @"backing prediction failed";
        options=[MLPredictionOptions new];
        e=nil;++attempts;
        result=[model predictionFromFeatures:provider options:options error:&e];
      }
      if(!result)io::failure("Core ML prediction",e);
      for(const auto& [key,a]:outputs){
        if(a.read([result featureValueForName:a.name].multiArrayValue)){
          ++copied;copy_bytes+=a.count*sizeof(float);
        }
      }
      ++calls;
    }
  }
  NSDictionary* info() const {
    NSMutableDictionary* in=[NSMutableDictionary dictionary];
    NSMutableDictionary* out=[NSMutableDictionary dictionary];
    size_t i=0,o=0;
    for(const auto& [k,a]:inputs){in[a.name]=a.array.shape;i+=a.count*sizeof(float);}
    for(const auto& [k,a]:outputs){out[a.name]=a.array.shape;o+=a.count*sizeof(float);}
    return @{@"model":source,@"units":label,@"plan":plan,@"compile_us":@(compile_us),
      @"load_us":@(load_us),@"plan_us":@(plan_us),@"inputs":in,@"outputs":out,
      @"input_bytes":@(i),@"output_bytes":@(o),@"attempts":@(attempts),@"calls":@(calls),
      @"copied_outputs":@(copied),@"copied_bytes":@(copy_bytes),
      @"output_backings":@(options.outputBackings.count>0),@"backing_error":backing_error ?: @""};
  }
};
} // namespace vfane
