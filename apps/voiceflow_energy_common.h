#pragma once
// Apple Silicon experiment periods for alignment with a separate power trace.
// The measured process never starts a sampler or changes any power settings.
#include "voiceflow_bench.h"
#include "runtime/detail/hush_ops.h"
#include "runtime/hush_device_projection.h"
#include "runtime/hush_frontend.h"
#include "runtime/hush_plan.h"
#include "runtime/onnx_executor.h"
#include "runtime/projection_router.h"
#include "runtime/graph_partition.h"
#include <libproc.h>
#include <mach/mach.h>
#include <os/signpost.h>
#include <time.h>
#include <unistd.h>

#include <charconv>
#include <cstdint>
#include <memory>

namespace {
using P=ProjectionPolicy;
using U64=std::uint64_t;
U64 footprint(){
  task_vm_info_data_t info{};
  mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
  check(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&n)==KERN_SUCCESS &&
        n>=TASK_VM_INFO_REV1_COUNT,"cannot measure physical footprint");
  return info.phys_footprint;
}
U64 energy_nj(){
#ifdef RUSAGE_INFO_V6
  rusage_info_v6 info{};
  if(!proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&info)))
    return info.ri_energy_nj;
#endif
  return 0;
}
double realtime(){
  timespec stamp{};
  check(clock_gettime(CLOCK_REALTIME,&stamp)==0,"cannot read real-time clock");
  return double(stamp.tv_sec)+1.e-9*stamp.tv_nsec;
}
NSString* thermal(){
  switch(NSProcessInfo.processInfo.thermalState){
    case NSProcessInfoThermalStateNominal:return @"nominal";
    case NSProcessInfoThermalStateFair:return @"fair";
    case NSProcessInfoThermalStateSerious:return @"serious";
    case NSProcessInfoThermalStateCritical:return @"critical";
    default:return @"unknown";
  }
}
struct Window {
  os_log_t log;
  os_signpost_id_t signpost;
  Time origin{},stop{};
  double start_unix=0,end_unix=0;
  U64 start_memory=0,end_memory=0,e0=0,e1=0;
  Usage first{},last{};
  NSString* start_state=nil;
  NSString* end_state=nil;
  explicit Window(os_log_t channel):log(channel),signpost(os_signpost_id_generate(log)){}
  void start(const char* policy,int round,int order){
    start_state=thermal();start_memory=footprint();e0=energy_nj();first=usage();
    os_signpost_interval_begin(log,signpost,"VoiceFlowEnergy","policy=%{public}s round=%d order=%d",policy,round,order);
    start_unix=realtime();origin=Clock::now();
  }
  void finish(){
    stop=Clock::now();end_unix=realtime();
    os_signpost_interval_end(log,signpost,"VoiceFlowEnergy");
    last=usage();e1=energy_nj();end_memory=footprint();end_state=thermal();
  }
  double cpu_ms()const{return last.user-first.user+last.system-first.system;}
  NSMutableDictionary* report(const char* name,int round,int order)const{
    const auto duration=ms(origin,stop)/1000.;
    return [@{@"round":@(round),@"order":@(order),@"policy":@(name),
      @"start_unix":@(start_unix),@"end_unix":@(end_unix),@"duration_s":@(duration),
      @"clock_delta_ms":@((end_unix-start_unix-duration)*1000.),
      @"thermal_start":start_state,@"thermal_end":end_state,
      @"user_ms":@(last.user-first.user),@"system_ms":@(last.system-first.system),
      @"process_cpu_ms":@(cpu_ms()),@"process_energy_nj":e0&&e1>e0?(id)@(e1-e0):(id)NSNull.null,
      @"start_footprint_bytes":@(start_memory),@"end_footprint_bytes":@(end_memory),
      @"footprint_delta_bytes":@(std::int64_t(end_memory)-std::int64_t(start_memory))} mutableCopy];
  }
};
} // namespace
