// Standalone cost of a synchronous decision, excluding model work.
// Only allocations issued through replaceable C++ new in this process count.
#include "runtime/device_scheduler.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <new>
#include <sys/resource.h>
#include <atomic>

namespace {
thread_local bool tracking;
thread_local uint64_t allocations, allocated;
void* obtain(size_t n) {
  if(tracking) { ++allocations; allocated+=n; }
  if(void* p=std::malloc(n?n:1))return p;throw std::bad_alloc();
}
double cpu(){
  rusage r{};getrusage(RUSAGE_SELF,&r);
  return 1e6*(r.ru_utime.tv_sec+r.ru_stime.tv_sec)+r.ru_utime.tv_usec+r.ru_stime.tv_usec;
}
}
void* operator new(size_t n){return obtain(n);}
void* operator new[](size_t n){return obtain(n);}
void operator delete(void* p)noexcept{std::free(p);}
void operator delete[](void* p)noexcept{std::free(p);}
void operator delete(void* p,size_t)noexcept{std::free(p);}
void operator delete[](void* p,size_t)noexcept{std::free(p);}
int main(){
  using namespace runtime;
  constexpr unsigned trials=9,n=100000;
  DeviceCosts costs{{{true,3,.3},{true,160,8},{true,120,10},{true,16,1.2}}};
  tracking=true; DeviceScheduler scheduler;auto id=scheduler.register_task("single-projection/256x640/tanh",costs);
  tracking=false;const auto init=allocated;
  const auto sizes=scheduler.memory();
  uint64_t sum=0;DeviceCursor cursor;
  auto fn=[&](DevicePath p){sum+=unsigned(p)+1;return true;};
  for(int i=0;i<500;++i)scheduler.execute(id,cursor,{},fn);
  std::array<double,trials> off{},on{},delta{},decision{};
  allocations=allocated=0;
  for(unsigned trial=0;trial<trials;++trial)for(unsigned pass=0;pass<2;++pass){
    const bool enabled=(pass+trial)%2;const double before=cpu();
    tracking=enabled;double t=0;
    for(unsigned i=0;i<n;++i){
      if(enabled)t+=scheduler.execute(id,cursor,{},fn).decision_us;
      else fn(DevicePath::CPU);
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    tracking=false;
    (enabled?on:off)[trial]=(cpu()-before)/n;
    if(enabled)decision[trial]=t/n;
    if(pass)delta[trial]=on[trial]-off[trial];
  }
  std::sort(delta.begin(),delta.end());std::sort(decision.begin(),decision.end());
  std::cout<<"{\"trials\":"<<trials<<",\"decisions_per_trial\":"<<n
           <<",\"empty_callback_cpu_delta_us\":"<<delta[4]<<",\"median_decision_us\":"<<decision[4]
           <<",\"struct_and_profile_bytes\":"<<sizes.scheduler_bytes
           <<",\"signature_bytes\":"<<sizes.signature_bytes<<",\"cpp_new_construction_bytes\":"<<init
           <<",\"steady_cpp_new\":"<<allocations<<",\"steady_cpp_bytes\":"<<allocated
           <<",\"checksum\":"<<sum<<"}\n";
  return sum==2*n*trials+500?0:1;
}
