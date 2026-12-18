#include "runtime/device_scheduler.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace runtime {
namespace {
using Clock=std::chrono::steady_clock;
double micros(Clock::time_point start,Clock::time_point end=Clock::now()){
  return std::chrono::duration<double,std::micro>(end-start).count();
}
unsigned path_index(DevicePath path){
  if(unsigned(path)>=4)throw std::invalid_argument("unknown device path");
  return unsigned(path);
}
unsigned domain(unsigned i){return i==2?1:i;}
using Matrix=std::array<std::array<double,4>,4>;
struct Profile {
  std::string name;
  std::array<DeviceCosts,3> reference{}, live{};
  Matrix transfer{};
  std::array<bool,4> disabled{};
  std::array<unsigned,4> generation{};
  unsigned active=0;
};
void validate(const DeviceCosts& costs){
  if(!costs[0].eligible)throw std::invalid_argument("CPU reference required");
  for(auto v:costs) if(!std::isfinite(v.service)||!std::isfinite(v.deviation)||
      v.service<0 || (v.eligible && v.service<=0) || v.deviation<0)
    throw std::invalid_argument("invalid device calibration");
}
} // namespace
struct DeviceScheduler::Impl {
  mutable std::mutex mutex;
  std::vector<Profile> profiles;
  std::array<bool,4> reserved{};
  std::array<Clock::time_point,4> due{};
};
DeviceScheduler::DeviceScheduler():impl_(std::make_unique<Impl>()){}
DeviceScheduler::~DeviceScheduler()=default;
DeviceScheduler::Handle DeviceScheduler::register_task(std::string signature,const DeviceCosts& costs){
  validate(costs);
  std::lock_guard lock(impl_->mutex);
  if(signature.empty()||impl_->profiles.size()>=4096)throw std::invalid_argument("invalid task registration");
  for(auto& s:impl_->profiles)if(s.name==signature)throw std::invalid_argument("duplicate task");
  Profile p;p.name=std::move(signature);p.reference[0]=p.live[0]=costs;
  impl_->profiles.push_back(std::move(p));return impl_->profiles.size()-1;
}
void DeviceScheduler::calibrate(Handle id,unsigned level,const DeviceCosts& costs){
  validate(costs);std::lock_guard lock(impl_->mutex);
  auto& p=impl_->profiles.at(id);
  if(p.active)throw std::logic_error("task still active");
  if(level>=3)throw std::invalid_argument("unknown pressure class");
  p.reference[level]=p.live[level]=costs;
}
void DeviceScheduler::set_transition(Handle id,DevicePath from,DevicePath to,double extra){
  if(!std::isfinite(extra)||extra<0||extra>1e9)throw std::invalid_argument("invalid transition estimate");
  std::lock_guard lock(impl_->mutex);
  impl_->profiles.at(id).transfer[path_index(from)][path_index(to)]=extra;
}
void DeviceScheduler::reset_learning(Handle id){
  std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
  if(p.active)throw std::logic_error("task still active");
  p.live=p.reference; // a reset never re-enables a failed path
}
void DeviceScheduler::quarantine(Handle id,DevicePath path){
  const auto i=path_index(path);if(!i)throw std::invalid_argument("cannot disable the reference");
  std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
  p.disabled[i]=true;++p.generation[i];
}
bool DeviceScheduler::eligible(Handle id,DevicePath path)const{
  auto i=path_index(path);std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
  return p.reference[0][i].eligible&&!p.disabled[i];
}
bool DeviceScheduler::requalify(Handle id,DevicePath path,const std::function<bool()>& probe){
  const auto i=path_index(path),lane=domain(i);
  if(!i||!probe)throw std::invalid_argument("invalid device qualification");
  unsigned stamp;
  {
    std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
    if(impl_->reserved[lane] || !p.reference[0][i].eligible)return false;
    if(!p.disabled[i])return true;
    stamp=p.generation[i];impl_->reserved[lane]=true;++p.active;
  }
  bool ok=false;try{ok=probe();}catch(...){ok=false;}
  std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
  --p.active;impl_->reserved[lane]=false;
  if(!ok||stamp!=p.generation[i])return false;
  for(unsigned level=0;level<3;++level)p.live[level][i]=p.reference[level][i];
  p.disabled[i]=false;return true;
}
DeviceMemory DeviceScheduler::memory()const{
  std::lock_guard lock(impl_->mutex);
  DeviceMemory result{sizeof(*this)+sizeof(Impl)+impl_->profiles.capacity()*sizeof(Profile),0,impl_->profiles.size()};
  for(const auto& p:impl_->profiles)result.signature_bytes+=p.name.size();
  return result;
}
DeviceDecision DeviceScheduler::execute(Handle id,DeviceCursor& cursor,DeviceBudget budget,const Work& work){
  auto start=Clock::now();
  if(!work||!(budget.allowed_paths&1u)||cursor.previous>=4||budget.pressure>=3||!std::isfinite(budget.remaining_us)||
     unsigned(budget.policy)>unsigned(DevicePolicy::NoTransfer))throw std::invalid_argument("bad device request");
  auto mode=budget.policy;DeviceDecision r;unsigned selected=0;
  {
    std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
    r.load=(mode==DevicePolicy::QueueOnly||!p.live[budget.pressure][0].eligible)?0:budget.pressure;
    const auto& costs=p.live[r.load];
    const bool transfer=mode!=DevicePolicy::QueueOnly&&mode!=DevicePolicy::PressureOnly&&mode!=DevicePolicy::NoTransfer;
    for(unsigned i=0;i<4;++i){
      auto lane=domain(i);
      auto wait=impl_->reserved[lane]?std::max(0.,micros(start,impl_->due[lane])):0.;
      auto switching=transfer&&cursor.steps&&i!=cursor.previous?p.transfer[cursor.previous][i]:0.;
      r.forecast[i]=!(budget.allowed_paths&(1u<<i))||p.disabled[i]||!p.reference[0][i].eligible||!costs[i].eligible?-1.:
          costs[i].service+switching+wait;
      if(r.forecast[i]>0 && !impl_->reserved[lane] && r.forecast[i]<r.forecast[selected])selected=i;
    }
    if(mode>=DevicePolicy::CPU&&mode<=DevicePolicy::CoreML)selected=unsigned(mode)-unsigned(DevicePolicy::CPU);
    else if(mode==DevicePolicy::RoundRobin)selected=cursor.steps%4;
    else if((mode==DevicePolicy::Automatic||mode==DevicePolicy::NoTransfer)&&cursor.steps&&selected!=cursor.previous){
      const unsigned last=cursor.previous;
      if(r.forecast[last]>0&&!impl_->reserved[domain(last)]&&
         (!budget.remaining_us || r.forecast[last]<=budget.remaining_us)&&
         r.forecast[last]-r.forecast[selected]<=costs[last].deviation+costs[selected].deviation) {
        r.held=true;selected=last;
      }
    }
    r.requested=selected;
    if(r.forecast[selected]<0||impl_->reserved[domain(selected)]){
      r.degraded=true;selected=0;
    }
    if(selected){
      impl_->reserved[domain(selected)]=true;
      impl_->due[domain(selected)]=start+std::chrono::nanoseconds(int64_t(std::min(1e9,costs[selected].service)*1000));
    }
    if(transfer&&cursor.steps&&cursor.previous!=selected)r.transition_us=p.transfer[cursor.previous][selected];
    ++p.active;
  }
  auto begin=Clock::now();r.decision_us=micros(start,begin);r.executed=selected;
  bool failed=false;
  std::exception_ptr error;
  try{
    if(selected){
      try{failed=!work(DevicePath(selected));}catch(...){failed=true;}
      if(failed){r.degraded=true;r.executed=0;}
    }
    if(!r.executed&&!work(DevicePath::CPU))throw std::runtime_error("reference path failed");
  }catch(...){error=std::current_exception();}
  r.elapsed_us=micros(begin);
  {
    std::lock_guard lock(impl_->mutex);auto& p=impl_->profiles.at(id);
    --p.active;if(selected)impl_->reserved[domain(selected)]=false;
    if(failed){p.disabled[selected]=true;++p.generation[selected];}
    else if(!error){
      auto& c=p.live[r.load][selected];
      auto net=std::max(0.,r.elapsed_us-r.transition_us);
      c.deviation+=.15*(std::abs(net-c.service)-c.deviation);
      c.service+=.15*(std::clamp(net,.5*c.service,2*c.service)-c.service);
    }
  }
  if(error)std::rethrow_exception(error);
  cursor.previous=r.executed;++cursor.steps;
  return r;
}
} // namespace runtime
