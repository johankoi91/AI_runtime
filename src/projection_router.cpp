#include "runtime/projection_router.h"
#include "runtime/graph_partition.h"
#include <condition_variable>
#include <thread>
#include "runtime/detail/hush_ops.h"
#include "runtime/detail/hush_topology.h"
#include "runtime/hush_device_projection.h"
#include "runtime/hush_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace runtime {
namespace {
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a,Clock::time_point b=Clock::now()){
  return std::chrono::duration<double,std::micro>(b-a).count();
}
void cpu(const float* x,const float* w,float* y) {
  hush_ops::project(x,w,y,1,256,640,false);
  for(int i=0;i<640;++i) y[i]=std::tanh(y[i]);
}
void merge(const float* activated,const float* skip,float* output) {
  for(int bin=0;bin<64;++bin)
    for(int j=0;j<10;++j)
      output[10*bin+j]=activated[10*bin+j]+skip[64*j+bin];
}
constexpr double limit=5e-5;

} // namespace
struct ProjectionRouter::Impl {
  std::array<std::unique_ptr<HushDeviceProjection>,4> devices;
  std::array<ProjectionProfile,4> profiles;
  DeviceScheduler scheduler;
  DeviceScheduler::Handle handle=0;
  const HushModel* model=nullptr;
  std::array<DeviceCosts,3> costs{};
  unsigned active=0;
  std::array<unsigned,4> retry{};
  std::array<Clock::time_point,4> after{};
  std::condition_variable wake;
  std::jthread maintenance;
  const float* weights=nullptr;
  ProjectionTotals totals{};
  std::mutex control;
  ProjectionPolicy policy;
  unsigned load=0;
  explicit Impl(ProjectionPolicy p):policy(p){}
  void defer(unsigned i){
    retry[i]=std::min(5u,retry[i]+1);
    after[i]=Clock::now()+std::chrono::milliseconds(125 << retry[i]);
    wake.notify_one();
  }
  void disable(unsigned i,std::string reason) {
    profiles[i].eligible=false;
    profiles[i].reason=std::move(reason);
  }
  // Measure binding + actual completion + output access. The shared variant
  // writes into the device-owned buffer and consumes y directly in merge().
  void measure(unsigned i,unsigned level) {
    auto& p=profiles[i];
    if (!p.eligible) return;
    std::array<float,256> x{};
    std::array<float,640> golden{}, tmp{}, skip{}, result{};
    auto* dev=devices[i].get();
    std::array<double,13> shared{},copied{};
    for(int n=0;n<16;++n) {
      for(unsigned j=0;j<x.size();++j)
        x[j]=float(.61*std::sin((n+3)*(j+1)*.1783)+.17*std::cos(j*.25+n));
      cpu(x.data(),weights,golden.data());
      for (int k=0;k<2;++k) {
        const bool copy=(k+n)%2;
        const auto start=Clock::now();
        const float* y=tmp.data();
        ProjectionStats stats{};
        if(i==0) cpu(x.data(),weights,tmp.data());
        else {
          auto* in=dev->input_data();
          if(!in) {disable(i,"missing shared input");return;}
          if(!copy) std::copy(x.begin(),x.end(),in);
          if(!dev->run(copy?x.data():in,copy?tmp.data():nullptr,stats,true) || !stats.activated) {
            disable(i,"device failed qualification: "+dev->reason());return;
          }
          if(!copy) { y=dev->output_data(); stats.input_bytes+=sizeof(x); }
          if(!y){disable(i,"missing device output");return;}
        }
        merge(y,skip.data(),result.data());
        const double dt=us(start);
        if(n>=3)(copy?copied:shared)[n-3]=dt;
        if(copy)p.copied_bytes=stats.input_bytes+stats.output_bytes;
        else p.shared_bytes=stats.input_bytes+stats.output_bytes;
        for(unsigned j=0;j<result.size();++j) {
          double err=std::abs(double(result[j])-golden[j]);
          if(!std::isfinite(err)) {disable(i,"non-finite projection");return;}
          p.worst_error=std::max(p.worst_error,err);
        }
      }
    }
    std::sort(shared.begin(),shared.end()); std::sort(copied.begin(),copied.end());
    p.median_us[level]=shared[6]; p.copied_us[level]=copied[6];
    costs[level][i]={true,shared[6],std::max(.01,shared[11]-shared[6])};
    if(p.worst_error>limit) disable(i,"max absolute error exceeds 5e-5");
  }
};
ProjectionRouter::ProjectionRouter(const HushModel& m,ProjectionPolicy policy):p_(std::make_unique<Impl>(policy)){
  if(!matches_hush_topology(m))throw std::invalid_argument("projection requires the verified Hush graph");
  auto& q=*p_;
  auto region=find_hush_df_projection(m.df_decoder);
  if(!region)throw std::invalid_argument("DF partition is not safe to dispatch");
  q.model=&m;
  q.weights=m.df_decoder.initializer(m.df_decoder.nodes.at(region->nodes.front()).inputs.at(1)).values.data();
  q.profiles[0].eligible=true;
  for(unsigned i=1;i<=3;++i) {
    auto start=Clock::now();
    try {
      auto& d=q.devices[i];
      d=std::make_unique<HushDeviceProjection>(m,static_cast<ProjectionPath>(i-1));
      q.profiles[i].preference=d->preferred_device();
      if(!d->available())q.disable(i,d->reason());
      else q.profiles[i].eligible=true;
    } catch(const std::exception& e) {q.disable(i,e.what());}
    q.profiles[i].cold_us=us(start);
  }
  for(unsigned i=0;i<4;++i){
    q.measure(i,0);
    q.costs[0][i].eligible=q.profiles[i].eligible;
    if(i&&q.profiles[i].eligible)q.profiles[i].preference=q.devices[i]->preferred_device();
  }
  q.handle=q.scheduler.register_task("DF/256x640/tanh",q.costs[0]);
  // Calibrate ordered pairs independently. A service sample already pays
  // staging and synchronization, so use only the excess over a same-path pair.
  std::array<float,256> x{};std::array<float,640> y{};
  for(size_t j=0;j<x.size();++j)x[j]=float(.25*std::sin(j*.31));
  auto call=[&](unsigned i){
    if(!i){cpu(x.data(),q.weights,y.data());return true;}
    ProjectionStats stats;
    return q.devices[i]->run(x.data(),nullptr,stats,true)&&stats.activated;
  };
  for(unsigned to=0;to<4;++to)for(unsigned from=0;from<4;++from){
    if(to==from||!q.profiles[to].eligible||!q.profiles[from].eligible)continue;
    std::array<double,7> extra{};bool ok=true;
    for(unsigned k=0;k<extra.size();++k){
      auto time=[&](unsigned prev){
        ok=call(prev)&&ok;auto begin=Clock::now();ok=call(to)&&ok;return us(begin);
      };
      const auto a=time(k%2?from:to);
      const auto b=time(k%2?to:from);
      extra[k]=k%2?a-b:b-a;
    }
    std::sort(extra.begin(),extra.end());
    if(ok)q.scheduler.set_transition(q.handle,DevicePath(from),DevicePath(to),std::max(0.,extra[3]));
  }
  // A failed device is re-created and tested on a control thread. Never
  // allocate a model, sleep or retry stateful inference on the audio path.
  q.maintenance=std::jthread([this,&q](std::stop_token stop){
    std::unique_lock lock(q.control);
    while(!stop.stop_requested()){
      unsigned pick=0;
      for(unsigned i=1;i<4;++i)if(q.retry[i]&&(!pick||q.after[i]<q.after[pick]))pick=i;
      if(!pick){q.wake.wait(lock);continue;}
      if(Clock::now()<q.after[pick]){q.wake.wait_until(lock,q.after[pick]);continue;}
      lock.unlock();
      bool ok=false;
      try {ok=requalify(ProjectionPath(pick-1));}catch(...){ok=false;}
      lock.lock();
      if(!ok&&q.retry[pick])q.defer(pick);
    }
  });
}
ProjectionRouter::~ProjectionRouter(){
  {std::lock_guard lock(p_->control);p_->maintenance.request_stop();p_->wake.notify_all();}
  if(p_->maintenance.joinable())p_->maintenance.join();
}
void ProjectionRouter::set_policy(ProjectionPolicy p){std::lock_guard lock(p_->control);p_->policy=p;}
void ProjectionRouter::set_load(ProjectionLoad l){
  if(unsigned(l)>=3)throw std::invalid_argument("unknown pressure class");
  std::lock_guard lock(p_->control);p_->load=unsigned(l);
}
void ProjectionRouter::calibrate(ProjectionLoad pressure){
  if(unsigned(pressure)>=3)throw std::invalid_argument("unknown pressure class");
  std::lock_guard lock(p_->control);
  if(p_->active)throw std::logic_error("calibration requires idle devices");
  for(unsigned i=0;i<4;++i) {
    p_->measure(i,unsigned(pressure));
    p_->costs[unsigned(pressure)][i].eligible=p_->profiles[i].eligible;
    if(i && p_->profiles[i].eligible)
      p_->profiles[i].preference=p_->devices[i]->preferred_device();
  }
  p_->scheduler.calibrate(p_->handle,unsigned(pressure),p_->costs[unsigned(pressure)]);
}
std::array<ProjectionProfile,4> ProjectionRouter::profiles()const{
  std::lock_guard lock(p_->control);return p_->profiles;
}
ProjectionTotals ProjectionRouter::totals()const{std::lock_guard lock(p_->control);return p_->totals;}
void ProjectionRouter::clear_totals(){std::lock_guard lock(p_->control);p_->totals={};}
void ProjectionRouter::reset_learning(){
  std::lock_guard lock(p_->control);
  if(p_->active)throw std::logic_error("reset requires idle workers");
  p_->scheduler.reset_learning(p_->handle);p_->totals={};
}
DeviceMemory ProjectionRouter::scheduler_memory() const{return p_->scheduler.memory();}
void ProjectionRouter::quarantine(ProjectionPath path){
  if(unsigned(path)>2)throw std::invalid_argument("invalid path");
  std::lock_guard lock(p_->control);
  auto i=1+unsigned(path);
  p_->scheduler.quarantine(p_->handle,DevicePath(i));
  p_->disable(i,"path disabled by control thread");
  p_->defer(i);
}
bool ProjectionRouter::requalify(ProjectionPath path){
  if(unsigned(path)>2)return false;
  auto& q=*p_;const auto i=1+unsigned(path);
  {
    std::lock_guard lock(q.control);
    if(q.profiles[i].eligible)return true;
  }
  // Only the failed lane is reserved. A new context is checked before
  // publication. Other lanes and in-flight CPU work remain independent.
  Impl probe(ProjectionPolicy::CPU);
  const bool ok=q.scheduler.requalify(q.handle,DevicePath(i),[&]{
    probe.devices[i]=std::make_unique<HushDeviceProjection>(*q.model,path);
    if(!probe.devices[i]->available())return false;
    probe.weights=q.weights;probe.profiles[i].eligible=true;
    probe.measure(i,0);
    if(!probe.profiles[i].eligible)return false;
    probe.profiles[i].preference=probe.devices[i]->preferred_device();
    std::lock_guard lock(q.control);
    if(q.profiles[i].eligible)return true;
    std::swap(q.devices[i],probe.devices[i]);q.profiles[i]=probe.profiles[i];
    return true;
  });
  std::lock_guard lock(q.control);
  if(ok&&q.scheduler.eligible(q.handle,DevicePath(i))){
    q.retry[i]=0;return true;
  }
  return false;
}
void ProjectionRouter::execute(const float* x,const float* w,float* scratch,const float* skip,
                               float* output,ProjectionCursor& cursor,const SharedProjectionInput* shared) {
  auto& q=*p_;
  if(w!=q.weights)throw std::invalid_argument("projection router belongs to another model");
  ProjectionRecord r;
  const auto previous=cursor.previous;const bool has_previous=cursor.steps!=0;
  DeviceBudget budget;
  {
    std::lock_guard lock(q.control);
    budget.remaining_us=DeviceDeadline::remaining_us();
    budget.policy=q.policy;budget.pressure=q.load;++q.active;
    // Core ML remains available for forced hardware diagnostics.
    if (q.policy==ProjectionPolicy::Automatic)
      budget.allowed_paths &= ~(1u << unsigned(DevicePath::CoreML));
  }
  bool failed=false;
  try{
    auto decision=q.scheduler.execute(q.handle,cursor,budget,[&](DevicePath path){
      if(path==DevicePath::CPU){cpu(x,w,scratch);merge(scratch,skip,output);return true;}
      failed=true;
      auto& dev=*q.devices[unsigned(path)];ProjectionStats stats{};
      auto begin=Clock::now();auto* in=shared?shared->data():dev.input_data();
      if(!in)return false;
      if(!shared)std::copy_n(x,256,in);
      r.handoff_us=us(begin);
      const bool valid=dev.run(in,nullptr,stats,true,shared);
      auto* y=valid?dev.output_data():nullptr;
      r.hardware_us=stats.gpu_us;r.copy_bytes=(shared?0:sizeof(float)*256)+stats.input_bytes+stats.output_bytes;
      if(!valid||!stats.activated||!y||!std::all_of(y,y+640,[](float v){return std::isfinite(v);}))return false;
      merge(y,skip,output);failed=false;return true;
    });
    static_cast<DeviceDecision&>(r)=decision;
  } catch(...) {std::lock_guard lock(q.control);--q.active;throw;}
  std::lock_guard lock(q.control);--q.active;
  if(failed){q.disable(r.requested,"runtime error, path quarantined");q.defer(r.requested);}
  auto& t=q.totals;
  ++t.routes[r.executed];++t.decisions;t.degraded+=r.degraded;t.held+=r.held;
  t.switches+=has_previous&&previous!=r.executed;
  t.decision_us+=r.decision_us;t.execution_us+=r.elapsed_us;t.copy_bytes+=r.copy_bytes;
  t.error_us+=std::abs(r.forecast[r.executed]-r.elapsed_us);
  t.last=r;
}
} // namespace runtime
