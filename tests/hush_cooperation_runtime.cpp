// Real, asynchronously submitted streams. No forced compute plan. A failure
// rejects one completed TensorOps command before its state can be committed.
#include "runtime/hush_runtime.h"
#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"
#include "../src/hush_runtime_probe.h"
#include "../src/hush_gpu_planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Probe=runtime::voiceflow::detail::HushRuntimeProbe;
constexpr std::size_t width=32;

void check(bool ok,const char* why){
  if(!ok)throw std::runtime_error(why);
}
void planner_checks(){
  using P=HushGPUPlan;
  runtime::voiceflow::detail::GPUPlanner policy;
  const auto predicted=[&](size_t n,double slack=20000,bool enabled=true){
    return policy.predict(n,slack,enabled,2000,1000).plan;
  };
  for(auto n:{1,4,8,15,16,24,28,30,33,47,62,65,95,127})
    check(predicted(n)==P::Shader,"extrapolated across an unqualified shape");
  for(auto n:{31,32,48,63,64})
    check(predicted(n)==P::TensorGRU,"missing GRU placement");
  for(auto n:{96,128})
    check(predicted(n)==P::TensorFull,"missing incremental projection");
  check(predicted(128,20000,false)==P::Shader,"disabled TensorOps selected");
  policy.observe(32,P::Shader,2000.,900.);
  policy.observe(32,P::TensorGRU,1700.,1050.);
  check(predicted(32)==P::Shader,"CPU preference lost when both paths fit");
  check(predicted(32,1800)==P::TensorGRU,"deadline did not override CPU preference");
  check(predicted(31)==P::TensorGRU,"costs leaked across widths");
}
struct Lane {
  std::unique_ptr<HushStream> stream;
  std::vector<float> input;
  std::size_t submitted=0;
};

void feed(Lane& lane,std::size_t count){
  const auto end=Clock::now()+2s;
  for(;;){
    auto result=lane.stream->push({lane.submitted,{lane.input.data()+lane.submitted,count}});
    if(result==Push::Accepted)break;
    check(result==Push::Busy&&Clock::now()<end,"push failed");
    std::this_thread::yield();
  }
  lane.submitted+=count;
}

void trial(HushRuntime& engine,const HushModel& model,const std::vector<float>& a,
           const std::vector<float>& b){
  check(!a.empty()&&!b.empty(),"need non-empty audio");
  StreamOptions opts;
  opts.capacity=64;
  opts.budget=500ms;
  // Use a virtual playout timeline so a preemption or a slower control-plane
  // requalification cannot turn this numerical test into a timing test.
  opts.first_release=Clock::now()+10s;
  std::vector<Lane> lanes(width);
  for(std::size_t j=0;j<width;++j){
    auto& l=lanes[j];
    l.stream=engine.openStream(opts);
    l.input.resize(opts.capacity*hop);
    for(std::size_t i=0;i<l.input.size();++i)
      l.input[i]=.58f*a[(i+7013*j)%a.size()]+.21f*b[(i+3931*j)%b.size()];
  }
  auto drain=[&]{
    for(auto& l:lanes)check(l.stream->wait(3s),"worker stalled");
  };
  auto wave=[&](std::size_t begin,std::size_t end){
    for(auto i=begin;i<end;++i)feed(lanes[i],hop);
    drain();
    return engine.metrics();
  };
  // Pin no plan. Hint that CPU time should be preserved and allow the
  // scheduler to coalesce lanes. Retry a wave split by OS preemption.
  engine.set_host_load({.cpu_busy=true});
  bool full=false;
  for(int k=0;k<8&&!full;++k){
    auto before=engine.metrics();
    auto after=wave(0,width);
    full=after.gpu_steps==before.gpu_steps+width &&
         after.gpu_batches==before.gpu_batches+1 &&
         after.tensor_gru_batches==before.tensor_gru_batches+1;
  }
  check(full,"no production 32-lane TensorOps GRU batch");
  Probe::fail_next_tensor(engine);
  auto failed=engine.metrics();
  for(int k=0;k<8&&!failed.tensor_failures;++k)failed=wave(0,width);
  check(failed.gpu_available&&!failed.gpu_failures&&failed.tensor_failures==1 &&
        failed.gpu_takeovers>=31 && failed.gpu_takeovers<=width,
        "failure did not isolate exactly one TensorOps batch");

  // Two naturally small batches let Shader continue to serve all 32 streams.
  // Do not assume the control thread can inspect the quarantine in <40 ms.
  wave(0,width/2);
  auto shader=wave(width/2,width);
  check(shader.shader_batches>=failed.shader_batches+2 &&
        shader.gpu_steps==failed.gpu_steps+width && shader.gpu_available,
        "Shader unavailable after TensorOps failure");

  const auto limit=Clock::now()+4s;
  while(!engine.metrics().tensor_available && Clock::now()<limit)
    std::this_thread::sleep_for(2ms);
  const auto ready=engine.metrics();
  check(ready.tensor_available&&ready.tensor_recoveries==1,"TensorOps did not requalify");
  bool resumed=false;
  for(int k=0;k<8&&!resumed;++k){
    auto before=engine.metrics();
    auto after=wave(0,width);
    resumed=after.gpu_steps==before.gpu_steps+width &&
            after.gpu_batches==before.gpu_batches+1 &&
            after.tensor_gru_batches==before.tensor_gru_batches+1;
  }
  check(resumed,"no full TensorOps batch after requalification");
  // Every lane gets a different short final frame. finish() must flush
  // exactly one pending frame without leaking the padded suffix.
  for(std::size_t i=0;i<width;++i){
    feed(lanes[i],i+1);
    check(lanes[i].stream->finish()==Push::Accepted,"tail rejected");
  }
  drain();
  PlannedCPU cpu(nullptr,PlannedCPU::Transform::Neon);
  std::size_t expected_steps=0, takeovers=0, resumed_lanes=0;
  std::uint64_t failed_batch=0;
  double worst=0;
  for(auto& l:lanes){
    Hush reference(model,cpu,true);
    MemoryPool pool;
    const auto frames=(l.submitted+hop-1)/hop;
    expected_steps+=frames+1;
    bool seen_failure=false,seen_shader=false,seen_recovery=false;
    auto trace_plan=[&](const RouteResult& r){
      const std::string_view plan=r.gpu_plan;
      if(std::string_view(r.reason)=="gpu_takeover"){
        if(!failed_batch)failed_batch=r.batch_id;
        check(r.path==ComputePath::CPU && plan=="none" && !seen_failure &&
              r.batch_id==failed_batch && r.batch_size==failed.gpu_takeovers,
              "invalid takeover trace");
        seen_failure=true;
        ++takeovers;
      }else{
        check(r.path==ComputePath::Metal && (plan=="shader"||plan=="tensor_gru"),
              "unexpected CPU or GPU path");
        if(seen_failure&&plan=="shader")seen_shader=true;
        if(seen_shader&&plan=="tensor_gru")seen_recovery=true;
      }
    };
    trace_plan(Probe::first_step(*l.stream));
    for(std::size_t t=0;t<=frames;++t){
      PCM y{};
      pool.reset();
      if(t==frames)check(reference.finish(y,cpu,pool),"missing oracle tail");
      else{
        std::copy_n(l.input.data()+t*hop,std::min(hop,l.submitted-t*hop),y.begin());
        reference.process(y,cpu,pool);
      }
      if(!t)continue;
      auto offset=(t-1)*hop;
      auto valid=std::min(hop,l.submitted-offset);
      auto due=opts.first_release+opts.budget+int(t-1)*hop_period;
      Result r;
      Packet p;
      check(l.stream->poll_trace(r)&&r.key==Key{l.stream->id(),1,offset}&&r.valid==valid,
            "trace key, count or order mismatch");
      trace_plan(r.route);
      check(l.stream->read(due,p)==Read::Ready&&p.deadline==due&&p.key==r.key&&
            p.valid==valid&&p.delivery.outcome==Outcome::Enhanced&&p.delivery.samples==r.samples,
            "playout mismatch");
      for(std::size_t k=0;k<hop;++k){
        const auto delta=std::abs(double(r.samples[k])-(k<valid?y[k]:0.f));
        check(std::isfinite(delta)&&delta<=(k<valid?5e-5:0.),"wrong PCM after device change");
        worst=std::max(worst,delta);
      }
    }
    resumed_lanes+=seen_recovery;
    Result extra;
    Packet end;
    auto stats=l.stream->metrics();
    check(l.stream->read(Time::max(),end)==Read::End&&!l.stream->poll_trace(extra)&&
          stats.enhanced==frames&&!stats.trace_dropped,"trace or tail imbalance");
  }
  auto m=engine.metrics();
  check(takeovers==m.gpu_takeovers && resumed_lanes==takeovers &&
        m.cpu_steps==takeovers && m.cpu_steps+m.gpu_steps==expected_steps &&
        m.tensor_recoveries==1 && m.tensor_failures==1 && !m.gpu_failures && !m.gpu_recoveries &&
        m.shader_batches+m.tensor_gru_batches==m.gpu_batches && !m.tensor_full_batches,
        "step, fault or device accounting mismatch");
  std::cout<<"32 streams, "<<m.tensor_gru_batches<<" TensorOps batches, "
           <<m.shader_batches<<" Shader batches, "<<takeovers<<" CPU takeovers, "
           <<m.tensor_recoveries<<" TensorOps recovery, max_abs="<<worst<<"\n";
}
}
int main(int argc,char** argv){
  try{
    check(argc==4,"usage: hush_cooperation_runtime MODEL A B");
    planner_checks();
    HushOptions options;
    options.max_batch_size=width;
    options.max_streams=width;
    options.max_batch_wait=8ms;
    HushRuntime engine(argv[1],options);
    auto m=engine.metrics();
    if(!m.tensor_available){
      std::cout<<"No qualified TensorOps device: "<<m.tensor_status<<"\n";
      return 77;
    }
    trial(engine,HushModel::load(argv[1]),read_wav_mono16(argv[2]),read_wav_mono16(argv[3]));
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
  return 0;
}
