#include "runtime/device_scheduler.h"
#include <atomic>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace runtime;
using P=DevicePath;
using Mode=DevicePolicy;
void check(bool ok,const char* msg){ if(!ok)throw std::runtime_error(msg); }
int main(){
 try{
  DeviceScheduler engine;
  const DeviceCosts costs{{{true,130,8},{true,125,10},{true,160,5},{true,180,5}}};
  auto h=engine.register_task("projection",costs);
  auto h2=engine.register_task("conv",costs);
  auto cpu=[](P){return true;};
  DeviceCursor c{0,1};
  auto eval=[&](Mode mode, double remaining=0){
    engine.reset_learning(h);c={0,1};
    return engine.execute(h,c,{remaining,0,mode},cpu);
  };
  auto held=eval(Mode::Automatic);
  check(held.executed==0&&held.held,"uncertainty must suppress a marginal switch");
  check(eval(Mode::NoHysteresis).executed==1,"ablation did not remove threshold");
  check(eval(Mode::Automatic,126).executed==1,"deadline must override hold");
  engine.set_transition(h,P::CPU,P::Metal,40);
  check(eval(Mode::Automatic).executed==0,"transition surcharge ignored");
  check(eval(Mode::NoTransfer,126).executed==1,"transition ablation");
  auto alt=costs;alt[2].service=2;engine.calibrate(h,2,alt);
  check(engine.execute(h,c,{0,2,Mode::Automatic},cpu).executed==2,"pressure profile ignored");
  std::promise<void> started,release;auto wait=release.get_future();
  auto other=std::async(std::launch::async,[&]{
    DeviceCursor cursor;
    return engine.execute(h2,cursor,{0,0,Mode::Metal},[&](P){started.set_value();wait.wait();return true;});
  });
  started.get_future().wait();
  const auto blocked=engine.execute(h,c,{0,0,Mode::TensorOps},cpu);
  const auto independent=engine.execute(h,c,{0,0,Mode::CoreML},cpu);
  release.set_value();other.get();
  check(blocked.degraded&&blocked.executed==0&&independent.executed==3,"resource-domain isolation");
  auto gated=engine.execute(h,c,{0,0,Mode::Automatic,1},cpu);
  check(gated.executed==0 && gated.forecast[3]<0 && engine.eligible(h,P::CoreML),
        "per-request gating leaked into device qualification");
  int attempts=0;
  auto failed=engine.execute(h,c,{0,0,Mode::Metal},[&](P p){++attempts;return p==P::CPU;});
  check(attempts==2&&failed.degraded&&!engine.eligible(h,P::Metal),"failed route not quarantined");
  check(engine.eligible(h2,P::Metal),"unrelated task disabled");
  check(!engine.requalify(h,P::Metal,[]{return false;}),"bad hardware probe accepted");
  check(engine.requalify(h,P::Metal,[]{return true;})&&engine.eligible(h,P::Metal),"recovery failed");
  try{engine.execute(h,c,{0,0,Mode::CPU},[](P){return false;});throw 0;}catch(const std::runtime_error&){}
  engine.reset_learning(h);
  auto bytes=engine.memory();
  check(bytes.profiles==2,"missing memory accounting");
  std::cout<<"PASS multi-task arbitration, deadlines, shared GPU, pressure, hysteresis, transition cost, quarantine and recovery; registered="<<bytes.profiles<<" scheduler_bytes="<<bytes.scheduler_bytes<<" signature_bytes="<<bytes.signature_bytes<<"\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
