#pragma once
#include "runtime/hush_df_metal.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace runtime::voiceflow::detail {

// Hush FP32 on Apple M5 Pro. Only use exact widths. The cost of a panel
// jumps at 33 and 65. Benchmark records and generator in benchmarks/tensorops.
using Plan = HushGPUPlan;
struct BatchProfile {
  std::size_t width;
  Plan candidate;
  double shader_wall, candidate_wall, shader_cpu, candidate_cpu;
};
#include "hush_m5_profile.inc"

inline const char* plan_name(Plan p) {
  switch(p){
    case Plan::Shader: return "shader";
    case Plan::TensorGRU: return "tensor_gru";
    case Plan::TensorFull: return "tensor_full";
  }
  return "none";
}

class GPUPlanner {
  struct Observation {
    double wall=0, cpu=0, deviation=0;
    unsigned samples=0;
    void add(double t,double cost){
      if(!(t>0 && cost>0 && std::isfinite(t) && std::isfinite(cost)))return;
      if(samples==0){ wall=t;cpu=cost; }
      else {
        deviation+=.125*(std::min(wall,std::abs(t-wall))-deviation);
        wall+=.125*(std::clamp(t,.5*wall,2*wall)-wall);
        cpu+=.125*(std::clamp(cost,.5*cpu,2*cpu)-cpu);
      }
      ++samples;
    }
  };
  struct Entry {
    const BatchProfile* profile=nullptr;
    std::array<Observation,3> timings{};
    Plan previous=Plan::Shader;
  };
  std::array<Entry,129> samples_{};
 public:
  GPUPlanner(){for(const auto& p:profiles)samples_[p.width].profile=&p;}
  static constexpr std::size_t minimum_width=profiles[0].width;

  struct Prediction {Plan plan; double us,cpu;};
  Prediction predict(std::size_t n,double left,bool enabled,double fallback,double host) const {
    const auto& e=samples_[n];
    if(!e.profile)return {Plan::Shader,fallback,host};
    if(!enabled) return {Plan::Shader,fallback,host};
    auto& p=*e.profile;
    const auto& a=e.timings[0];
    const auto& b=e.timings[unsigned(p.candidate)];
    const double relative_time=p.candidate_wall/p.shader_wall;
    const double relative_cpu=p.candidate_cpu/p.shader_cpu;
    // Until both paths have been observed, normalize paired priors by
    // the measured path, keeping unobserved and measured clock rates comparable.
    double ta=a.samples?a.wall:b.samples?b.wall/relative_time:p.shader_wall;
    double ca=a.samples?a.cpu:b.samples?b.cpu/relative_cpu:p.shader_cpu;
    double tb=b.samples?b.wall:ta*relative_time;
    double cb=b.samples?b.cpu:ca*relative_cpu;
    const Prediction shader{Plan::Shader,ta,ca},tensor{p.candidate,tb,cb};
    if(std::max(ta,tb)>left)return tb<ta?tensor:shader;
    // CPU differences of up to 2% are treated as ties. Switch only for a
    // whole-batch improvement beyond the recent timing noise.
    if(cb>ca*1.02)return shader;
    if(ca>cb*1.02)return tensor;
    const auto margin=std::max({10.,.01*ta,.5*(a.deviation+b.deviation)});
    if(ta-tb>margin)return tensor;
    if(tb-ta>margin)return shader;
    return e.previous==p.candidate?tensor:shader;
  }
  void observe(std::size_t n,Plan plan,double wall,double cpu){
    auto& e=samples_[n];
    if(!e.profile)return;
    e.timings[unsigned(plan)].add(wall,cpu);
    e.previous=plan;
  }
};

} // namespace runtime::voiceflow::detail
