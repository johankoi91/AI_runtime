#pragma once
// This header is compiled only into the standalone comparison dylib.
#include "runtime/hush_session.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace runtime::voiceflow {
struct ComparisonGraph {
  using Callback = int (*)(int,float*,float*);
  // The standalone driver creates one runtime on its calling thread.
  static inline thread_local Callback install=nullptr;
  struct History { std::array<float,1600> values{}; };
  struct Work { HushFeatures f; Tensor mask,coefs; };
  Callback callback=install;
  static constexpr std::size_t limit=128;
  std::array<Work,limit> work{};
  alignas(64) float x[limit*1760],y[limit*2272];

  template<class Jobs>
  void run(Jobs& jobs, std::vector<HushStreamSession::Lane>& lanes,
           std::vector<AudioFrame>& outputs) {
    const std::size_t n=lanes.size();
    if(!n||n>limit||!callback)throw std::logic_error("invalid comparison batch");
    for(std::size_t i=0;i<n;++i){
      auto& b=work[i];
      auto& l=lanes[i];
      b.f=l.session->frontend_.process_planned(*l.input,true,true);
      auto* row=x+1760*i;
      std::copy_n(b.f.erb.data<float>(),32,row);
      std::copy_n(b.f.df.data<float>(),128,row+32);
      const auto& state=jobs[i].s->external_state.values;
      std::copy(state.begin(),state.end(),row+160);
    }
    if(callback(int(n),x,y)!=0)throw std::runtime_error("external Hush inference failed");
    if(!std::all_of(y,y+2272*n,[](float f){return std::isfinite(f);}))
      throw std::runtime_error("non-finite external output");
    for(std::size_t i=0;i<n;++i){
      auto& l=lanes[i];
      auto& b=work[i];
      const auto* row=y+2272*i;
      b.mask=l.pool->allocate_tensor({1,32});
      b.coefs=l.pool->allocate_tensor({1,1,64,10});
      std::copy_n(row,32,b.mask.data<float>());
      std::copy_n(row+32,640,b.coefs.data<float>());
      std::copy_n(row+672,1600,jobs[i].s->external_state.values.data());
      outputs.push_back(l.session->render_planned(b.f,b.mask,b.coefs,*l.pool));
      b={};
    }
  }
};
} // namespace runtime::voiceflow
