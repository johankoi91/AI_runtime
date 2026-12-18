#include "runtime/hush_session.h"
#include "runtime/hush_plan.h"
#include "runtime/projection_router.h"
#include "runtime/hush_device_projection.h"
#include "runtime/graph_partition.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <thread>
using namespace runtime;
static void need(bool v,const char* why){if(!v)throw std::runtime_error(why);}
int main(int argc,char** argv){
 try{
  need(argc==4,"usage: hush_transitions MODEL A B");
  const auto m=HushModel::load(argv[1]);
  auto part=find_hush_df_projection(m.df_decoder);need(part.has_value(),"unsafe graph");
  auto router=std::make_shared<ProjectionRouter>(m);
  const auto a=read_wav_mono16(argv[2]),b=read_wav_mono16(argv[3]);
  CPUBackend ref;PlannedCPU plan(router);
  HushStreamSession scalar(m,ref),target(m,plan);
  MemoryPool pool,check;
  std::cout<<"{\"region\":[";
  for(auto k:part->nodes)std::cout<<(k==part->nodes.front()?"":",")<<k;
  std::cout<<"],\"pairs\":[";
  for(int from=0;from<4;++from)for(int to=0;to<4;++to){
    double worst[3]{};size_t copies=0;
    for(int reset=0;reset<2;++reset){
      scalar.reset();target.reset();router->reset_learning();
      auto before=router->totals();
      for(int i=0;i<44;++i){
        const unsigned expected=i<24?(unsigned)from:(unsigned)to;
        router->set_policy(ProjectionPolicy(unsigned(ProjectionPolicy::CPU)+expected));
        std::vector<float> x(160);
        for(int j=0;j<160;++j){const size_t at=(i*160+j)+14501*reset+2773*(from*4+to);
          x[j]=.62f*a[at%a.size()]+.19f*b[(at+1901)%b.size()];}
        auto f=AudioFrame::mono_16k(std::move(x));
        pool.reset();check.reset();
        auto y=target.process_audio(f,"feat_erb","feat_spec","m",plan,pool);
        auto z=scalar.process_audio(f,"feat_erb","feat_spec","m",ref,check);
        auto r=router->totals().last;
        need(r.executed==expected&&!r.degraded,"device not used");
        copies+=r.copy_bytes;
        for(int j=0;j<160;++j){
          double e=std::abs(double(y.samples()[j])-z.samples()[j]);
          need(std::isfinite(e)&&e<=5e-5,"PCM mismatch");
          int bucket=i==24?0:i>24&&i<=35?1:2;
          worst[bucket]=std::max(worst[bucket],e);
        }
      }
      need(router->totals().decisions==before.decisions+44,"lost route");
    }
    if(from||to)std::cout<<",";
    std::cout<<"{\"from\":"<<from<<",\"to\":"<<to<<",\"frames\":88,\"first\":"<<worst[0]
             <<",\"next11\":"<<worst[1]<<",\"other\":"<<worst[2]<<",\"explicit_bytes\":"<<copies<<"}";
  }
  for(unsigned i=0;i<3;++i){
    auto p=ProjectionPath(i);router->set_policy(ProjectionPolicy(i+2));router->quarantine(p);
    auto step=[&]{pool.reset();target.process_audio(AudioFrame::mono_16k(std::vector<float>(160,.005f)),
      "feat_erb","feat_spec","m",plan,pool);return router->totals().last;};
    auto d=step();need(d.degraded&&d.executed==0,"expected safe CPU fallback");
    const auto timeout=std::chrono::steady_clock::now()+std::chrono::seconds(8);
    while(!router->profiles()[i+1].eligible && std::chrono::steady_clock::now()<timeout)
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    need(step().executed==i+1,"device could not recover");
  }
  std::cout<<"],\"recovered_devices\":3,\"scheduler_bytes\":"<<router->scheduler_memory().scheduler_bytes<<"}\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
