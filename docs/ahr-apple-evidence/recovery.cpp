#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <map>
#include "runtime/audio.h"
#include "runtime/cpu_backend.h"
#include "runtime/hush_model.h"
#include "runtime/hush_session.h"

using namespace runtime;
using Clock=std::chrono::steady_clock;
using Frames=std::vector<AudioFrame>;
int main(int argc,char**argv){
 if (argc!=4) throw std::runtime_error("usage: recovery bundle wav forward|reverse");
 const auto model=HushModel::load(argv[1]);
 const auto pcm=read_wav_mono16(argv[2]);
 if (pcm.empty()) throw std::runtime_error("empty audio");
 CPUBackend backend;
 auto describe=[](const OnnxGraph &g){
    auto p=OnnxExecutionPlan::state_only(g);
    std::cout<<"keep="<<p.nodes().size()<<"/"<<g.nodes.size()<<" ";
    for(auto &n:p.nodes()){auto &v=g.nodes[n.graph_index]; if(v.op_type=="Pad"||v.op_type=="GRU")std::cout<<v.op_type<<"("<<v.name<<") ";}
    std::cout<<"\n";
 };
 describe(model.erb_decoder);describe(model.df_decoder);
 constexpr int warm=48, after=12, events=16;
 Frames inputs;
 for(int i=0;i<warm+events*(32+after);++i){
   std::vector<float> samples(160);
   for(int j=0;j<160;++j) samples[j]=pcm[(i*160+j)%pcm.size()];
   inputs.emplace_back(AudioFrame::mono_16k(std::move(samples)));
 }
 std::vector<std::string> modes{"step","batch","skip_synthesis","last_only","split_full_net","slice","drop","no_repair"};
 std::vector<int> lengths{2,4,8,16,32};
 if (std::string(argv[3])=="reverse") {
   modes={"step","slice","split_full_net","last_only","skip_synthesis","batch"};
   std::reverse(lengths.begin(),lengths.end());
 }
 for(int span:lengths){
   std::vector<float> reference;
   for(auto mode:modes){
     HushStreamSession s(model,backend);
     MemoryPool pool;
     auto run=[&](const Frames& chunk,int kind=0){
       s.expired_mode=kind;
       auto out=s.process_audio_batch(chunk,"feat_erb","feat_spec","m",backend,pool);
       pool.reset(); return out;
     };
     int pos=0;
     for(;pos<warm;++pos)run({inputs[pos]});
     std::vector<double> costs;
     double max_delta=0, first_max=0, tail_max=0;
     int compared=0;
     for(int ev=0;ev<events;++ev){
       Frames all(inputs.begin()+pos,inputs.begin()+pos+span);
       Frames prefix(all.begin(),all.end()-1),last{all.back()};
       std::vector<Frames> singles;
       for(auto &a:all) singles.push_back(Frames{a});
       auto start=Clock::now();
       if(mode=="step"){for(auto &a:singles) run(a);}
       else if(mode=="batch") run(all);
       else if(mode=="skip_synthesis") run(all,4);
       else if(mode=="last_only") run(all,5);
       else if(mode=="split_full_net"){run(prefix,3);run(last);}
       else if(mode=="slice"){run(prefix,2);run(last);}
       else if(mode=="no_repair"){run(all,2);}
       else if(mode=="drop"){}
       auto stop=Clock::now();
       costs.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
       pos+=span;
       for(int j=0;j<after;++j){
          auto out=run({inputs[pos++]});
          if(out.size()!=1||out[0].sample_count()!=160)throw std::runtime_error("count");
          for(float v:out.front().samples()){
             if(!std::isfinite(v))throw std::runtime_error("nan");
             if(mode=="step")reference.push_back(v);
             double delta=std::abs(double(v)-reference.at(compared++));
             max_delta=std::max(max_delta,delta);
             if(!j)first_max=std::max(first_max,delta);
             else tail_max=std::max(tail_max,delta);
          }
       }
     }
     for(auto cost:costs)std::cerr<<span<<","<<mode<<","<<cost<<"\n";
     std::sort(costs.begin(),costs.end());
     std::cout<<"n="<<span<<" mode="<<mode<<" med_ms="<<(costs[events/2-1]+costs[events/2])/2<<" samples="<<compared<<" max_err="<<max_delta<<" first="<<first_max<<" tail="<<tail_max<<std::endl;
   }
 }
}
