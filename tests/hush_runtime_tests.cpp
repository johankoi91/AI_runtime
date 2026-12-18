// Asynchronous I/O checks with a fresh single-stream NEON reference per epoch.
#include "runtime/hush_runtime.h"
#include "../src/hush_runtime_probe.h"
#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Audio = std::vector<float>;
using Samples = std::span<const float>;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

// Busy has no side effects. Full is a capacity decision and must be visible.
template<class F> Push send(F f) {
  auto stop = Clock::now() + 2s;
  for (;;) {
    auto status = f();
    if (status != Push::Busy) return status;
    require(Clock::now() < stop, "I/O permanently busy");
    std::this_thread::yield();
  }
}

void submit(HushStream& s, uint64_t start, Samples x) {
  require(send([&]{return s.push({start,x});}) == Push::Accepted, "push rejected");
}

void seal(HushStream& s) {
  require(send([&]{return s.finish();}) == Push::Accepted, "tail rejected");
}

Audio source(const char* path) {
  Audio x=read_wav_mono16(path);
  auto peak=std::max_element(x.begin(),x.end(),[](float a,float b){return std::abs(a)<std::abs(b);});
  require(x.size()>=64*hop && std::abs(*peak)>1e-4f, "need speech input");
  std::rotate(x.begin(),peak,x.end());
  return x;
}

Audio golden(const HushModel& model,Samples input,bool protect) {
  PlannedCPU cpu;
  Hush hush(model,cpu,protect);
  MemoryPool pool;
  Audio out;
  PCM block{};
  for (size_t i=0;i<input.size();i+=hop) {
    block.fill(0);
    std::copy_n(input.data()+i,std::min(hop,input.size()-i),block.begin());
    pool.reset();
    hush.process(block,cpu,pool);
    if (i) out.insert(out.end(),block.begin(),block.end());
  }
  pool.reset();
  require(hush.finish(block,cpu,pool),"reference flush failed");
  out.insert(out.end(),block.begin(),block.end());
  out.resize(input.size());
  return out;
}

StreamOptions config(uint64_t first) {
  StreamOptions opts;
  opts.budget=500ms;
  opts.capacity=64;
  opts.first_sample=first;
  opts.first_release=Clock::now();
  opts.late=LateAction::AlignedInput;
  return opts;
}

double verify(HushStream& stream,StreamOptions opts,Samples ref,uint64_t epoch) {
  require(stream.wait(5s),"worker did not drain");
  Packet packet;
  Result trace;
  double worst=0;
  for (size_t i=0;i<ref.size();i+=hop) {
    const Key key{stream.id(),epoch,opts.first_sample+i};
    const auto valid=std::min(hop,ref.size()-i);
    const auto deadline=opts.first_release+opts.budget+hop_period*int(i/hop);
    require(stream.poll_trace(trace) && trace.key==key && trace.valid==valid,
            "trace order, tail length or epoch mismatch");
    require(stream.read(deadline-1us,packet)==Read::Pending,"early delivery");
    require(stream.read(deadline,packet)==Read::Ready && packet.key==key &&
            packet.valid==valid && packet.deadline==deadline,"delivery identity mismatch");
    require(packet.delivery.outcome==Outcome::Enhanced,"unexpected fallback");
    for (size_t k=0;k<valid;++k) {
      const auto err=std::abs(double(trace.samples[k])-ref[i+k]);
      require(std::isfinite(err) && err<=5e-5 && packet.delivery.samples[k]==trace.samples[k],
              "PCM diverged from single-stream reference or trace");
      worst=std::max(worst,err);
    }
  }
  require(!stream.poll_trace(trace) && stream.read(Time::max(),packet)==Read::End,"extra output");
  auto stats=stream.metrics();
  require(stats.submitted_samples==ref.size() && stats.enhanced==(ref.size()+hop-1)/hop &&
          stats.delivered==stats.enhanced && !stats.missing && !stats.fallback && !stats.trace_dropped,
          "stream counters disagree");
  return worst;
}

void concurrent(const char* path,const HushModel& model,const Audio& a,const Audio& b) {
  constexpr int n=8;
  HushOptions limits;
  limits.max_streams=n;
  limits.max_batch_size=4;
  limits.max_batch_wait=1500us;
  limits.max_cpu_workers=2;
  limits.protect=false;
  HushRuntime rt(path,limits);
  Audio inputs[n],refs[n];
  StreamOptions configs[n];
  std::unique_ptr<HushStream> lanes[n];
  for (int j=0;j<n;++j) {
    inputs[j].resize((18+j)*hop+1+j*17);
    for(size_t i=0;i<inputs[j].size();++i)
      inputs[j][i]=.48f*a[i+j*43]+.27f*b[i+j*111];
    refs[j]=golden(model,inputs[j],false);
  }
  for(int j=0;j<n;++j){
    configs[j]=config(10000*j+19);
    lanes[j]=rt.openStream(configs[j]);
    for(int k=0;k<j;++k)require(lanes[k]->id()!=lanes[j]->id(),"reused stream ID");
  }
  bool full=false;
  try {auto extra=rt.openStream();} catch(const std::length_error&) {full=true;}
  require(full && rt.metrics().streams==n,"stream limit bypassed");

  // Different block boundaries, producers and lengths. A stream cannot
  // appear twice in the same batch even when multiple hops are available.
  auto feed=[&](int j) {
    const size_t sizes[]={80,240,127,320};
    for(size_t i=0,k=j;i<inputs[j].size();++k){
      auto size=std::min(sizes[k%4],inputs[j].size()-i);
      submit(*lanes[j],configs[j].first_sample+i,Samples(inputs[j]).subspan(i,size));
      i+=size;
    }
    seal(*lanes[j]);
  };
  std::vector<std::future<void>> producers;
  for(int j=n-1;j>=0;--j)producers.push_back(std::async(std::launch::async,feed,j));
  for(auto& p:producers)p.get();
  double worst=0;
  for(int i=0;i<n;++i){
    int j=(i*3)%n;
    worst=std::max(worst,verify(*lanes[j],configs[j],refs[j],1));
  }
  const auto m=rt.metrics();
  require(m.max_batch>1 && m.max_batch<=limits.max_batch_size,"dynamic batch size");
  std::cout<<"independent streams="<<n<<" max_batch="<<m.max_batch
           <<" gpu_steps="<<m.gpu_steps<<" cpu_steps="<<m.cpu_steps<<" max_abs="<<worst<<'\n';

  rt.set_host_load({false,true,false});
  auto opt=config(774);
  lanes[0]->reset(opt.first_release,opt.first_sample);
  submit(*lanes[0],opt.first_sample,inputs[3]);
  seal(*lanes[0]);
  verify(*lanes[0],opt,refs[3],2);
  require(rt.metrics().gpu_steps==m.gpu_steps && rt.metrics().cpu_steps>m.cpu_steps,
          "host GPU contention ignored");
  const auto old_id=lanes[0]->id();
  lanes[0].reset();
  auto replacement=rt.openStream();
  require(replacement->id()!=old_id && rt.metrics().streams==n,"invalid slot reuse");
}

void reset_and_tail(const char* path,const HushModel& model,const Audio& a,const Audio& b) {
  HushOptions limits;
  limits.allow_gpu=false;
  limits.max_cpu_workers=2;
  limits.max_batch_size=2;
  limits.max_streams=2;
  auto rt=std::make_unique<HushRuntime>(path,limits);
  auto opt=config(0);
  auto x=rt->openStream(opt),y=rt->openStream(opt);
  submit(*x,0,Samples(a).first(24*hop));
  submit(*y,0,Samples(b).first(4*hop));
  auto next=config(8501);
  x->reset(next.first_release,next.first_sample);
  require(send([&]{return x->push({0,Samples(a).first(hop)});})==Push::OutOfOrder,
          "accepted a discontinuity");
  PCM invalid{};
  invalid.back()=std::numeric_limits<float>::quiet_NaN();
  bool rejected=false;
  try {send([&]{return x->push({next.first_sample,invalid});});}
  catch(const std::invalid_argument&) {rejected=true;}
  require(rejected,"accepted nonfinite audio");
  submit(*x,next.first_sample,Samples(b).first(73));
  seal(*x);
  submit(*y,4*hop,Samples(b).subspan(4*hop,6*hop));
  seal(*y);
  verify(*x,next,golden(model,Samples(b).first(73),true),2);
  verify(*y,opt,golden(model,Samples(b).first(10*hop),true),1);
  require(!rt->metrics().gpu_steps && rt->metrics().cpu_steps,"GPU disabled but used");
  x->reset();
  submit(*x,0,Samples(a).first(16*hop));
  x.reset(); // destruction with queued work
  rt.reset(); // the live handle retains all shared dependencies
  y->reset(next.first_release,next.first_sample);
  submit(*y,next.first_sample,Samples(a).first(3*hop));
  seal(*y);
  verify(*y,next,golden(model,Samples(a).first(3*hop),true),2);
}

void limits(const char* path) {

  require(RuntimeOptions{}.policy==RoutingPolicy::MinimizeCPU,"default VoiceRuntime policy");
  for(int i=0;i<6;++i) {
    HushOptions cfg;
    if(i==0)cfg.max_cpu_workers=0;
    if(i==1)cfg.max_streams=0;
    if(i==2)cfg.max_batch_size=129;
    if(i==3)cfg.deadline=10ms;
    if(i==4)cfg.deadline_guard=20ms;
    if(i==5)cfg.max_batch_wait=11ms;
    bool rejected=false;
    try{HushRuntime invalid(path,cfg);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"unsafe Hush option accepted");
  }
  HushOptions cfg;
  cfg.deadline=17ms;
  cfg.allow_gpu=false;
  HushRuntime runtime(path,cfg);
  auto s=runtime.openStream();
  auto start=Clock::now();
  s->reset(start);
  PCM frame{};
  submit(*s,0,frame);
  seal(*s);
  require(s->wait(5s),"deadline test failed to drain");
  Packet packet;
  require(s->read(start+17ms,packet)==Read::Ready && packet.deadline==start+17ms,
          "runtime deadline not inherited");
}

void recover(const char* path, const HushModel& model, const Audio& audio) {
  using Probe=runtime::voiceflow::detail::HushRuntimeProbe;
  HushRuntime rt(path);
  if(!rt.metrics().gpu_available) return; // no device on this host
  auto opt=config(400);
  auto stream=rt.openStream(opt);
  rt.set_host_load({.cpu_busy=true});
  auto feed=[&](std::size_t i){
    submit(*stream,opt.first_sample+i*hop,Samples(audio).subspan(i*hop,hop));
    require(stream->wait(2s),"failed to finish scheduled hop");
  };
  feed(0);
  require(Probe::first_step(*stream).path==ComputePath::Metal,"expected qualified GPU");
  Probe::fail_next_gpu(rt);
  feed(1);
  require(rt.metrics().gpu_takeovers==1 && rt.metrics().gpu_failures==1,
          "failure did not trigger exactly one takeover");
  feed(2);
  auto until=Clock::now()+2s;
  while(!rt.metrics().gpu_available && Clock::now()<until)std::this_thread::sleep_for(2ms);
  require(rt.metrics().gpu_recoveries==1,"requalification did not complete");
  auto resumed=rt.metrics().gpu_steps;
  feed(3);
  require(rt.metrics().gpu_steps==resumed+1,"batch failed to resume on GPU");
  rt.set_host_load({.gpu_busy=true});
  feed(4);
  require(rt.metrics().gpu_steps==resumed+1,"GPU busy hint ignored");
  seal(*stream);
  verify(*stream,opt,golden(model,Samples(audio).first(hop*5),true),1);
}
void overdue(const char* path,const Audio& audio) {
  HushOptions cfg;
  cfg.allow_gpu=false;
  HushRuntime rt(path,cfg);
  for(auto action:{LateAction::Silence,LateAction::AlignedInput}){
    StreamOptions opt;
    opt.first_release=Clock::now()-5s;
    opt.late=action;
    opt.capacity=4;
    auto s=rt.openStream(opt);
    submit(*s,0,Samples(audio).first(4*hop));
    require(send([&]{return s->push({4*hop,Samples(audio).first(1)});})==Push::Full,
            "delivery window exceeded");
    Packet packet;
    require(s->wait(5s),"late work did not drain");
    for(size_t i=0;i<5;++i){
      if(i==1){
        submit(*s,4*hop,Samples(audio).subspan(4*hop,1));
        seal(*s);
        require(s->wait(5s),"late tail did not drain");
      }
      auto valid=i==4?1u:hop;
      require(s->read(Clock::now(),packet)==Read::Ready && packet.key.sample==i*hop &&
              packet.valid==valid,"gap in late delivery");
      bool raw=action==LateAction::AlignedInput;
      require(packet.delivery.outcome==(raw?Outcome::Fallback:Outcome::Missing),"wrong late policy");
      for(size_t k=0;k<valid;++k)
        require(packet.delivery.samples[k]==(raw?audio[i*hop+k]:0.f),"incorrect late PCM");
    }
    require(s->read(Clock::now(),packet)==Read::End,"late output replayed");
  }
}
} // namespace

int main(int argc,char** argv) {
  try {
    require(argc==4,"usage: hush_runtime_tests MODEL A.wav B.wav");
    const auto model=HushModel::load(argv[1]);
    const auto a=source(argv[2]),b=source(argv[3]);
    concurrent(argv[1],model,a,b);
    reset_and_tail(argv[1],model,a,b);
    limits(argv[1]);
    recover(argv[1],model,a);
    overdue(argv[1],a);
    std::cout<<"PASS asynchronous Hush streams, isolation, reset, trim, saturation and recovery\n";
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
