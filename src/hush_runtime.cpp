#include "hush_runtime_probe.h"
#include "hush_gpu_planner.h"
#include <sys/sysctl.h>
#include <string_view>
#include <ctime>
#ifdef VOICEFLOW_COMPARE_GRAPH
#include "comparison_graph.h"
#endif
#include "runtime/hush_df_metal.h"
#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace runtime::voiceflow {
namespace {
using namespace std::chrono_literals;
using Sync = HushStreamSession;
using detail::Experiment;
using detail::GPUPlanner;
using Plan=HushGPUPlan;
bool calibrated_chip(){
  char name[128]{};
  size_t n=sizeof(name);
  return !sysctlbyname("machdep.cpu.brand_string",name,&n,nullptr,0) &&
         std::string_view(name)=="Apple M5 Pro";
}
double thread_us() {
  timespec ts{};
  if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)!=0) return 0;
  return ts.tv_sec*1e6+ts.tv_nsec*.001;
}
void update(double& estimate,double sample) {
  if(sample>0 && std::isfinite(sample))
    estimate+=.2*(std::clamp(sample,.5*estimate,2*estimate)-estimate);
}
double us(Time a, Time b) { return std::chrono::duration<double,std::micro>(b-a).count(); }

HushOptions validate(HushOptions o) {
  if (!o.max_cpu_workers || o.max_cpu_workers>128 || !o.max_streams || o.max_streams>4096 ||
      !o.max_batch_size || o.max_batch_size>128 || o.deadline<=hop_period ||
      o.deadline>40960ms || o.deadline_guard<0us || o.deadline_guard>=o.deadline-hop_period ||
      o.max_batch_wait<0us || o.max_batch_wait>hop_period)
    throw std::invalid_argument("invalid Hush runtime budget");
  return o;
}
Time start_at(Time t) { return t==Time{} ? Clock::now() : t; }
}

struct HushStream::State {
  struct Input { PCM pcm{}; Time queued{}; std::size_t valid=0; };
  struct Slot { Input input; std::optional<Result> result; };
  std::uint64_t id=0;
  StreamOptions options;
  std::mutex delivery;
  StreamMetrics stats{};
  std::vector<Slot> slots;
  std::vector<Result> trace;
  std::size_t head=0, count=0, next=0;
  bool sealed=false, blocked=false;
  Time flushed{};
  std::exception_ptr failure;

  // Only the assigned worker touches the session and its previous input.
  Sync model;
  // The static audio graph needs 32 gains + 640 coefficients and, on CPU,
  // two 161-bin complex spectra. Preallocate one small aligned arena for
  // the first hop, including a possible GPU takeover. Larger requests grow.
  static constexpr std::size_t scratch_bytes=8192;
  MemoryPool pool{scratch_bytes};
  SpeechGuard guard;
  Input previous{};
  RouteResult first_step{};
#ifdef VOICEFLOW_COMPARE_GRAPH
  ComparisonGraph::History external_state{};
#endif

  State(const HushPlan& m, const PlannedCPU& cpu, StreamOptions opts)
    :options(opts),slots(opts.capacity),trace(opts.observation_capacity?opts.observation_capacity:opts.capacity),
     model(m,cpu) {
    if(!model.uses_static_plan()) throw std::invalid_argument("Hush topology not supported");
    pool.allocate(scratch_bytes);
    pool.reset();
    stats.epoch=1;
  }
  std::size_t frames() const {
    return stats.submitted_samples/hop + (sealed && stats.submitted_samples%hop!=0);
  }
  std::size_t steps() const { return frames() + (sealed && stats.submitted_samples!=0); }
  bool eligible() const {
    return !blocked && !failure && !stats.processing.active && next<steps();
  }
  Time due(std::size_t i) const {
    return options.first_release+options.budget+hop_period*static_cast<std::int64_t>(i);
  }
  Time limit() const { return next ? due(next-1) : due(0)-hop_period; }
  Key key(std::size_t i) const { return {id,stats.epoch,options.first_sample+i*hop}; }
  Input front() const {
    if(next==frames()) return {{},flushed,0};
    return slots[next%slots.size()].input;
  }
  Time queued() const { return next==frames()?flushed:slots[next%slots.size()].input.queued; }
  void publish(Result& r) {
    if (!r.valid) return;
    std::lock_guard published(delivery);
    const auto index=next-1;
    r.key=key(index);
    r.ready=Clock::now();
    r.route.total_us=us(r.enqueued,r.ready);
    if(index<stats.delivered) ++stats.late_results;
    else slots[index%slots.size()].result=r;
    if(count==trace.size()){
      head=(head+1)%trace.size(); --count; ++stats.trace_dropped;
    }
    trace[(head+count++)%trace.size()]=r;
  }
};

struct HushRuntime::Impl {
  using State=HushStream::State;
  const HushOptions options;
#ifdef VOICEFLOW_COMPARE_GRAPH
  ComparisonGraph graph;
#endif
  HushModel model;
  std::unique_ptr<HushPlan> prepared;
  PlannedCPU cpu{nullptr,PlannedCPU::Transform::Fast};
  std::unique_ptr<HushDFMetal> metal;
  std::mutex mutex;
  std::condition_variable wake,idle;
  std::vector<State*> streams;
  std::uint64_t sequence=0;
  std::vector<std::thread> workers;
  HostLoad load{};
  HushMetrics metrics{};
  bool stop=false, reserved=false, held=false;
  unsigned residency_level=0;
  bool repair=false, inject=false;
  bool repair_tensor=false, inject_tensor=false, shader_control=false;
  GPUPlanner planner;
  const bool profiled;
  std::condition_variable service;
  std::thread maintenance;
  std::uint64_t batch_id=0;
  Experiment experiment=Experiment::Unified;
  // Per-width service estimates include pre-processing, transfers and synthesis.
  std::array<double,129> cpu_us{}, gpu_us{},cpu_cost{},gpu_cost{};

  Impl(const std::filesystem::path& path,HushOptions o)
      :options(validate(o)),model(HushModel::load(path.string())),
       profiled(options.allow_gpu && options.max_batch_size>=GPUPlanner::minimum_width && calibrated_chip()) {
    prepared=HushPlan::compile(model);
    if(!prepared)throw std::invalid_argument("unsupported Hush checkpoint");
    for(std::size_t n=1;n<=128;++n){
      cpu_us[n]=250.*n;
      gpu_us[n]=450.+60.*n;
      cpu_cost[n]=240.*n; gpu_cost[n]=125.+20.*n;
    }
    if(options.allow_gpu){
      try {
        metal=std::make_unique<HushDFMetal>(model,options.max_batch_size);
        metal->enable_full();
        qualify(*metal);
        metrics.gpu_available=true;
        metrics.gpu_status="Metal FP32, five GRUs";
        if(calibrated_chip()){
          try{
            metal->enable_residency(4,options.max_streams);
            qualify(*metal);
            residency_level=4;
            metrics.gpu_status="Metal FP32, resident Hush";
          } catch(const std::exception& e){
            // Preserve the qualified five-GRU path on unsupported shaders.
            metrics.gpu_status=std::string("Metal FP32, five GRUs; residency disabled: ")+e.what();
            if(!metal->healthy()){
              metal=std::make_unique<HushDFMetal>(model,options.max_batch_size);
              metal->enable_full();
              qualify(*metal);
            }else metal->enable_residency(0);
          }
        }
      } catch(const std::exception& e) {
        metal.reset(); metrics.gpu_available=false; metrics.gpu_status=e.what(); ++metrics.gpu_failures;
      }
    } else metrics.gpu_status="disabled by host";
    if(metal && profiled) {
      try {
        qualify_tensor(*metal);
        metrics.tensor_available=true;
        metrics.tensor_status="Metal 4 FP32 qualified";
      } catch(const std::exception& e) {
        metrics.tensor_status=e.what();
        if(!metal->healthy()){
          ++metrics.gpu_failures;metrics.gpu_available=false;repair=true;
        }
      }
    } else metrics.tensor_status="no applicable batch profile";
    try {
      if(metal)maintenance=std::thread([this]{recover();});
      for(std::size_t i=0;i<options.max_cpu_workers;++i)
        workers.emplace_back([this,i]{run(i);});
    } catch(...) { shutdown(); throw; }
  }
  ~Impl(){shutdown();}
  void shutdown(){
    {std::lock_guard lock(mutex);stop=true;}
    wake.notify_all();service.notify_all();idle.notify_all();
    for(auto& t:workers)t.join();
    if(maintenance.joinable())maintenance.join();
  }
  // This control thread never touches a live session. Failed qualification
  // leaves all requests on CPU, with bounded backoff between retry attempts.
  void recover(){
    std::unique_lock lock(mutex);
    while(!stop){
      service.wait(lock,[&]{return stop||repair||repair_tensor;});
      for(auto delay=40ms;(repair||repair_tensor)&&!stop;delay=std::min(delay*2,5000ms)){
        if(service.wait_for(lock,delay,[&]{return stop;}))return;
        lock.unlock();
        std::unique_ptr<HushDFMetal> candidate;
        bool tensor_ready=false;
        try {
          candidate=std::make_unique<HushDFMetal>(model,options.max_batch_size);
          candidate->enable_full();
          if(residency_level)candidate->enable_residency(residency_level,options.max_streams);
          qualify(*candidate);
          if(profiled){
            try {qualify_tensor(*candidate);tensor_ready=true;}
            catch(const std::exception&){if(!candidate->healthy())candidate.reset();}
          }
        }catch(...){candidate.reset();}
        lock.lock();
        if(stop)return;
        if(!candidate || (!repair&&!tensor_ready))continue;
        // Shader is allowed to work during tensor requalification. Never
        // replace shared weights/buffers while the data plane still owns them.
        idle.wait(lock,[&]{return stop||!reserved;});
        if(stop)return;
        candidate->inherit_history(*metal);
        metal.swap(candidate);
        if(repair)++metrics.gpu_recoveries;
        if(repair_tensor&&tensor_ready)++metrics.tensor_recoveries;
        metrics.gpu_available=true;
        metrics.gpu_status=residency_level?"Metal FP32, resident Hush":"Metal FP32, five GRUs";
        metrics.tensor_available=tensor_ready&&!shader_control;
        if(profiled)metrics.tensor_status=tensor_ready?"Metal 4 FP32 qualified":"TensorOps unavailable";
        repair=false;
        if(tensor_ready)repair_tensor=false;
        lock.unlock();
        candidate.reset();
        wake.notify_all();
        lock.lock();
      }
    }
  }

  // Control path only. Compare a sequence of independent, distinguishable
  // lanes against Shader before admitting a tensor plan to the scheduler.
  void qualify_tensor(HushDFMetal& d){
    d.enable_tensor();
    for(const auto& entry:detail::profiles){
      auto n=entry.width;
      if(n>d.capacity())break;
      std::vector<float> reference(n*2048);
      std::vector<float> input(n*128),a(n*512),b(n*768);
      auto compare=[&](Plan p){
        std::copy(input.begin(),input.end(),d.encoded());
        std::copy(a.begin(),a.end(),d.extra_previous());
        std::copy(b.begin(),b.end(),d.previous());
        d.submit_full(n,p);d.wait();
        const auto* c=d.extra_next();const auto* h=d.next();
        std::size_t offset=0;
        auto check=[&](const float* values,std::size_t length){
          for(std::size_t k=0;k<length;++k,++offset){
            if(p==Plan::Shader)reference[offset]=values[k];
            if(!(std::abs(reference[offset]-values[k])<=2e-4f))
              throw std::runtime_error("TensorOps qualification error");
          }
        };
        check(c,n*512);check(h,n*768);check(d.erb_projection(),n*128);check(d.projection(),n*640);
      };
      for(int t=0;t<2;++t){
        for(std::size_t k=0;k<input.size();++k)
          input[k]=float((k*17+t*37)%251)/251.f;
        compare(Plan::Shader);
        compare(entry.candidate);
        std::copy_n(d.extra_next(),a.size(),a.begin());
        std::copy_n(d.next(),b.size(),b.begin());
      }
    }
  }
  void qualify(HushDFMetal& device){
    PlannedCPU reference;
    Sync golden(model,reference), candidate(model,cpu);
    MemoryPool p,q;
    std::vector<AudioFrame> out;
    for(int i=0;i<6;++i){
      std::vector<float> samples(hop);
      for(std::size_t j=0;j<hop;++j) samples[j]=.2f*std::sin(.067f*(j+i*hop));
      const auto in=AudioFrame::mono_16k(std::move(samples));
      Sync::Lane lane{&candidate,&in,&p};
      p.reset(); q.reset();
      if(!Sync::process_synchronized({&lane,1},device,out,Sync::BatchPolicy::MetalAllGRU))
        throw std::runtime_error("Metal qualification failed");
      const auto ref=golden.process_audio(in,"feat_erb","feat_spec","m",reference,q);
      for(std::size_t j=0;j<hop;++j) {
        const double diff=std::abs(double(ref.samples()[j])-out[0].samples()[j]);
        if(!(diff<=5e-5)) throw std::runtime_error("Metal PCM outside tolerance");
      }
    }
  }

  struct Choice { bool gpu; const char* reason; };
  Choice choose(std::size_t n,double left,GPUPlanner::Prediction prediction) const {
    if(!metrics.gpu_available)return {false,repair?"quarantined":"cpu_only"};
    if(load.gpu_busy)return {false,"host_gpu_busy"};
    if(reserved)return {false,"gpu_in_flight"};
    const double gpu=prediction.us,host=cpu_us[n]*(load.cpu_busy?1.5:1.);
    if(std::max(gpu,host)>left) return {gpu<host,"deadline"};
    if(load.cpu_busy)return {true,"host_cpu_busy"};
    // All alternatives below Unified are accessible only to internal
    // benchmarks. Their choices never participate in the production score.
    switch(experiment){
      case Experiment::Unified: return {prediction.cpu<cpu_cost[n],"cpu_cost"};
      case Experiment::LowCPU: return {true,"baseline"};
      case Experiment::LowLatency: return {gpu<host,"baseline"};
      case Experiment::LowPower: return {n>=8,"baseline"};
      case Experiment::HighThroughput: return {n>=2 || gpu<host,"baseline"};
      case Experiment::Adaptive: return {n>=4 || gpu<host,"baseline"};
    }
    return {false,"cpu_only"};
  }

  struct Job {
    State* s;
    State::Input in;
    std::size_t depth;
    Result out{};
  };
  // Never assign a second step of a stream until its previous step commits.
  void run(std::size_t worker) {
    std::vector<State*> candidates;
    std::vector<State*> live;
    std::vector<Job> jobs;
    std::vector<AudioFrame> inputs,outputs;
    std::vector<Sync::Lane> lanes;
    candidates.reserve(options.max_streams);
    const auto capacity=options.max_batch_size;
    live.reserve(options.max_streams);
    jobs.reserve(capacity); inputs.reserve(capacity); lanes.reserve(capacity);
    for(;;){
      std::unique_lock lock(mutex);
      if(stop)return;
      if(held){wake.wait(lock,[&]{return stop||!held;});continue;}
      const auto decision_start=Clock::now();
      candidates.clear();
      for(auto* s:streams)if(s->eligible())candidates.push_back(s);
      if(candidates.empty()){wake.wait(lock);continue;}
      const auto cap=load.memory_busy?std::min<std::size_t>(capacity,4):capacity;
      auto n=std::min(cap,candidates.size());
      const auto earlier=[](const State* a,const State* b){
        if(a->limit()!=b->limit())return a->limit()<b->limit();
        return a->id<b->id;
      };
      std::partial_sort(candidates.begin(),candidates.begin()+n,candidates.end(),earlier);
      const auto now=Clock::now();
      auto* first=candidates.front();
      const auto deadline=first->limit()-options.deadline_guard;
      const double left=us(now,deadline);
      const bool available=metrics.gpu_available&&!reserved&&!load.gpu_busy;
      // Never increase the host's wait or the number of rows for TensorOps.
      const bool can_tensor=available && metrics.tensor_available &&
                            !load.memory_busy && experiment==Experiment::Unified;
      auto estimate=[&](std::size_t width){
        return planner.predict(width,left,can_tensor,gpu_us[width],gpu_cost[width]);
      };
      auto fastest=[&](std::size_t width){
        double cost=cpu_us[width]*(load.cpu_busy?1.5:1.);
        return available?std::min(cost,estimate(width).us):cost;
      };
      // Shrink a batch before allowing later arrivals to delay an urgent hop.
      const auto original=n;
      bool external=false;
#ifdef VOICEFLOW_COMPARE_GRAPH
      external=graph.callback!=nullptr;
#endif
      // The deadline of an unsalvageable hop must not collapse a whole
      // queue into sequential CPU calls. Keep EDF order and advance exactly
      // one step per stream, without extending any playout deadline.
      const bool catchup=!external && fastest(1)>left;
      if(catchup && available){
        // A backlog can occupy every slot before a newly active stream
        // even reaches the EDF prefix. If the entire prefix is already late,
        // share at most half the rows with still deliverable heads. Keep the
        // oldest half advancing so neither set can starve the other.
        if(n>1 && candidates.size()>n && candidates[n-1]->limit()<=now){
          live.clear();
          const auto finish=now+options.deadline_guard+
            std::chrono::microseconds(static_cast<long long>(std::ceil(fastest(n))));
          for(auto it=candidates.begin()+n;it!=candidates.end();++it)
            if((*it)->limit()>=finish)live.push_back(*it);
          const auto count=std::min(n/2,live.size());
          if(count){
            std::partial_sort(live.begin(),live.begin()+count,live.end(),earlier);
            std::copy_n(live.begin(),count,candidates.begin()+n-count);
          }
        }
        // Preserve the largest ready GPU batch when everyone is late. In a
        // mixed batch, protect the first deadline that a prefix can meet.
        for(std::size_t i=1;i<n;++i){
          const double budget=us(now,candidates[i]->limit()-options.deadline_guard);
          if(budget<=0 || fastest(i+1)>budget)continue;
          while(n>i+1 && fastest(n)>budget)--n;
          break;
        }
      }else if(!external){
        // An available single lane can still make the deadline. With the
        // GPU unavailable, short CPU jobs also let us recheck its availability.
        while(n>1 && fastest(n)>left)--n;
      }
      const auto prediction=estimate(n);
      const auto plan=prediction.plan;
      const auto choice=choose(n,left,prediction);
      const bool gpu=choice.gpu;
      const bool merge=!catchup && experiment!=Experiment::LowLatency && (available||external) &&
                       !load.memory_busy && n==original && streams.size()>1;
      if(merge && n<std::min(cap,streams.size())){
        bool backlog=false;
        auto until=first->queued()+options.max_batch_wait;
        for(std::size_t i=0;i<n;++i) {
          const auto* s=candidates[i];
          backlog|=s->steps()-s->next>1 || s->sealed;
          until=std::min(until,s->queued()+options.max_batch_wait);
        }
        // Cap proactive waiting by the next batch's forecast and the earliest
        // output deadline. A wakeup never restarts the oldest request's timer.
        // Use the faster existing route as the bound. A slow CPU alternate
        // must not split a batch that fits on Shader. TensorOps never adds
        // waiting time or changes the coalescing budget.
        const auto reserve=std::chrono::microseconds(static_cast<long long>(
            std::ceil(std::min(cpu_us[n+1],gpu_us[n+1]))));
        const auto latest=std::min(until,deadline-reserve);
        if(!backlog && now<latest){wake.wait_until(lock,latest);continue;}
      }
      if(n<original || left<=std::max(cpu_us[n],prediction.us))++metrics.deadline_dispatches;
      const auto batch=++batch_id;
      const ServiceCost forecast{cpu_us[n],prediction.us,cpu_cost[n],prediction.cpu,available};
      jobs.clear();
      for(std::size_t i=0;i<n;++i){
        auto* s=candidates[i];
        s->stats.processing.active=true;
        jobs.push_back({s,s->front(),s->steps()-s->next});
      }
      if(gpu){
        reserved=true;
        if(inject){metal->fail_completion_=true;inject=false;}
        else if(inject_tensor&&plan!=Plan::Shader){
          metal->fail_tensor_completion_=true;inject_tensor=false;
        }
      }
      lock.unlock();

      auto begin=Clock::now();
      const double thread_begin=thread_us();
      std::exception_ptr failure;
      bool used=false;
      try {
        inputs.clear(); outputs.clear(); lanes.clear();
        for(auto& j:jobs){
          j.s->pool.reset();
          inputs.push_back(AudioFrame::mono_16k({j.in.pcm.begin(),j.in.pcm.end()}));
          lanes.push_back({&j.s->model,&inputs.back(),&j.s->pool});
        }
#ifdef VOICEFLOW_COMPARE_GRAPH
        if(external) graph.run(jobs,lanes,outputs);
        else
#endif
        if(gpu)used=Sync::process_synchronized(lanes,*metal,outputs,Sync::BatchPolicy::MetalAllGRU,plan);
        else for(auto& l:lanes)
          outputs.push_back(l.session->process_audio(*l.input,"feat_erb","feat_spec","m",cpu,*l.pool));
        for(std::size_t i=0;i<n;++i){
          auto& j=jobs[i];
          auto& s=*j.s;
          auto& r=j.out;
          r.enqueued=s.previous.queued; r.started=begin;
          r.depth=j.depth; r.pool_bytes=s.pool.peak_bytes(); r.valid=s.previous.valid;
          if(r.valid){
            std::copy_n(outputs[i].samples().begin(),hop,r.samples.begin());
            if(options.protect)s.guard.apply(s.previous.pcm,r.samples);
            std::fill(r.samples.begin()+r.valid,r.samples.end(),0.f);
            for(float v:r.samples)if(!std::isfinite(v))throw std::runtime_error("invalid Hush result");
          }
          s.previous=j.in;
        }
      } catch(...) {failure=std::current_exception();}
      const double cpu_elapsed=thread_us()-thread_begin;
      const double elapsed=us(begin,Clock::now());
      lock.lock();
      const auto actual=used?metal->last_plan():Plan::Shader;
      const auto gpu_time=used?metal->gpu_us():0.;
      if(gpu){
        reserved=false;
        if(!used || failure){
          metrics.tensor_available=false;
          if(!failure && plan!=Plan::Shader && metal->healthy()){
            repair_tensor=true;
            ++metrics.tensor_failures;
            metrics.tensor_status="TensorOps isolated, Shader available";
          }else{
            metrics.gpu_available=false;++metrics.gpu_failures;
            metrics.gpu_status="Metal quarantined";
            metrics.tensor_status="Metal quarantined";
            repair=true;
          }
          service.notify_one();
          if(!failure)metrics.gpu_takeovers+=n;
        }
      }
      if(!failure){
        if(catchup){
          ++metrics.catchup_batches;
          metrics.catchup_steps+=n;
          metrics.catchup_gpu_batches+=used;
        }
        if(used){
          ++metrics.residency_batches[metal->residency()];
          ++metrics.gpu_batches;metrics.gpu_steps+=n;
          switch(actual){
            case Plan::TensorFull: ++metrics.tensor_full_batches;break;
            case Plan::TensorGRU: ++metrics.tensor_gru_batches;break;
            case Plan::Shader: ++metrics.shader_batches;break;
          }
          if(thread_begin>0)planner.observe(n,actual,elapsed,cpu_elapsed);
        }
        else {++metrics.cpu_batches;metrics.cpu_steps+=n;}
        metrics.max_batch=std::max(metrics.max_batch,n);
        if(gpu==used && actual==Plan::Shader){
          update((used?gpu_us:cpu_us)[n],elapsed);
          if(thread_begin>0)update((used?gpu_cost:cpu_cost)[n],cpu_elapsed);
        }
      }
      for(auto& j:jobs){
        auto& s=*j.s;
        if(failure)s.failure=failure;
        else{
          auto& r=j.out;
          r.route.path=used?ComputePath::Metal:ComputePath::CPU;
          r.route.gpu_plan=used?detail::plan_name(actual):"none";
          r.route.gpu_us=gpu_time;
          r.route.worker=worker;
          r.route.wait_us=us(j.in.queued,begin);
          r.route.execution_us=elapsed;
          r.route.remaining_us=us(begin,s.limit());
          r.route.service_us=forecast;
          r.route.batch_size=n;
          r.route.batch_id=batch;
          r.route.decision_us=us(decision_start,begin);
          r.route.reason=gpu&&!used?"gpu_takeover":choice.reason;
          if(!s.next)s.first_step=r.route;
          s.stats.processing.workspace_peak=std::max(s.stats.processing.workspace_peak,r.pool_bytes);
          s.publish(r);
          ++s.next;
        }
        s.stats.processing.active=false;
      }
      lock.unlock();idle.notify_all();wake.notify_one();
    }
  }
};

HushRuntime::HushRuntime(const std::filesystem::path& path,HushOptions o)
    :impl_(std::make_shared<Impl>(path,o)){}
std::unique_ptr<HushStream> HushRuntime::openStream() const {
  StreamOptions opts;opts.budget=impl_->options.deadline;
  opts.capacity=std::max(opts.capacity,std::size_t((opts.budget.count()+9)/10));
  return openStream(opts);
}
std::unique_ptr<HushStream> HushRuntime::openStream(StreamOptions opts) const {
  return std::unique_ptr<HushStream>(new HushStream(impl_,opts));
}
void HushRuntime::set_host_load(HostLoad load){
  {std::lock_guard lock(impl_->mutex);impl_->load=load;}
  impl_->wake.notify_all();
}
HushMetrics HushRuntime::metrics()const{
  std::lock_guard lock(impl_->mutex);
  auto m=impl_->metrics;m.streams=impl_->streams.size();return m;
}
HushStream::HushStream(std::shared_ptr<HushRuntime::Impl> owner,StreamOptions opts)
    :owner_(std::move(owner)){
  if(opts.capacity<2 || opts.capacity>4096 || opts.observation_capacity>4096 ||
     opts.budget<=hop_period || opts.budget>hop_period*int(opts.capacity) ||
     opts.budget-hop_period<=owner_->options.deadline_guard || opts.fast_catch_up)
    throw std::invalid_argument("invalid Hush stream budget, capacity or pruning");
  state_=std::make_unique<State>(*owner_->prepared,owner_->cpu,opts);
  std::lock_guard lock(owner_->mutex);
  if(owner_->streams.size()>=owner_->options.max_streams) throw std::length_error("Hush stream limit");
  state_->options.first_release=start_at(opts.first_release);
  state_->id=++owner_->sequence;
  owner_->streams.push_back(state_.get());
}
HushStream::~HushStream(){
  std::unique_lock lock(owner_->mutex);
  state_->blocked=true;
  owner_->idle.wait(lock,[&]{return !state_->stats.processing.active;});
  std::erase(owner_->streams,state_.get());
  lock.unlock(); owner_->wake.notify_all();
}
std::uint64_t HushStream::id()const{return state_->id;}
Push HushStream::push(AudioBlock block){
  if(block.format.channels!=1 || block.format.sample_rate!=16000 || block.samples.empty())
    throw std::invalid_argument("expected 16 kHz mono float PCM");
  std::unique_lock lock(owner_->mutex,std::try_to_lock);
  if(!lock)return Push::Busy;
  auto& s=*state_;
  if(s.failure)std::rethrow_exception(s.failure);
  if(s.sealed)return Push::Closed;
  auto& m=s.stats;
  if(block.start_sample!=s.options.first_sample+m.submitted_samples ||
     block.samples.size()>std::numeric_limits<std::uint64_t>::max()-block.start_sample)
    return Push::OutOfOrder;
  auto held=m.submitted_samples-std::min(s.next,m.delivered)*hop;
  if(block.samples.size()>s.slots.size()*hop-held){
    ++m.window_full;
    owner_->metrics.rejected_steps+=block.samples.size()/hop+(block.samples.size()%hop!=0);
    return Push::Full;
  }
  for(float v:block.samples)if(!std::isfinite(v))throw std::invalid_argument("non-finite PCM");
  const auto now=Clock::now();
  while(!block.samples.empty()){
    auto& slot=s.slots[(m.submitted_samples/hop)%s.slots.size()];
    auto offset=m.submitted_samples%hop;
    if(!offset)slot={};
    auto take=std::min(hop-offset,block.samples.size());
    std::copy_n(block.samples.begin(),take,slot.input.pcm.begin()+offset);
    slot.input.valid=offset+take;
    slot.input.queued=now;
    m.submitted_samples+=take;
    block.samples=block.samples.subspan(take);
  }
  m.processing.high_water=std::max(m.processing.high_water,s.steps()-s.next);
  lock.unlock();owner_->wake.notify_one();
  return Push::Accepted;
}
Push HushStream::finish(){
  std::lock_guard lock(owner_->mutex);
  auto& s=*state_;
  if(s.failure)std::rethrow_exception(s.failure);
  if(s.sealed)return Push::Closed;
  s.sealed=true;s.flushed=Clock::now();owner_->wake.notify_all();return Push::Accepted;
}
Read HushStream::read(Time now,Packet& packet){
  std::unique_lock lock(state_->delivery,std::try_to_lock);
  if(!lock)return Read::Pending;
  auto& s=*state_;
  auto& m=s.stats;
  if(m.delivered>=s.frames())return s.sealed?Read::End:Read::Pending;
  auto deadline=s.due(m.delivered);
  if(now<deadline)return Read::Pending;
  auto& slot=s.slots[m.delivered%s.slots.size()];
  auto key=s.key(m.delivered);
  auto* raw=s.options.late==LateAction::AlignedInput?&slot.input.pcm:nullptr;
  packet={key,slot.input.valid,deadline,deliver(key,deadline,slot.result?&*slot.result:nullptr,raw)};
  if(slot.result && slot.result->ready>deadline)++m.late_results;
  switch(packet.delivery.outcome){
    case Outcome::Enhanced: ++m.enhanced;break;
    case Outcome::Fallback: ++m.fallback;break;
    case Outcome::Missing: ++m.missing;break;
  }
  ++m.delivered;
  return Read::Ready;
}
bool HushStream::poll_trace(Result& result){
  std::unique_lock lock(state_->delivery,std::try_to_lock);
  auto& s=*state_;
  if(!lock||!s.count)return false;
  result=s.trace[s.head];s.head=(s.head+1)%s.trace.size();--s.count;return true;
}
bool HushStream::wait(std::chrono::milliseconds timeout){
  std::unique_lock lock(owner_->mutex);
  auto& s=*state_;
  bool done=owner_->idle.wait_for(lock,timeout,[&]{return s.failure||s.steps()==s.next;});
  if(s.failure)std::rethrow_exception(s.failure);
  return done;
}
void HushStream::reset(Time release,std::uint64_t sample){
  std::unique_lock lock(owner_->mutex);
  auto& s=*state_;
  s.blocked=true;
  owner_->idle.wait(lock,[&]{return !s.stats.processing.active;});
  auto epoch=s.stats.epoch+1;
  s.model.reset();s.guard.reset();s.previous={};s.first_step={};
#ifdef VOICEFLOW_COMPARE_GRAPH
  s.external_state={};
#endif
  std::fill(s.slots.begin(),s.slots.end(),State::Slot{});
  std::fill(s.trace.begin(),s.trace.end(),Result{});
  s.options.first_release=start_at(release);s.options.first_sample=sample;
  s.next=s.count=s.head=0;s.sealed=false;s.failure=nullptr;s.stats={};s.stats.epoch=epoch;
  s.blocked=false;
  lock.unlock();owner_->wake.notify_all();
}
StreamMetrics HushStream::metrics()const{
  std::lock_guard lock(owner_->mutex);
  std::lock_guard published(state_->delivery);
  auto result=state_->stats;
  result.processing.queued=state_->steps()-state_->next;
  return result;
}
void detail::HushRuntimeProbe::hold(HushRuntime& engine,bool held){
  auto& owner=*engine.impl_;
  {std::lock_guard lock(owner.mutex);owner.held=held;}
  owner.wake.notify_all();
}
void detail::HushRuntimeProbe::baseline(HushRuntime& engine,Experiment mode) {
  auto& owner=*engine.impl_;
  std::lock_guard lock(owner.mutex);
  if(owner.sequence)throw std::logic_error("baseline must be chosen before opening streams");
  owner.experiment=mode;
}
void detail::HushRuntimeProbe::residency(HushRuntime& engine,unsigned level){
  auto& owner=*engine.impl_;
  std::lock_guard lock(owner.mutex);
  if(owner.sequence||owner.repair||owner.repair_tensor||!owner.metal)
    throw std::logic_error("residency requires healthy Metal before opening streams");
  owner.metal->enable_residency(level,owner.options.max_streams);
  owner.residency_level=level;
}
void detail::HushRuntimeProbe::shader_only(HushRuntime& engine){
  auto& owner=*engine.impl_;
  std::lock_guard lock(owner.mutex);
  if(owner.sequence)throw std::logic_error("configure before opening streams");
  owner.shader_control=true;
  owner.metrics.tensor_available=false;
  owner.metrics.tensor_status="Shader-only benchmark";
}
void detail::HushRuntimeProbe::fail_next_tensor(HushRuntime& engine){
  auto& owner=*engine.impl_;
  std::lock_guard lock(owner.mutex);
  if(!owner.metrics.tensor_available)throw std::logic_error("no qualified TensorOps plan");
  owner.inject_tensor=true;
}
void detail::HushRuntimeProbe::fail_next_gpu(HushRuntime& engine) {
  auto& owner=*engine.impl_;
  std::lock_guard lock(owner.mutex);
  if(!owner.metrics.gpu_available)throw std::logic_error("no qualified GPU");
  owner.inject=true;
}
RouteResult detail::HushRuntimeProbe::first_step(const HushStream& stream) {
  std::lock_guard lock(stream.owner_->mutex);
  return stream.state_->first_step;
}
} // namespace runtime::voiceflow
