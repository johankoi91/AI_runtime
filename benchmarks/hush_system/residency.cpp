// Real-time paired runs of the production HushRuntime. One JSON record per run.
// All levels see identical PCM, sample indices, planned arrivals and deadlines.
#include "hush_runtime_probe.h"
#ifdef VOICEFLOW_COMPARE_GRAPH
#include "comparison_graph.h"
#include "runtime/voiceflow_hush.h"
#include "runtime/hush_plan.h"
#include <dlfcn.h>
#endif

#include <mach/mach_time.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

extern char** environ;
namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Probe = runtime::voiceflow::detail::HushRuntimeProbe;
using Audio = std::vector<float>;
constexpr auto budget = 30ms;
constexpr int delay = budget / hop_period;
constexpr unsigned competitors = 8;
constexpr unsigned production = 5; // leave the release policy untouched

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
unsigned number(std::string_view text, unsigned low, unsigned high) {
  unsigned n = 0;
  const auto end = text.data() + text.size();
  auto r = std::from_chars(text.data(), end, n);
  require(r.ec == std::errc{} && r.ptr == end && n >= low && n <= high, "invalid number");
  return n;
}
double ms(Time a, Time b) {
  return std::chrono::duration<double, std::milli>(b-a).count();
}
double cpu_ms() {
  rusage u{};
  require(getrusage(RUSAGE_SELF, &u) == 0, "getrusage");
  return 1000. * (u.ru_utime.tv_sec + u.ru_stime.tv_sec) +
         .001 * (u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}
double p99(std::vector<double>& v) {
  auto it = v.begin() + (v.size()*99+99)/100 - 1;
  std::nth_element(v.begin(), it, v.end());
  return *it;
}
struct Pacer {
  mach_timebase_info_data_t base{};
  Pacer() { require(mach_timebase_info(&base)==KERN_SUCCESS && base.numer, "Mach timer"); }
  void until(Time when) const {
    for (;;) {
      auto tick = mach_absolute_time();
      auto now = Clock::now();
      if (now >= when) return;
      auto ns = std::chrono::ceil<std::chrono::nanoseconds>(when-now).count();
      auto status = mach_wait_until(tick+(ns*base.denom+base.numer-1)/base.numer);
      require(status==KERN_SUCCESS || status==KERN_ABORTED, "mach_wait_until");
    }
  }
};

// Run load in a distinct process so process CPU time still measures only Hush
// and the audio driver. Bound its lifetime by observing the parent PID too.
int compete(pid_t parent) {
  std::atomic<uint64_t> sink{0};
  std::vector<std::thread> workers;
  for (unsigned j = 0; j < competitors; ++j) workers.emplace_back([&,j] {
    uint64_t x = j + 1;
    while (getppid() == parent) {
      for (int k = 0; k < 100000; ++k) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
      }
      sink.fetch_xor(x, std::memory_order_relaxed);
    }
  });
  for (auto& t : workers) t.join();
  return 0;
}
struct Load {
  pid_t child = -1;
  explicit Load(char* exe, bool enabled) {
    if (!enabled) return;
    auto pid = std::to_string(getpid());
    char arg[] = "--competitor";
    char* args[] = {exe, arg, pid.data(), nullptr};
    require(posix_spawnp(&child, exe, nullptr, nullptr, args, environ) == 0, "spawn competitor");
    std::this_thread::sleep_for(150ms);
  }
  void check() {
    if (child < 0) return;
    if (waitpid(child, nullptr, WNOHANG) == child) {
      child = -1;
      throw std::runtime_error("competitor stopped");
    }
  }
  ~Load() {
    if (child < 0) return;
    kill(child, SIGTERM);
    while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
  }
};

double energy(const Audio& a) {
  require(!a.empty(), "empty input");
  auto e = std::inner_product(a.begin(),a.end(),a.begin(),0.) / a.size();
  require(e > 0, "silent input");
  return e;
}
struct Mix {
  Audio input, control;
};
std::vector<Mix> fixture(const Audio& a, const Audio& b, size_t count, int ticks) {
  std::vector<Mix> out(count);
  const double ratio = std::sqrt(energy(a) / energy(b));
  for (size_t j = 0; j < count; ++j) {
    const auto& x = j%2 ? b : a;
    const auto& y = j%2 ? a : b;
    const double gain = (j%2 ? 1./ratio : ratio) * std::pow(10., -18./20.);
    auto& pcm = out[j].input;
    pcm.resize(ticks*hop);
    for (size_t i = 0; i < pcm.size(); ++i)
      pcm[i] = float(.72*(x[(i+j*7013)%x.size()] + gain*y[(i+j*3931)%y.size()]));
  }
  return out;
}

struct Lane {
  std::unique_ptr<HushStream> stream;
  Time origin;
  uint64_t epoch;
  std::vector<Delivery> deliveries;
};
struct Batch {
  size_t width = 0, rows = 0;
  double gpu_us = 0, execution_us = 0;
};
struct Trial {
  uint64_t retries = 0, enhanced = 0, fallback = 0, missing = 0;
  double max_delta = 0, worst_p99 = 0, gpu_us = 0, execution_us = 0;
  std::vector<double> ready, reads, pushed;
  std::vector<Batch> batches;
  void observe(const RouteResult& r, uint64_t& last) {
    require(r.batch_id > last && r.batch_id < batches.size(), "batch ordering");
    last = r.batch_id;
    auto& b = batches[last];
    if (!b.rows) {
      if (r.batch_id<=240 && std::getenv("HUSH_STARTUP_TRACE"))
        std::cerr << r.batch_id << " " << r.batch_size << " " << r.gpu_plan
                  << " " << r.execution_us << " " << r.gpu_us << " " << r.wait_us
                  << " " << r.remaining_us.value_or(-1) << " " << r.reason << '\n';
      b.width = r.batch_size; b.gpu_us = r.gpu_us; b.execution_us = r.execution_us;
      gpu_us += b.gpu_us;
      execution_us += b.execution_us;
    }
    require(b.width == r.batch_size && b.gpu_us == r.gpu_us &&
            b.execution_us == r.execution_us, "inconsistent batch");
    ++b.rows;
  }
};

void run(const char* model, std::vector<Mix>& data, int ticks, std::string_view scenario,
         unsigned level, unsigned round, bool compare, unsigned limit=0) {
  const auto count = data.size();
  const auto frames = ticks*count;
  HushOptions cfg;
  cfg.max_streams = std::max(cfg.max_streams, count);
  cfg.max_batch_size = limit ? limit : std::max(cfg.max_batch_size, count);
#ifdef VOICEFLOW_COMPARE_GRAPH
  if(ComparisonGraph::install)cfg.allow_gpu=false;
#endif
  HushRuntime engine(model, cfg);
  if (level != production) Probe::residency(engine, level);
  if (scenario == "pressure") engine.set_host_load({.cpu_busy=true});
  StreamOptions options;
  if(limit)options.capacity=ticks+2; // budget is unchanged, retain overdue work for accounting
  options.observation_capacity = ticks; // inspect every trace after timing
  options.late = LateAction::AlignedInput;
  std::vector<Lane> lanes(count);
  for (auto& l : lanes) {
    l.stream = engine.openStream(options);
    l.deliveries.resize(ticks);
  }
  Trial trial;
  trial.pushed.reserve(frames);
  trial.reads.reserve(frames);
  const Pacer pacer;
  const auto start = Clock::now() + (limit ? 800ms : 100ms);
  for (size_t j = 0; j < count; ++j) {
    auto& l = lanes[j];
    l.origin = start + std::chrono::nanoseconds(scenario == "stagger" ? j*10000000/count : 0);
    l.stream->reset(l.origin);
    l.epoch = l.stream->metrics().epoch;
  }
  require(Clock::now() < start, "arming missed origin");
  pacer.until(start);
  const auto before = cpu_ms();
  for (int t = 0; t < ticks+delay; ++t) {
    for (size_t j = 0; j < count; ++j) {
      auto& l = lanes[j];
      const auto when = l.origin + t*hop_period;
      if (!j || scenario == "stagger") pacer.until(when);
      if (t < ticks) {
        const size_t offset = t*hop;
        while (true) {
          auto code = l.stream->push({offset, {data[j].input.data()+offset, hop}});
          if (code == Push::Accepted) break;
          require(code == Push::Busy && Clock::now() < when+1s, "frame rejected");
          ++trial.retries;
          std::this_thread::yield();
        }
        trial.pushed.push_back(ms(when, Clock::now()));
      } else if (t == ticks) {
        require(l.stream->finish() == Push::Accepted, "finish rejected");
      }
      if (t >= delay) {
        Packet p;
        auto status = l.stream->read(Clock::now(), p);
        while (status == Read::Pending && Clock::now() < when+1s) {
          std::this_thread::yield();
          status = l.stream->read(Clock::now(), p);
        }
        require(status == Read::Ready && p.deadline == when && p.valid == hop &&
                p.key == Key{l.stream->id(), l.epoch, (t-delay)*hop}, "delivery gap or reorder");
        l.deliveries[t-delay] = p.delivery;
        trial.reads.push_back(ms(when-budget, Clock::now()));
      }
    }
  }
  for (auto& l : lanes) require(l.stream->wait(limit?180s:10s), "model did not drain");
  const double elapsed = ms(start, Clock::now());
  const double cpu = cpu_ms() - before;
  const auto m = engine.metrics();
  require(m.gpu_steps+m.cpu_steps == frames+count, "missing priming or flush");
  const auto& plans = m.residency_batches;
  require(std::accumulate(plans.begin(),plans.end(),uint64_t{}) == m.gpu_batches,
          "residency counters do not match GPU batches");
  trial.batches.resize(1+m.gpu_batches+m.cpu_batches);
  std::array<unsigned long long,3> late{};
  size_t longest=0;
  double reference_error=0;
  size_t reference_lanes=0;
#ifdef VOICEFLOW_COMPARE_GRAPH
  auto reference_model=HushModel::load(model);
  PlannedCPU backend(nullptr,PlannedCPU::Transform::Neon);
#endif
  double max_ready=0;
  for (size_t j = 0; j < count; ++j) {
    auto& l = lanes[j];
    auto& mix = data[j];
    Packet tail;
    require(l.stream->read(Clock::now(),tail)==Read::End, "unexpected tail");
    const auto stats = l.stream->metrics();
    require(!stats.trace_dropped && stats.delivered==size_t(ticks), "incomplete stream");
    uint64_t last = 0;
    trial.observe(Probe::first_step(*l.stream), last);
    size_t gap=0;
#ifdef VOICEFLOW_COMPARE_GRAPH
    std::vector<PCM> oracle;
    if(j==0 || j==count/2 || j==count-1){
      ++reference_lanes;
      Hush reference(reference_model,backend,true);
      MemoryPool memory;
      for(int i=0;i<=ticks;++i){
        memory.reset();
        PCM x{};
        if(i==ticks)require(reference.finish(x,backend,memory),"reference flush");
        else{
          std::copy_n(mix.input.begin()+i*hop,hop,x.begin());
          reference.process(x,backend,memory);
        }
        if(i)oracle.push_back(x);
      }
    }
#endif
    std::vector<double> per_lane;
    Result r;
    for (int i = 0; i < ticks; ++i) {
      require(l.stream->poll_trace(r) && !r.state_only && r.valid == hop &&
              r.key == Key{l.stream->id(),l.epoch,i*hop}, "trace gap or reorder");
      trial.observe(r.route,last);
      auto release = l.origin + i*hop_period;
      per_lane.push_back(ms(release,r.ready));
      const auto& d = l.deliveries[i];
      const bool wet = d.outcome == Outcome::Enhanced;
      const bool dry = d.outcome == Outcome::Fallback;
      require(wet == (r.ready <= release+budget), "incorrect deadline decision");
      if(!wet)++late[i*3/ticks];
      gap=wet?0:gap+1;
      longest=std::max(longest,gap);
      max_ready=std::max(max_ready,per_lane.back());
      trial.enhanced += wet;
      trial.fallback += dry;
      trial.missing += d.outcome == Outcome::Missing;
      for (size_t k = 0; k < hop; ++k) {
        const size_t pos = i*hop+k;
        const auto y = r.samples[k];
        require(std::isfinite(y) && d.samples[k]==(wet ? y : dry ? mix.input[pos] : 0.f),
                "incorrect output PCM");
#ifdef VOICEFLOW_COMPARE_GRAPH
        if(!oracle.empty()){
          require(std::isfinite(oracle[i][k]),"non-finite reference");
          reference_error=std::max(reference_error,std::abs(double(y)-oracle[i][k]));
        }
#endif
        if (compare) trial.max_delta = std::max(trial.max_delta, std::abs(double(y)-mix.control[pos]));
        else if (level == 0) mix.control.push_back(y);
      }
    }
    require(!l.stream->poll_trace(r), "unexpected completion");
    trial.ready.insert(trial.ready.end(),per_lane.begin(),per_lane.end());
    trial.worst_p99 = std::max(trial.worst_p99,p99(per_lane));
  }
  for (size_t b=1; b<trial.batches.size(); ++b) {
    const auto& batch = trial.batches[b];
    require(batch.width && batch.rows==batch.width, "incomplete batch");
  }
  const auto rank=(frames*999+999)/1000-1;
  std::nth_element(trial.ready.begin(),trial.ready.begin()+rank,trial.ready.end());
  const auto p999=trial.ready[rank];
  std::cout << std::setprecision(10) << "{\"level\":" << level << ",\"round\":" << round
    << ",\"scenario\":\"" << scenario << "\",\"streams\":" << count << ",\"ticks\":" << ticks
    << ",\"batch_limit\":" << cfg.max_batch_size << ",\"max_batch\":" << m.max_batch
    << ",\"reference_lanes\":" << reference_lanes << ",\"reference_max_error\":" << reference_error
    << ",\"competitors\":" << (scenario=="pressure" ? competitors : 0)
    << ",\"wall_ms\":" << elapsed << ",\"cpu_ms\":" << cpu
    << ",\"cpu_ms_per_audio_s\":" << cpu/(frames*.01)
    << ",\"push_p99_ms\":" << p99(trial.pushed) << ",\"ready_p99_ms\":" << p99(trial.ready)
    << ",\"max_stream_p99_ms\":" << trial.worst_p99 << ",\"read_p99_ms\":" << p99(trial.reads)
    << ",\"ready_p999_ms\":" << p999 << ",\"max_ready_ms\":" << max_ready
    << ",\"longest_gap\":" << longest << ",\"late_by_third\":[" << late[0] << "," << late[1] << "," << late[2] << "]"
    << ",\"frames\":" << frames << ",\"enhanced\":" << trial.enhanced
    << ",\"fallback\":" << trial.fallback << ",\"missing\":" << trial.missing
    << ",\"busy_retries\":" << trial.retries << ",\"gpu_batches\":" << m.gpu_batches
    << ",\"cpu_batches\":" << m.cpu_batches << ",\"gpu_steps\":" << m.gpu_steps
    << ",\"cpu_steps\":" << m.cpu_steps << ",\"shader_batches\":" << m.shader_batches
    << ",\"tensor_gru_batches\":" << m.tensor_gru_batches << ",\"tensor_full_batches\":" << m.tensor_full_batches
    << ",\"gpu_failures\":" << m.gpu_failures << ",\"tensor_failures\":" << m.tensor_failures
    << ",\"residency_batches\":[" << plans[0] << "," << plans[1] << "," << plans[2]
    << "," << plans[3] << "," << plans[4] << "]"
    << ",\"catchup_batches\":" << m.catchup_batches << ",\"catchup_steps\":" << m.catchup_steps
    << ",\"catchup_gpu_batches\":" << m.catchup_gpu_batches
    << ",\"gpu_takeovers\":" << m.gpu_takeovers << ",\"gpu_us\":" << trial.gpu_us
    << ",\"execution_us\":" << trial.execution_us << ",\"max_delta_to_control\":";
  if (compare) std::cout << trial.max_delta;
  else std::cout << "null";
  std::cout << "}" << std::endl;
  require(level == production || (m.gpu_batches && plans[level] == m.gpu_batches),
          "requested residency level did not run on all GPU batches");
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc==3 && std::string_view(argv[1])=="--competitor")
      return compete(number(argv[2], 1, 1000000));
    if(argc==8 && std::string_view(argv[1])=="--capacity"){
      const auto count=number(argv[5],1,1024), ticks=number(argv[6],30,4000);
      const auto limit=number(argv[7],1,128);
#ifdef VOICEFLOW_COMPARE_GRAPH
      void (*close_session)(int*)=nullptr;
      // A standalone comparison executable, never linked into the product.
      if(auto* plugin=std::getenv("HUSH_COMPARISON_LIBRARY")){
        auto* lib=dlopen(plugin,RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error(dlerror());
        auto init=reinterpret_cast<int(*)()>(dlsym(lib,"onnx_open"));
        ComparisonGraph::install=reinterpret_cast<ComparisonGraph::Callback>(dlsym(lib,"onnx_apply"));
        close_session=reinterpret_cast<void(*)(int*)>(dlsym(lib,"onnx_close"));
        require(close_session && init && ComparisonGraph::install && init()==0,"external session setup");
      }
#endif
      auto data=fixture(read_wav_mono16(argv[3]),read_wav_mono16(argv[4]),count,ticks);
      run(argv[2],data,ticks,"stagger",production,1,false,limit);
#ifdef VOICEFLOW_COMPARE_GRAPH
      if(close_session){
        std::array<int,129> counts{};
        close_session(counts.data());
        size_t steps=0;
        for(size_t i=1;i<counts.size();++i)steps+=i*counts[i];
        require(steps==size_t(count)*(ticks+1),"comparison dropped inference rows");
      }
#endif
      return 0;
    }
    require(argc==9, "usage: hush_residency MODEL A B STREAMS TICKS sync|stagger|pressure 0,1,2,3,4 ROUNDS");
    const auto count = number(argv[4],1,128), ticks = number(argv[5],4,4096);
    const std::string_view scenario = argv[6];
    require(scenario=="sync" || scenario=="stagger" || scenario=="pressure", "unknown scenario");
    const auto rounds = number(argv[8],1,100);
    std::vector<unsigned> levels;
    for (std::string_view args(argv[7]);;) {
      const auto sep = args.find(',');
      const auto level = number(args.substr(0,sep),0,production);
      require(std::find(levels.begin(),levels.end(),level)==levels.end(), "duplicate level");
      levels.push_back(level);
      if (sep==args.npos) break;
      args.remove_prefix(sep+1);
    }
    auto data = fixture(read_wav_mono16(argv[2]),read_wav_mono16(argv[3]),count,ticks);
    Load load(argv[0], scenario=="pressure");
    for (unsigned r=1; r<=rounds; ++r) {
      for (auto level : levels) {
        run(argv[1], data, ticks, scenario, level, r, !data.front().control.empty());
        load.check();
      }
      std::reverse(levels.begin(), levels.end());
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
