#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include "runtime/cpu_backend.h"
#include "runtime/metal_backend.h"
#include "runtime/voice_runtime.h"
#include "runtime/voiceflow_hush.h"

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Audio = std::vector<float>;
using Frames = std::vector<AudioFrame>;
constexpr std::size_t capacity = 12;
constexpr auto budget = 30ms;
constexpr auto step = 10ms;
constexpr int delay_ticks = budget / step;

double ms(Time start, Time end) {
  return std::chrono::duration<double, std::milli>(end-start).count();
}

double footprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &n) != KERN_SUCCESS)
    throw std::runtime_error("cannot measure process footprint");
  return info.phys_footprint / 1048576.0;
}

void save(const std::string& path, id object) {
  NSError* error = nil;
  NSData* data = [NSJSONSerialization dataWithJSONObject:object options:NSJSONWritingSortedKeys error:&error];
  if (!data || ![data writeToFile:[NSString stringWithUTF8String:path.c_str()]
                         options:NSDataWritingAtomic error:&error])
    throw std::runtime_error("cannot write " + path);
}

double rms(const Audio& a) {
  return std::sqrt(std::inner_product(a.begin(),a.end(),a.begin(),0.0)/a.size());
}

struct Inject final : Processor {
  explicit Inject(const std::vector<int>& delays) : delays_(delays) {}
  StreamSpec spec() const override { return {}; }
  void process(PCM&, const Backend&, MemoryPool&) override {
    const auto delay = delays_.at(pos_++);
    if (delay) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  }
  void reset() override { pos_ = 0; }
  const std::vector<int>& delays_;
  std::size_t pos_ = 0;
};

struct Lab {
  std::shared_ptr<const HushModel> model;
  std::shared_ptr<CPUBackend> host = std::make_shared<CPUBackend>();
  std::shared_ptr<MetalBackend> gpu = std::make_shared<MetalBackend>();
  Frames batch;
  CostTable costs;
  std::vector<PCM> input;
  std::size_t samples;
  std::string out;

  Lab(const std::string& bundle, Audio foreground, Audio other, std::string directory)
      : model(std::make_shared<HushModel>(HushModel::load(bundle))), samples(foreground.size()), out(std::move(directory)) {
    if (samples < 4 * 16000 || samples > 60 * 16000 || other.size() < 8*hop ||
        rms(other) < 1e-6 || rms(foreground) < 1e-6)
      throw std::invalid_argument("need 4..60 seconds of non-silent 16 kHz speech");
    std::filesystem::create_directories(out);
    const double ratio = rms(foreground) * std::pow(10., -18./20.) / rms(other);
    Audio mixed(samples);
    double peak = 0;
    for (std::size_t i=0;i<samples;++i) {
      mixed[i] = foreground[i] + ratio * other[i%other.size()];
      peak = std::max(peak, std::max(std::abs(double(foreground[i])),std::abs(double(mixed[i]))));
    }
    const double scale = std::min(1., .92/peak);
    input.resize((samples+hop-1)/hop);
    for (std::size_t i=0;i<samples;++i) {
      foreground[i] *= scale;
      mixed[i] *= scale;
      input[i/hop][i%hop] = mixed[i];
    }
    for (int i=0;i<8;++i) {
      const auto start = other.begin() + i*hop;
      batch.push_back(AudioFrame::mono_16k({start,start+hop}));
    }
    write_wav_mono16(out+"/reference.wav", foreground);
    write_wav_mono16(out+"/mix.wav", mixed);
    for (int size : {1,8}) {
      const Frames chunk(batch.begin(),batch.begin()+size);
      auto calibrate = [&](const Backend& backend) {
        HushStreamSession session(*model,backend);
        MemoryPool pool;
        std::array<double,7> times{};
        for (int i=-3;i<7;++i) {
          @autoreleasepool {
            pool.reset();
            auto t = Clock::now();
            auto audio = session.process_audio_batch(chunk,"feat_erb","feat_spec","m",backend,pool);
            if (audio.size()!=chunk.size()) throw std::runtime_error("calibration failed");
            if (i>=0) times[i] = ms(t,Clock::now())*1000;
          }
        }
        std::sort(times.begin(),times.end());
        return times[3];
      };
      costs.emplace(size==1?"hush/1":"hush/8",ServiceCost{calibrate(*host),calibrate(*gpu)});
    }
  }

  NSDictionary* run(NSString* name, Audio& reference) {
    const bool inject = [name isEqual:@"overload"];
    const bool fixed = [name isEqual:@"cpu"];
    const int count = static_cast<int>(input.size());
    std::vector<int> delays(count);
    if (inject) {
      delays[count/4] = 40;
      delays[2*count/3] = 80;
    }
    RuntimeOptions config;
    config.policy = fixed ? RoutingPolicy::CPUOnly : RoutingPolicy::Adaptive;
    VoiceRuntime runtime(host, gpu, costs, config);
    Audio raw_model;
    raw_model.reserve(input.size() * hop);
    Pipeline speech{"hush/1", [weights=model, &raw_model, &delays](const Backend& cpu) {
      Chain chain;
      chain.emplace_back(std::make_unique<Hush>(*weights, cpu, true, [&](const PCM& block) {
        raw_model.insert(raw_model.end(), block.begin(), block.end());
      }));
      chain.emplace_back(std::make_unique<Gain>(1.f));
      chain.push_back(std::make_unique<Inject>(delays));
      return chain;
    }};
    HushStreamSession background(*model,*host);
    MemoryPool bg_pool;
    auto lane = runtime.background();
    // Only the diagnostic recorder keeps full sequences. The streaming session
    // has fixed input/output capacities and a single partial block.
    struct Event {
      Result result;
      double memory = 0;
      std::size_t sampled_depth = 0;
      Delivery sent;
      double consume_ms = 0;
    };
    std::vector<Event> events(count);
    const auto t0 = Clock::now()+50ms;
    StreamOptions options;
    options.first_release = t0;
    options.budget = budget;
    options.capacity = capacity;
    options.late = LateAction::AlignedInput;  // synthetic demo recordings only
    auto session = runtime.open(std::move(speech), options);
    std::size_t received = 0;
    auto drain = [&]() {
      Result result;
      while (session->poll_trace(result)) {
        const std::size_t index = result.key.sample/hop;
        if (index >= input.size() || index != received || result.key.epoch != 1 ||
            result.key.stream != session->id() || result.key.sample%hop ||
            result.valid != std::min(hop,samples-index*hop))
          throw std::runtime_error("bad output sample timeline");
        events[index].result = result;
        ++received;
      }
    };
    double memory = footprint();
    for (int tick=0;tick<count+delay_ticks;++tick) {
      std::this_thread::sleep_until(t0+tick*step);
      drain();
      if (tick >= delay_ticks) {
        const int i = tick-delay_ticks;
        Packet packet;
        if (session->read(Clock::now(), packet) != Read::Ready || packet.key.sample != i*hop)
          throw std::runtime_error("missing scheduled output");
        events[i].sent = packet.delivery;
        events[i].consume_ms = ms(t0,Clock::now());
      }
      if (tick < count) {
        // A real eight-step inference in a separate session contends for the
        // same worker. Same arrival sequence in all three experiments.
        if (tick>=count/5 && tick<4*count/5 && tick%10==0) {
          if (!lane->try_submit("hush/8",[&](const Backend& b) {
            @autoreleasepool {
              background.set_backend(b);
              bg_pool.reset();
              const auto result = background.process_audio_batch(batch,"feat_erb","feat_spec","m",b,bg_pool);
              if (result.size()!=batch.size()) throw std::runtime_error("background job failed");
            }
          })) throw std::runtime_error("background load exceeded trace interval");
        }
        AudioBlock block{tick*hop,std::span<const float>(input[tick].data(),std::min(hop,samples-tick*hop))};
        // Only this offline, paced producer may retry. The stream API itself
        // never waits for a busy worker or overwrites unconsumed input.
        auto status = session->push(block);
        for (int retry = 0; retry < 8 && status == Push::Busy; ++retry) {
          std::this_thread::yield();
          status = session->push(block);
        }
        if (status!=Push::Accepted) throw std::runtime_error("unhandled input gap");
        if (tick%10==0) memory = footprint();
        events[tick].sampled_depth = session->metrics().processing.queued;
        events[tick].memory = memory;
        if (tick==count-1 && session->finish()!=Push::Accepted)
          throw std::runtime_error("cannot enqueue tail");
      }
    }
    if (!session->wait(5s)) throw std::runtime_error("worker did not drain");
    drain();
    if (received!=input.size()) throw std::runtime_error("incomplete output trace");
    lane->wait();
    Packet tail;
    const auto metrics = session->metrics();
    if (session->read(Clock::now(),tail) != Read::End || metrics.delivered != input.size() ||
        metrics.missing || metrics.trace_dropped || metrics.enhanced + metrics.fallback != metrics.delivered)
      throw std::runtime_error("delivery accounting mismatch");
    const auto stats = metrics.processing;
    NSMutableArray* rows = [NSMutableArray arrayWithCapacity:count];
    Audio enhanced, delivered;
    int fallback = 0, metal = 0;
    double max_error = 0;
    for (int i=0;i<count;++i) {
      const auto& e = events[i];
      const auto& r = e.result;
      const auto& cost = r.route.service_us;
      const auto& queue = r.route.backlog_us;
      const bool ok = e.sent.outcome==Outcome::Enhanced;
      fallback += !ok;
      metal += r.route.path==ComputePath::Metal;
      const auto release = t0+i*step;
      [rows addObject:@{@"i":@(i),@"t_ms":@(i*10),@"stream":@(r.key.stream),@"epoch":@(r.key.epoch),
        @"sample":@(r.key.sample),@"valid":@(r.valid),@"queue":@(r.depth),@"sampled_depth":@(e.sampled_depth),
        @"enqueued_ms":@(ms(t0,r.enqueued)),@"start_ms":@(ms(t0,r.started)),@"ready_ms":@(ms(t0,r.ready)),
        @"deadline_ms":@(i*10+budget.count()),@"consume_ms":@(e.consume_ms),
        @"wait_ms":@(ms(r.enqueued,r.started)),@"exec_ms":@(r.route.execution_us/1000),
        @"latency_ms":@(ms(release,r.ready)),@"path":r.route.path==ComputePath::CPU?@"cpu":@"metal",
        @"cpu_ms":@((cost.cpu_us+queue.cpu_us)/1000),@"metal_ms":@((cost.metal_us+queue.metal_us)/1000),
        @"status":ok?@"enhanced":@"fallback",@"memory_mib":@(e.memory),@"pool_kib":@(r.pool_bytes/1024.),
        @"inject_ms":@(delays[i])}];
      enhanced.insert(enhanced.end(),r.samples.begin(),r.samples.begin()+r.valid);
      delivered.insert(delivered.end(),e.sent.samples.begin(),e.sent.samples.begin()+r.valid);
    }
    if (fixed) reference = enhanced;
    if (reference.size()!=samples || enhanced.size()!=samples || delivered.size()!=samples)
      throw std::runtime_error("incorrect duration");
    for (std::size_t i=0;i<samples;++i)
      max_error = std::max(max_error,std::abs(double(enhanced[i])-reference[i]));
    if (inject) {
      if (raw_model.size()!=input.size()*hop) throw std::runtime_error("incomplete model output");
      raw_model.resize(samples);
      write_wav_mono16(out+"/model.wav",raw_model);
      write_wav_mono16(out+"/enhanced.wav",enhanced);
      write_wav_mono16(out+"/delivered.wav",delivered);
    }
    std::cerr << name.UTF8String << " frames=" << count << " fallback=" << fallback
              << " metal=" << metal << " max_error=" << max_error << " peak=" << stats.high_water << '\n';
    return @{@"name":name,@"frames":rows,@"capacity":@(capacity),@"budget_ms":@(budget.count()),
      @"high_water":@(stats.high_water),@"dropped":@(stats.input_full+stats.output_full),
      @"max_error":@(max_error),@"background_completed":@(lane->completed()),
      @"workspace_peak":@(stats.workspace_peak),@"epoch":@(metrics.epoch),
      @"trace_dropped":@(metrics.trace_dropped),@"late_results":@(metrics.late_results),
      @"runtime_delivered":@(metrics.delivered),@"pipeline_delay":@(session->plan().delay_steps)};
  }
};
}  // namespace

int main(int argc,char** argv) {
  @autoreleasepool {
    try {
      if (argc!=5) throw std::runtime_error("usage: voiceflow_demo MODEL MAIN.wav BACKGROUND.wav OUT_DIR");
      char machine[128]{};
      std::size_t len = sizeof(machine);
      if (sysctlbyname("machdep.cpu.brand_string",machine,&len,nullptr,0) ||
          std::string(machine)!="Apple M5 Pro") throw std::runtime_error("run on the M5 Pro lab Mac");
      Lab lab(argv[1],read_wav_mono16(argv[2]),read_wav_mono16(argv[3]),argv[4]);
      NSMutableArray* runs = [NSMutableArray array];
      Audio reference;
      for (NSString* name in @[@"cpu",@"adaptive",@"overload"]) [runs addObject:lab.run(name,reference)];
      save(lab.out+"/runs.json",@{@"device":@"Apple M5 Pro",@"samples":@(lab.samples),@"runs":runs,
           @"source":@"paced-pcm",@"background_db":@(-18),@"rate":@16000,@"hop":@160});
    } catch(const std::exception& e) {
      std::cerr << "voiceflow_demo: " << e.what() << '\n';
      return 1;
    }
  }
}
