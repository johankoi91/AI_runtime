#include "runtime/hush_plan.h"
#include "runtime/projection_router.h"
#include "voiceflow_live.h"
#include "voiceflow_bench.h"
#include <mach/mach.h>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <new>

namespace {
constexpr int steps = 500, bg_jobs = 30;
constexpr auto lead = 1500ms;
const BackgroundBatch plan{{"background/1", "background/2", "background/4", "background/8"}};

std::string resource(NSString* name) {
  NSURL* url = [NSBundle.mainBundle.resourceURL URLByAppendingPathComponent:name];
  check(url && [NSFileManager.defaultManager isReadableFileAtPath:url.path],
        "缺少内置模型或录音，请重新安装完整的应用。");
  return url.fileSystemRepresentation;
}

NSString* deviceName() {
  try { return sysinfo("machdep.cpu.brand_string"); }
  catch (const std::exception&) { return @"Mac"; }
}

// Use the same Hush models and timing definitions as the capacity experiment.
// Benchmark reports are intentionally not consumed here.
struct Background {
  const Backend& pinned;
  HushStreamSession session;
  MemoryPool pool;
  Batch frames;
  std::array<std::atomic<int>, 9> sizes{};
  std::atomic<int> completed{0};
  // A delayed UI/control thread must not count work completed after the deadline.
  Time cutoff = Time::max();
  int on_time = 0;  // Serialized lane writes, read only after wait().
  int dispatched = 0;
  std::mutex progress_lock;
  Time previous{};
  double max_pause = 0;

  // Include both the period before the first completion and the open
  // interval at the end of the observation. No extrapolation from throughput.
  double no_progress_ms(Time until) {
    std::lock_guard guard(progress_lock);
    return previous==Time{} ? 0 : std::max(max_pause,ms(previous,until));
  }

  Background(const HushModel& model, const Backend& cpu, const Audio& other)
      : pinned(cpu), session(model, cpu) {
    for (int i = 0; i < 8; ++i) {
      const auto pos = other.begin() + i * hop;
      frames.push_back(AudioFrame::mono_16k({pos, pos + hop}));
    }
  }

  static double preflight(const HushModel& model, const Backend& cpu, const Audio& main) {
    // Make the very first BLAS calls outside both the calibration and stream
    // state. Exercise all five GRUs, including nonzero recurrent inputs.
    CPUBackend reference;
    Background scalar(model, reference, main), fast(model, cpu, main);
    double worst = 0;
    for (int i = 0; i < 2; ++i) {
      scalar.pool.reset();
      fast.pool.reset();
      const auto a = scalar.session.process_audio_batch(scalar.frames, "feat_erb", "feat_spec", "m",
                                                        reference, scalar.pool);
      const auto b = fast.session.process_audio_batch(fast.frames, "feat_erb", "feat_spec", "m",
                                                      cpu, fast.pool);
      check(a.size() == 8 && b.size() == 8, "预检帧数不一致。");
      for (std::size_t k = 0; k < a.size(); ++k)
        worst = std::max(worst, error(a[k].samples(), b[k].samples()));
    }
    check(worst <= tolerance, "本机加速路径精度预检失败。");
    return worst;
  }

  void execute(const Backend& backend, std::size_t offset, std::size_t n) {
    pool.reset();
    auto first = frames.begin() + offset;
    auto y = session.process_audio_batch(Batch(first, first + n), "feat_erb", "feat_spec", "m", backend, pool);
    check(y.size() == n, "后台批次输出不完整。");
    for (const auto& f : y)
      check(f.sample_count() == hop && std::all_of(f.samples().begin(), f.samples().end(),
            [](float v) { return std::isfinite(v); }), "后台推理结果无效。");
  }

  static CostTable calibrate(const HushModel& model, const Backend& cpu, const Audio& other) {
    CostTable table;
    for (std::size_t i = 0; i < plan.signatures.size(); ++i) {
      // Calibrate each shape with a fresh session and workspace. The timed
      // sequence starts with empty history, independent of calibration order.
      Background trial(model, cpu, other);
      std::array<double, 5> times{};
      for (int j = -1; j < 5; ++j) {
        const auto begin = Clock::now();
        trial.execute(cpu, 0, 1u << i);
        if (j >= 0) times[j] = ms(begin, Clock::now()) * 1000;
      }
      std::sort(times.begin(), times.end());
      const auto us = times[2];
      table.emplace(plan.signatures[i], ServiceCost{us, us, 0, 0, false});
    }
    table.emplace("hush/1", table.at(plan.signatures[0]));
    return table;
  }

  bool submit(BackgroundLane& lane) {
    if (!lane.try_submit_sliced(plan, [this](const Backend&, BackgroundSlice s) {
          execute(pinned, s.offset, s.steps);
          ++sizes.at(s.steps);
          if (s.offset + s.steps == plan.steps) {
            const auto now=Clock::now();
            std::lock_guard guard(progress_lock);
            if (previous!=Time{}) max_pause=std::max(max_pause,ms(previous,now));
            previous=now;
            if (now <= cutoff) ++on_time;
            ++completed;
          }
        })) return false;
    ++dispatched;
    return true;
  }
};

struct Cancelled {};
}  // namespace

NSDictionary* VoiceFlowLive(int streams, const std::atomic_bool& cancel,
                            void (^progress)(NSDictionary*)) {
  try {
    auto stop = [&] { if (cancel.load()) throw Cancelled{}; };
    check(streams == 1 || streams == 2 || streams == 4 || streams == 8 || streams == 16 || streams == 32, "请选择 1、2、4、8、16 或 32 路。");
    const auto model = HushModel::load(resource(@"model.tar.gz"));
    const auto main = read_wav_mono16(resource(@"hush-demo-target.wav"));
    const auto other = read_wav_mono16(resource(@"hush-demo-background.wav"));
    check(main.size() >= steps * hop && other.size() >= steps * hop &&
          energy(main) > 1e-10 && energy(other) > 1e-10, "内置语音太短或没有有效信号。");
    auto cpu = std::make_shared<PlannedCPU>();
    const double preflight = Background::preflight(model, *cpu, main);
    stop();
    Background bg(model, *cpu, other);
    RuntimeOptions config;
    config.policy = RoutingPolicy::CPUOnly;
    config.cpu_workers = 4;
    config.max_streams = 32;
    config.online_costs = true;
    VoiceRuntime runtime(cpu, nullptr, Background::calibrate(model, *cpu, other), config);
    stop();
    // See Track::open for the protected Hush pipeline and aligned PCM fallback.
    std::vector<Signal> signals;
    std::vector<std::unique_ptr<Track>> tracks;
    signals.reserve(streams);
    for (int j = 0; j < streams; ++j) {
      auto a = j % 2 ? other : main, b = j % 2 ? main : other;
      if (j >= 2) {
        std::rotate(a.begin(), a.begin() + j * 7013 % a.size(), a.end());
        std::rotate(b.begin(), b.begin() + j * 3931 % b.size(), b.end());
      }
      signals.emplace_back(a, b, steps * hop);
      tracks.emplace_back(std::make_unique<Track>(signals.back(), steps, false));
    }
    // Declare after 'bg' so its worker always drains before captured state dies.
    auto lane = runtime.background();
    StreamOptions options;
    options.late = LateAction::AlignedInput;
    auto origin = Clock::now() + lead;
    options.first_release = origin;
    for (auto& t : tracks) { stop(); t->open(runtime, model, options); }
    double warm_ms = 0, warm_cpu_ms = 0;
    warm_streams(tracks,origin,warm_ms,warm_cpu_ms);
    stop();
    check(Clock::now() < origin, "会话启动超过预留时间，请稍后重试。");
    NSString* device = deviceName();
    std::size_t enhanced = 0, fallback = 0, missing = 0;
    Usage before{};
    auto snapshot = [&](bool done, int submitted) {
      const auto after = usage();
      const double elapsed = ms(origin, Clock::now());
      std::vector<double> latency;
      latency.reserve(steps * streams);
      for (auto& t : tracks)
        for (std::size_t i = 0; i < t->received; ++i)
          latency.push_back(ms(origin + i * step, t->events[i].result.ready));
      double p99 = 0;
      if (!latency.empty()) {
        auto index = (latency.size() * 99 + 99) / 100 - 1;
        std::nth_element(latency.begin(), latency.begin() + index, latency.end());
        p99 = latency[index];
      }
      const auto frames = enhanced + fallback + missing;
      const double seconds = submitted * streams * .01;
      const double process = after.user - before.user + after.system - before.system;
      return @{@"ok":@YES, @"type":done ? @"done" : @"progress", @"device":device,
        @"streams":@(streams), @"progress":@(double(frames) / (steps * streams)),
        @"frames":@(frames), @"total_frames":@(steps * streams), @"enhanced":@(enhanced),
        @"fallback":@(fallback), @"missing":@(missing), @"enhanced_pct":@(frames ? enhanced * 100. / frames : 0.),
        @"p99_ms":@(p99), @"cpu_ms_per_audio_s":@(seconds ? process / seconds : 0.),
        @"cpu_ms":@(process), @"input_seconds":@(seconds), @"wall_ms":@(elapsed),
        @"background_completed":@(bg.completed.load()), @"background_expected":@(bg_jobs),
        @"slices":@{@"1":@(bg.sizes[1].load()), @"2":@(bg.sizes[2].load()),
                    @"4":@(bg.sizes[4].load()), @"8":@(bg.sizes[8].load())},
        @"cpu_workers":@(config.cpu_workers), @"capacity":@(options.capacity),
        @"budget_ms":@(options.budget.count()), @"observed_frames":@(latency.size()),
        @"warmup_ms":@(warm_ms),@"warmup_cpu_ms":@(warm_cpu_ms),
        @"preflight_max_error":@(preflight), @"backend":@"cpu-planned",
        @"message":done ? @"实测完成" : @"正在处理内置语音"};
    };
    constexpr int lag = budget / step;
    std::this_thread::sleep_until(origin - 20ms);
    before = usage();
    for (int i = 0; i < steps + lag; ++i) {
      std::this_thread::sleep_until(origin + i * step);
      stop();
      for (auto& t : tracks) {
        t->drain();
        if (i >= lag) {
          t->read(i - lag, origin);
          switch (t->events[i - lag].packet.delivery.outcome) {
            case Outcome::Enhanced: ++enhanced; break;
            case Outcome::Fallback: ++fallback; break;
            case Outcome::Missing: ++missing; break;
          }
        }
      }
      if (bg.dispatched < bg_jobs && i >= 100 + 10 * bg.dispatched) bg.submit(*lane);
      if (i < steps) for (auto& t : tracks) {
        // A worker may briefly hold the stream lock. Retry that exact block
        // within a bounded interval, without resetting the delivery clock.
        const AudioBlock block{i * hop, {t->signal.mix.data() + i * hop, hop}};
        const auto until = Clock::now() + 5ms;
        auto status = t->stream->push(block);
        while (status == Push::Busy && Clock::now() < until) {
          std::this_thread::yield();
          status = t->stream->push(block);
        }
        if (status != Push::Accepted) {
          t->stream->wait(0ms);  // Surface a failed kernel before reporting saturation.
          throw std::runtime_error("当前负载超出实时处理能力，请减少并发路数后重试。");
        }
        if (i == steps - 1)
          check(t->stream->finish() == Push::Accepted, "未能排入尾帧，请降低并发后重试。");
      }
      if (progress && i % 10 == 9) progress(snapshot(false, i + 1));
    }
    while (bg.dispatched < bg_jobs) {
      stop();
      lane->wait();
      check(bg.submit(*lane), "后台切片未能继续。");
    }
    for (auto& t : tracks) {
      stop();
      t->finish();
      auto m = t->stream->metrics();
      check(m.delivered == steps && m.submitted_samples == steps * hop && !m.trace_dropped &&
            !m.processing.output_full && t->raw.size() == steps * hop, "帧序或交付数量不完整。");
    }
    lane->wait();
    stop();
    check(lane->completed() == bg_jobs && bg.completed == bg_jobs &&
          bg.sizes[1] + 2 * bg.sizes[2] + 4 * bg.sizes[4] + 8 * bg.sizes[8] == 8 * bg_jobs,
          "后台工作量不完整。");
    return snapshot(true, steps);
  } catch (const Cancelled&) {
    return @{@"ok":@NO, @"type":@"cancelled", @"message":@"实测已停止。"};
  } catch (const std::exception& e) {
    return @{@"ok":@NO, @"type":@"error", @"message":@(e.what())};
  }
}

#include "runtime/voice_admission.h"
#include <deque>

namespace {
constexpr int experiment_ticks = 2000, capacity = 32;
constexpr int playback_lag=budget/step;

// The first stream of the paired CLI experiment is the only stream with
// its speech guard disabled. A protected stream must evaluate every hop.
struct RecoveryTrial {
  static constexpr int pause_at=700;
  int mode=0;
  Time start{},end{};
  std::atomic_bool resumed=false;
  int first_tick=-1,stable_tick=-1,first_sample_tick=-1,run=0;
  double resume_ms=-1;
  std::array<PCM,12> seam{};
  Time candidate{};
  void observe(int due, Time returned, const Packet& packet) {
    if(!resumed.load(std::memory_order_acquire) || packet.deadline<end || run==12)return;
    if(packet.delivery.outcome!=Outcome::Enhanced){run=0;return;}
    if(!run){
      candidate=returned;
      first_sample_tick=due-playback_lag;
    }
    seam[run++]=packet.delivery.samples;
    if(run==10 && stable_tick<0) {
      stable_tick=first_sample_tick;
      resume_ms=ms(end,candidate);
    }
  }
  NSDictionary* report(const HushModel& model,const Audio& source,
                       int state_only,int repaired,std::size_t resets) const {
    const bool fired=resumed.load(std::memory_order_acquire);
    const bool comparable=fired && run==12 && first_tick>=0 && !resets;
    double first=0,rest=0;
    if(comparable){
      // Independent replay is outside both the CPU and the wall-time run.
      // Hush emits hop i-1 on input i, including its causal overlap history.
      PlannedCPU host;Hush reference(model,host,false);MemoryPool pool;
      for(int i=first_tick;i<=first_sample_tick+12;++i){
        PCM pcm{};
        if(i<experiment_ticks)std::copy_n(source.data()+hop*i,hop,pcm.data());
        pool.reset();reference.process(pcm,host,pool);
        const int j=i-1-first_sample_tick;
        if(j<0)continue;
        for(std::size_t k=0;k<hop;++k) {
          check(std::isfinite(pcm[k]),"恢复参考信号无效");
          auto& worst=j?rest:first;
          worst=std::max(worst,std::abs(double(pcm[k])-seam[j][k]));
        }
      }
    }
    return @{@"mode":mode==2?@"fast":@"full",@"stream":@1,@"speech_guard":@NO,
      @"requested_pause_ms":@80,@"pause_after_input_steps":@(pause_at),
      @"pause_ms":fired?(id)@(ms(start,end)):(id)NSNull.null,@"pause_observed":@(fired),
      @"first_stable_frame":@(stable_tick),@"recovered":@(stable_tick>=0),
      @"recovery_ms":stable_tick>=0?(id)@(resume_ms):(id)NSNull.null,
      @"state_only":@(state_only),@"window_repairs":@(repaired),@"resets":@(resets),
      @"reference_checked":@(comparable),@"reference_first_frame":@(first_sample_tick),
      @"first_max_abs":comparable?(id)@(first):(id)NSNull.null,
      @"next_11_max_abs":comparable?(id)@(rest):(id)NSNull.null,
      @"tolerance":@(tolerance),@"accuracy_passed":@(comparable && std::max(first,rest)<=tolerance)};
  }
};

struct RecoveryNode final : Processor {
  Hush hush;
  RecoveryTrial& trial;
  int position=0;
  RecoveryNode(const HushModel& m,const Backend& b,RecoveryTrial& t)
      :hush(m,b,false),trial(t){}
  StreamSpec spec() const override {return hush.spec();}
  void reset() override {hush.reset();position=0;}
  bool finish(PCM& x,const Backend& b,MemoryPool& p) override {return hush.finish(x,b,p);}
  bool advance_expired(const PCM& x,const Backend& b) override {
    if(trial.mode!=2 || !trial.resumed.load(std::memory_order_acquire))return false;
    if(!hush.advance_expired(x,b))return false;
    ++position;
    return true;
  }
  void process(PCM& x,const Backend& b,MemoryPool& p) override {
    if(position++==RecoveryTrial::pause_at && !trial.resumed.load(std::memory_order_acquire)){
      trial.start=Clock::now();
      std::this_thread::sleep_for(80ms);
      trial.end=Clock::now();
      trial.resumed.store(true,std::memory_order_release);
    }
    hush.process(x,b,p);
  }
};

struct Footprint {
  uint64_t bytes=0, rss=0;
  static Footprint read() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
    check(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&n)==KERN_SUCCESS,
          "无法读取进程内存");
    return {info.phys_footprint,info.resident_size};
  }
};

// The playback thread only appends fixed-size records to pre-reserved
// buffers. Sorting, marshaling and the WebKit callback stay on the producer.
struct DeliveryRecord {
  int due;
  double consumed_ms;
  Outcome outcome;
  bool reset_missing, recovered, injected, memory_pressure;
};

struct Streaks {
  std::size_t enhanced=0, fallback=0, missing=0, consecutive=0, unenhanced=0;
  std::size_t longest=0, longest_unenhanced=0;
  int previous=-2;
  std::size_t size()const { return enhanced+fallback+missing; }
  double pct()const { return size()?100.*enhanced/size():100.; }
  void add(const DeliveryRecord& event) {
    if(event.due!=previous+1) consecutive=unenhanced=0;
    previous=event.due;
    switch(event.outcome){
      case Outcome::Enhanced:++enhanced;break;
      case Outcome::Fallback:++fallback;break;
      case Outcome::Missing:++missing;break;
    }
    consecutive=event.outcome==Outcome::Fallback?consecutive+1:0;
    unenhanced=event.outcome!=Outcome::Enhanced?unenhanced+1:0;
    longest=std::max(longest,consecutive);
    longest_unenhanced=std::max(longest_unenhanced,unenhanced);
  }
};

struct Totals {
  std::size_t submitted = 0, delivered = 0, enhanced = 0, fallback = 0, missing = 0;
  std::size_t resets = 0, discarded = 0, dropped_input = 0, reset_missing = 0;
  std::size_t queue_full = 0, queue_busy = 0, injected_gaps = 0, recoveries = 0;
  int injected_tick = -1, recovered_tick = -1;
  std::vector<double> elapsed, consumption, window, consumption_window;
  int high_water = 0;
  double worst_ready=0,worst_consume=0,lowest=100;
  uint64_t worst_ready_id=0,worst_consume_id=0,lowest_id=0;
  std::size_t longest=0,longest_unenhanced=0,late_over_ms=0,late_over_hop=0;
  int state_only=0,window_repairs=0;
  Streaks pressured;

  void begin_window(){
    window.clear();consumption_window.clear();
    worst_ready=worst_consume=0;lowest=100;
    worst_ready_id=worst_consume_id=lowest_id=0;
    state_only=window_repairs=0;
  }

  static double p99(std::vector<double>& x) {
    if (x.empty()) return 0;
    auto it = x.begin()+(x.size()*99+99)/100-1;
    std::nth_element(x.begin(),it,x.end());
    return *it;
  }
};

struct Call {
  std::mutex io;
  std::unique_ptr<VoiceStream> stream;
  // Indexed by lifetime order; the session-local counters below reset with
  // the epoch and must not erase earlier portions of a dynamic run.
  std::vector<double> ready;
  std::vector<DeliveryRecord> deliveries;
  std::size_t seen_ready=0,seen_delivery=0;
  Streaks streaks;
  std::size_t stream_resets=0,stream_dropped=0;
  RecoveryTrial* trial=nullptr;
  const std::atomic_bool* pressure_active=nullptr;
  int state_only=0,window_repairs=0;
  Call(){
    ready.reserve(experiment_ticks);deliveries.reserve(experiment_ticks);
  }
  int begin = -1, submitted = 0, delivered = 0, traced = 0;
  bool sealed = false;
  std::uint64_t epoch = 0;
  std::uint64_t first_sample = 0;
  // Only actual presentation ticks survive a gap. No old PCM or model
  // result is ever reinterpreted as belonging to the replacement epoch.
  std::deque<int> missing_due;
  bool recovering = false, injected = false;
  Time origin{};

  void start(int tick, Time now) {
    check(begin<0 && missing_due.empty(),"旧会话尚未排空");
    stream->reset(now);
    epoch=stream->metrics().epoch;
    origin=now;
    begin=tick;
    if(trial && trial->first_tick<0)trial->first_tick=tick;
    first_sample=0;
    recovering=injected=false;
    submitted=delivered=traced=0;
    sealed=false;
  }

  Push offer(AudioBlock block) {
    auto status=stream->push(block);
    const auto until=Clock::now()+3ms;
    while (status==Push::Busy && Clock::now()<until) {
      std::this_thread::yield();
      status=stream->push(block);
    }
    if (status!=Push::Accepted && status!=Push::Full && status!=Push::Busy) {
      stream->wait(0ms);
      throw std::runtime_error("输入帧序或会话状态异常。");
    }
    return status;
  }

  void gap(Totals& total, Push cause, bool rejected, bool injection=false) {
    stream->wait(0ms);  // Surface hard worker errors without waiting for busy work.
    collect();
    const auto m=stream->metrics();
    check(!m.trace_dropped && !m.processing.output_full &&
          m.submitted_samples==submitted*hop && m.delivered==std::size_t(delivered),
          "断点前的观测或交付记录不完整");
    // The current input has no trace if push was rejected. A failed finish
    // instead invalidates pending work with no additional source interval.
    const int advance=submitted+int(rejected);
    constexpr int lag=budget/step;
    for (int pos=delivered;pos<advance;++pos) {
      const int due=begin+pos+lag;
      check(missing_due.empty() || due>missing_due.back(),"断点交付时刻重复");
      missing_due.push_back(due);
    }
    // A delayed consumer can have additional overdue entries. Keep all
    // their deadlines rather than assuming it has already woken this tick.
    check(missing_due.size()<=std::size_t(experiment_ticks),"断点交付队列超出窗口");
    ++total.resets;
    ++stream_resets;
    stream_dropped+=rejected;
    total.discarded+=submitted-traced;  // accepted, no observed completion at reset
    total.dropped_input+=rejected;
    if (injection) {
      ++total.injected_gaps;
      total.injected_tick=begin+submitted;
      injected=true;
    } else if (cause==Push::Full) ++total.queue_full;
    else ++total.queue_busy;
    first_sample+=advance*hop;
    origin+=step*advance;
    begin+=advance;
    stream->reset(origin,first_sample);
    ++epoch;
    check(stream->metrics().epoch==epoch,"断点后代次未更新");
    submitted=delivered=traced=0;
    recovering=true;
  }

  void submit(int tick, const float* pcm, Totals& total, bool inject) {
    check(!sealed && begin>=0 && tick==begin+submitted,"输入时间轴异常");
    const auto status=inject ? Push::Full : offer({first_sample+submitted*hop,{pcm,hop}});
    if (status==Push::Accepted) {
      ++submitted;
      ++total.submitted;
    } else gap(total,status,true,inject);
  }

  void close(Totals& total) {
    check(begin>=0 && !sealed,"会话重复结束");
    const auto status=stream->finish();
    if (status==Push::Full) gap(total,status,false);
    else check(status==Push::Accepted,"无法排空会话尾帧");
    sealed=true;
  }
  void collect() {
    Result r;
    while (stream->poll_trace(r)) {
      check(traced<submitted && r.key==Key{stream->id(),epoch,first_sample+traced*hop} && r.valid==hop,
            "推理帧顺序或会话代次不符");
      auto duration=ms(origin+step*traced,r.ready);
      check(duration>=0 && std::isfinite(duration),"就绪时间异常");
      if (r.state_only) ++state_only;
      else if (r.window_repaired) ++window_repairs;
      else ready.push_back(duration);
      ++traced;
    }
  }
  void retire(int tick, Time experiment_origin) {
    if (begin<0) return;
    collect();
    while (!missing_due.empty() && missing_due.front()<=tick) {
      const auto due=missing_due.front();
      const auto released=experiment_origin+step*(due-playback_lag);
      deliveries.push_back({due,ms(released,Clock::now()),Outcome::Missing,true,false,false,
                            pressure_active->load(std::memory_order_relaxed)});
      missing_due.pop_front();
    }
    while (delivered<submitted && begin+delivered+playback_lag<=tick) {
      Packet p;
      const auto status=stream->read(Clock::now(),p);
      const auto returned=Clock::now();
      check(status==Read::Ready &&
            p.key==Key{stream->id(),epoch,first_sample+delivered*hop} && p.valid==hop &&
            p.deadline==origin+step*delivered+budget,"交付时钟或样本位置不符");
      const bool resumed=recovering && p.delivery.outcome==Outcome::Enhanced;
      if(trial)trial->observe(begin+delivered+playback_lag,returned,p);
      deliveries.push_back({begin+delivered+playback_lag,ms(p.deadline-budget,returned),
                            p.delivery.outcome,false,resumed,resumed&&injected,
                            pressure_active->load(std::memory_order_relaxed)});
      if(resumed)recovering=injected=false;
      ++delivered;
    }
    if (sealed && missing_due.empty() && submitted==delivered && stream->wait(0ms)) {
      collect();
      const auto m=stream->metrics();
      check(traced==submitted && !m.trace_dropped && !m.processing.output_full &&
            m.submitted_samples==submitted*hop && m.delivered==std::size_t(delivered),
            "历史或交付计数不完整");
      begin=-1;
    }
  }
  NSDictionary* harvest(Totals& total,int tick,bool final) {
    // Copy only the new observations during a short per-stream critical
    // section. Quantiles, Objective-C allocation and UI work run unlocked.
    const auto old_ready=total.window.size(),old_read=total.consumption_window.size();
    Streaks current;
    {
      std::lock_guard guard(io);
      total.state_only+=state_only;
      total.window_repairs+=window_repairs;
      total.window.insert(total.window.end(),ready.begin()+seen_ready,ready.end());
      seen_ready=ready.size();
      while(seen_delivery<deliveries.size() && deliveries[seen_delivery].due<=tick){
        const auto& e=deliveries[seen_delivery++];
        check(e.consumed_ms>=budget.count() && std::isfinite(e.consumed_ms),"消费端提前取帧");
        total.consumption_window.push_back(e.consumed_ms);
        total.reset_missing+=e.reset_missing;
        total.recoveries+=e.recovered;
        if(e.injected)total.recovered_tick=e.due;
        total.late_over_ms+=e.consumed_ms>budget.count()+1;
        total.late_over_hop+=e.consumed_ms>budget.count()+step.count();
        streaks.add(e);current.add(e);
        if(e.memory_pressure)total.pressured.add(e);
      }
    }
    total.enhanced+=current.enhanced;total.fallback+=current.fallback;
    total.missing+=current.missing;total.delivered+=current.size();
    total.longest=std::max(total.longest,streaks.longest);
    total.longest_unenhanced=std::max(total.longest_unenhanced,streaks.longest_unenhanced);
    auto& reported=final?streaks:current;
    std::vector<double> r,c;
    if(final){
      // The caller joins the consumer before this all-run reduction.
      r=ready;c.reserve(deliveries.size());
      for(auto& event:deliveries)c.push_back(event.consumed_ms);
    }else{
      r.assign(total.window.begin()+old_ready,total.window.end());
      c.assign(total.consumption_window.begin()+old_read,total.consumption_window.end());
    }
    if(!reported.size() && r.empty())return nil;
    const double p=Totals::p99(r),q=Totals::p99(c);
    const auto id=stream->id();
    if(!r.empty() && (!total.worst_ready_id||p>total.worst_ready)){
      total.worst_ready=p;total.worst_ready_id=id;
    }
    if(!c.empty() && (!total.worst_consume_id||q>total.worst_consume)){
      total.worst_consume=q;total.worst_consume_id=id;
    }
    if(reported.size() && (!total.lowest_id||reported.pct()<total.lowest)){
      total.lowest=reported.pct();total.lowest_id=id;
    }
    return @{@"id":@(id),@"frames":@(reported.size()),@"enhanced":@(reported.enhanced),
      @"fallback":@(reported.fallback),@"missing":@(reported.missing),@"observed":@(r.size()),
      @"p99_ms":@(p),@"consume_p99_ms":@(q),@"enhanced_pct":@(reported.pct()),
      @"longest_fallback":@(reported.longest),@"longest_unenhanced":@(reported.longest_unenhanced),
      @"resets":@(stream_resets),@"dropped_input":@(stream_dropped)};
  }
};

// Separate from the copy probe: this thread has no access to the router.
// "bytes" is the logical payload of completed copies in both directions.
// No physical DRAM traffic or cache misses are inferred from that counter.
class MemoryPulse {
  static constexpr std::size_t half=32*1024*1024, chunk=1024*1024;
  std::mutex mutex;
  std::condition_variable changed;
  std::atomic_uint requested{0};
  std::atomic_uint64_t copied{0};
  std::atomic_bool allocated{false},failed{false};
  Time since{};
  double elapsed=0;
  std::jthread worker;

  void work(std::stop_token token){
    unsigned last=0;
    while(!token.stop_requested()){
      {
        std::unique_lock guard(mutex);
        changed.wait(guard,[&]{return token.stop_requested()||requested.load()!=last;});
        if(token.stop_requested())break;
        last=requested.load();
      }
      // Reserve and fault in the working set off the audio/control threads.
      std::unique_ptr<unsigned char[]> arena(new(std::nothrow) unsigned char[bytes]);
      if(!arena){failed=true;return;}
      allocated=true;
      for(std::size_t offset=0;offset<bytes && !token.stop_requested();offset+=chunk)
        std::memset(arena.get()+offset,int(offset/chunk),chunk);
      auto* volatile transfer=&std::memcpy;
      if(!token.stop_requested()){
        {
          std::lock_guard guard(mutex);
          since=Clock::now();
          active=true;
        }
        auto end=since+3s;
        auto* from=arena.get();
        auto* to=from+half;
        std::size_t pos=0;
        while(!token.stop_requested()){
          const auto now=Clock::now();
          const auto stamp=requested.load(std::memory_order_relaxed);
          if(stamp!=last){last=stamp;end=now+3s;}
          if(now>=end)break;
          transfer(to+pos,from+pos,chunk);
          copied.fetch_add(chunk,std::memory_order_relaxed);
          pos+=chunk;
          if(pos==half){pos=0;std::swap(from,to);}
        }
        std::lock_guard guard(mutex);
        active=false;
        elapsed+=ms(since,Clock::now());
      }
      arena.reset();
      allocated=false;
    }
  }
 public:
  static constexpr std::size_t bytes=2*half;
  std::atomic_bool active{false};
  struct Sample {bool active;unsigned requests;uint64_t copied;double elapsed;bool allocated;};
  MemoryPulse(){worker=std::jthread([this](std::stop_token token){work(token);});}
  ~MemoryPulse(){stop();}
  void trigger(unsigned count){
    {std::lock_guard guard(mutex);requested=count;}
    changed.notify_one();
  }
  void stop(){
    if(worker.joinable()){
      {std::lock_guard guard(mutex);worker.request_stop();}
      changed.notify_one();
      worker.join();
    }
  }
  Sample sample(){
    check(!failed.load(),"无法分配访存实验工作区");
    std::lock_guard guard(mutex);
    return {active.load(),requested.load(),copied.load(),elapsed+(active?ms(since,Clock::now()):0.),
            allocated.load()};
  }
};

NSString* thermalState() {
  switch(NSProcessInfo.processInfo.thermalState) {
    case NSProcessInfoThermalStateNominal:return @"nominal";
    case NSProcessInfoThermalStateFair:return @"fair";
    case NSProcessInfoThermalStateSerious:return @"serious";
    case NSProcessInfoThermalStateCritical:return @"critical";
    default:return @"unknown";
  }
}

// A local throughput proxy, not a hardware DRAM utilization counter. Calibrate
// before audio starts. All periodic copies are on a separate control thread.
class PressureMonitor {
  static constexpr size_t chunk=1024*1024, bytes=16*chunk;
  std::vector<unsigned char> from, to;
  std::atomic<double> speed{0};
  std::atomic_bool loaded{false};
  size_t pos=0;
  std::jthread monitor;
  double sample() {
    auto t=Clock::now();
    // Call through a volatile function pointer so the transfer cannot be
    // optimized to a read of the single byte used by the control loop.
    auto* volatile copy=&std::memcpy;
    copy(to.data()+pos,from.data()+pos,chunk);
    auto elapsed=std::max(1e-6,ms(t,Clock::now()));
    pos=(pos+chunk)%bytes;
    return 2.*chunk/elapsed/1e6;
  }
 public:
  double reference=0;
  explicit PressureMonitor(std::shared_ptr<ProjectionRouter> router)
      :from(bytes,53),to(bytes,0) {
    // Calibrate the same graph against actual simultaneous memory traffic.
    {
      std::atomic_bool active=false;
      std::jthread writer([&](std::stop_token stop){
        while(!stop.stop_requested()){sample();active=true;}
      });
      while(!active.load())std::this_thread::yield();
      router->calibrate(ProjectionLoad::Streaming);
    }
    // Use the same thread, working set, traversal and cadence for reference
    // and observation. A tight burst on the setup thread is not comparable.
    std::promise<void> ready;
    auto init=ready.get_future();
    monitor=std::jthread([this,router=std::move(router),started=std::move(ready)](std::stop_token stop) mutable {
      unsigned slow=0,healthy=0;
      std::array<double,7> baseline{};
      size_t n=0;
      while(!stop.stop_requested()){
        std::this_thread::sleep_for(100ms);
        std::array<double,3> a{sample(),sample(),sample()};
        std::sort(a.begin(),a.end());
        speed=a[1];
        if(n<baseline.size()){
          baseline[n++]=a[1];
          if(n==baseline.size()){
            std::sort(baseline.begin(),baseline.end());
            reference=baseline[baseline.size()/2];
            started.set_value();
          }
          continue;
        }
        slow=a[1]<reference*.65?slow+1:0;
        healthy=a[1]>reference*.8?healthy+1:0;
        if(slow>=2)loaded=true;
        if(healthy>=3)loaded=false;
        router->set_load(loaded?ProjectionLoad::Streaming:ProjectionLoad::Alone);
      }
    });
    init.get();
  }
  ~PressureMonitor(){monitor.request_stop();monitor.join();}
  double measured() const {return speed.load();}
  bool throttled() const {return loaded.load();}
};

int scripted_demand(int tick) {
  return tick<300?4:tick<600?16:tick<900?32:tick<1300?48:tick<1600?32:tick<1800?16:4;
}

// The consumer advances on absolute deadlines, independently of producer
// wakeups, WebKit rendering and the controller's 100 ms observation cadence.
// Only the producer may wait at an observation boundary. It never holds a
// stream lock while waiting for this watermark.
struct PlaybackClock {
  std::mutex mutex;
  std::condition_variable changed;
  int complete=-1;
  std::exception_ptr error;
  std::atomic_bool input_closed=false;
  std::jthread thread;
  PlaybackClock(std::array<Call,capacity>& calls,Time origin) {
    thread=std::jthread([this,&calls,origin](std::stop_token stop){
      try {
        for(int tick=0;!stop.stop_requested();++tick){
          std::this_thread::sleep_until(origin+step*tick);
          bool drained=input_closed.load(std::memory_order_acquire);
          for(auto& c:calls){
            std::lock_guard guard(c.io);
            c.retire(tick,origin);
            if(c.begin>=0)drained=false;
          }
          {
            std::lock_guard guard(mutex);
            complete=tick;
          }
          changed.notify_one();
          if(tick>=experiment_ticks-1+playback_lag && drained)return;
          check(tick<experiment_ticks+300,"消费线程未能在 3 秒内排空所有会话");
        }
      }catch(...){
        {std::lock_guard guard(mutex);error=std::current_exception();}
        changed.notify_one();
      }
    });
  }
  void await(int tick) {
    std::unique_lock guard(mutex);
    changed.wait(guard,[&]{return complete>=tick||error;});
    if(error)std::rethrow_exception(error);
  }
  void finish(){
    input_closed.store(true,std::memory_order_release);
    thread.join();
    if(error)std::rethrow_exception(error);
  }
};
} // namespace

NSDictionary* VoiceFlowElastic(VoiceFlowLoad& controls, void (^progress)(NSDictionary*)) {
  try {
    const auto baseline=Footprint::read();
    auto stop=[&] { if (controls.stop.load()) throw Cancelled{}; };
    const auto model=HushModel::load(resource(@"model.tar.gz"));
    const auto loaded=Footprint::read();
    auto a=read_wav_mono16(resource(@"hush-demo-target.wav"));
    auto b=read_wav_mono16(resource(@"hush-demo-background.wav"));
    check(a.size()>=steps*hop && b.size()>=steps*hop && energy(a)>1e-10 && energy(b)>1e-10,
          "演示音频无效");
    auto router=std::make_shared<ProjectionRouter>(model);
    PressureMonitor pressure_monitor(router);
    MemoryPulse memory_pulse;
    auto cpu=std::make_shared<PlannedCPU>(router);
    const auto preflight=Background::preflight(model,*cpu,a);
    stop();
    // Background work has its own CPU context so projection counters cover
    // the foreground only. The outer stream scheduler hosts the recurrent
    // chain on CPU; the router places its stateless DF projection + tanh.
    auto bg_cpu=std::make_shared<PlannedCPU>();
    Background bg(model,*bg_cpu,b);
    RuntimeOptions opts;
    opts.online_costs=true;
    opts.cpu_workers=4;
    opts.max_streams=capacity;
    opts.policy=RoutingPolicy::CPUOnly;
    RecoveryTrial trial;
    trial.mode=controls.recovery_mode;
    check(trial.mode>=0 && trial.mode<=2 && (!trial.mode || !controls.inject_gap),"恢复实验参数不兼容");
    VoiceRuntime engine(cpu,nullptr,Background::calibrate(model,*bg_cpu,b),opts);
    std::array<Call,capacity> calls;
    std::vector<Audio> inputs;
    inputs.reserve(capacity);
    auto lane=engine.background();
    StreamOptions options;
    options.route_deadlines=true;
    options.late=LateAction::AlignedInput;
    for (int j=0;j<capacity;++j) {
      stop();
      auto x=j%2 ? b : a, y=j%2 ? a : b;
      std::rotate(x.begin(),x.begin()+j*7013%x.size(),x.end());
      std::rotate(y.begin(),y.begin()+j*3931%y.size(),y.end());
      inputs.push_back(Signal(x,y,experiment_ticks*hop).mix);
      auto opt=options;
      auto* experiment=(j==0 && trial.mode)?&trial:nullptr;
      calls[j].trial=experiment;
      calls[j].pressure_active=&memory_pulse.active;
      opt.fast_catch_up=experiment && trial.mode==2;
      calls[j].stream=engine.open({"hush/1",[&model,experiment](const Backend& backend) {
        Chain nodes;
        if(experiment)nodes.emplace_back(std::make_unique<RecoveryNode>(model,backend,*experiment));
        else nodes.emplace_back(std::make_unique<Hush>(model,backend,true));
        return nodes;
      }},opt);
    }

    // Admission controls live work. Standby sessions are primed once; their
    // first real frame always starts a fresh epoch, including after a rejoin.
    const auto warm_start=Clock::now();
    std::array<float,6*hop> silence{};
    for (auto& call:calls) check(call.offer({0,silence})==Push::Accepted,"预热输入未接纳");
    for (auto& call:calls) check(call.stream->wait(5s),"预热超时");
    const auto warm_ms=ms(warm_start,Clock::now());
    const auto warmed=Footprint::read();
    auto memory=warmed,peak=warmed;
    router->clear_totals();
    VoiceAdmission admission(4,capacity);
    Totals total;
    total.elapsed.reserve(experiment_ticks*capacity);
    total.consumption.reserve(experiment_ticks*capacity);
    total.window.reserve(64*capacity);
    total.consumption_window.reserve(64*capacity);
    int admitted=0,peak_admitted=0,peak_requested=0,due=0,pressure_until=0;
    unsigned pressure_id=0,memory_pressure_id=0;
    int queue=0,requested=0;
    std::size_t lastMiss=0;
    double rolling=0,rolling_read=0,forecast=0;
    bool pressure=false,rotate=false;
    NSString* reason=@"准备就绪";
    NSString* device=deviceName();
    NSMutableArray* points=[NSMutableArray arrayWithCapacity:200];
    NSMutableArray* rows=[NSMutableArray arrayWithCapacity:capacity];
    const auto origin=Clock::now()+25ms;
    bg.previous=origin;
    bg.cutoff=origin+step*(experiment_ticks-1)+budget;
    const Usage before=usage();
    PlaybackClock playback(calls,origin);
    auto harvest=[&](int tick,bool final) {
      total.begin_window();
      rows=[NSMutableArray arrayWithCapacity:capacity];
      for(auto& call:calls) {
        if(auto* row=call.harvest(total,tick,final))[rows addObject:row];
      }
      total.elapsed.insert(total.elapsed.end(),total.window.begin(),total.window.end());
      total.consumption.insert(total.consumption.end(),total.consumption_window.begin(),total.consumption_window.end());
      if(!final){
        rolling=Totals::p99(total.window);
        rolling_read=Totals::p99(total.consumption_window);
      }
      memory=Footprint::read();
      peak.bytes=std::max(peak.bytes,memory.bytes);
      peak.rss=std::max(peak.rss,memory.rss);
    };
    auto snapshot=[&](int tick, bool final) {
      const auto now=usage();
      const auto rt=router->totals();
      const auto pulse=memory_pulse.sample();
      const double duration=total.submitted*.01;
      const double cost=(now.user-before.user+now.system-before.system)/std::max(.01,duration);
      return @{@"type":final?@"done":@"progress",@"ok":@YES,@"device":device,
        @"second":@(tick*.01),@"requested":@(requested),@"admitted":@(admitted),
        @"deferred":@(requested-admitted),@"workers":@(engine.active_cpu_workers()),@"max_workers":@4,
        @"clock_model":@"independent_producer_consumer",@"consume_p99_ms":@(rolling_read),
        @"max_stream_p99_ms":@(total.worst_ready),@"worst_ready_stream":@(total.worst_ready_id),
        @"max_stream_consume_p99_ms":@(total.worst_consume),@"worst_consume_stream":@(total.worst_consume_id),
        @"min_stream_enhanced_pct":@(total.lowest),@"lowest_enhanced_stream":@(total.lowest_id),
        @"longest_fallback":@(total.longest),@"longest_unenhanced":@(total.longest_unenhanced),
        @"consume_over_1ms":@(total.late_over_ms),@"consume_over_10ms":@(total.late_over_hop),
        @"memory_footprint_bytes":@(memory.bytes),@"memory_peak_footprint_bytes":@(peak.bytes),
        @"memory_rss_bytes":@(memory.rss),@"background_longest_no_progress_ms":@(bg.no_progress_ms(Clock::now())),
        @"streams":rows,
        @"p99_ms":@(rolling),@"queue":@(queue),@"enhanced":@(total.enhanced),
        @"fallback":@(total.fallback),@"missing":@(total.missing),@"frames":@(total.delivered),
        @"submitted":@(total.submitted),@"background_completed":@(bg.completed.load()),
        @"planned":@(total.submitted+total.dropped_input),
        @"observed_frames":@(total.elapsed.size()+total.state_only+total.window_repairs),
        @"ready_observations":@(total.elapsed.size()),@"state_only":@(total.state_only),
        @"window_repairs":@(total.window_repairs),
        @"resets":@(total.resets),@"discarded":@(total.discarded),@"dropped_input":@(total.dropped_input),
        @"reset_missing":@(total.reset_missing),@"recoveries":@(total.recoveries),
        @"queue_full":@(total.queue_full),@"queue_busy":@(total.queue_busy),
        @"injected_gaps":@(total.injected_gaps),@"injected_tick":@(total.injected_tick),
        @"recovered_tick":@(total.recovered_tick),
        @"background_submitted":@(bg.dispatched),@"background_due":@(due),
        @"pressure":@(pressure),@"reason":reason,@"cpu_ms_per_audio_s":@(cost),
        @"forecast_us":@(forecast),
        @"projection_routes":@[@(rt.routes[0]),@(rt.routes[1]),@(rt.routes[2]),@(rt.routes[3])],
        @"projection_degraded":@(rt.degraded),@"projection_switches":@(rt.switches),
        @"projection_policy":rotate?@"round_robin":@"auto",
        @"copy_probe_gb_s":@(pressure_monitor.measured()),
        @"copy_baseline_gb_s":@(pressure_monitor.reference),
        @"copy_pressure":@(pressure_monitor.throttled()),
        @"memory_pressure":@(pulse.active),@"memory_pressure_requests":@(pulse.requests),
        @"memory_pressure_read_bytes":@(pulse.copied),@"memory_pressure_write_bytes":@(pulse.copied),
        @"memory_pressure_bytes":@(2*pulse.copied),@"memory_pressure_ms":@(pulse.elapsed),
        @"memory_pressure_allocated_bytes":@(pulse.allocated?MemoryPulse::bytes:0),
        @"thermal_state":thermalState(),@"memory_pressure_frames":@(total.pressured.size()),
        @"memory_pressure_enhanced":@(total.pressured.enhanced),
        @"memory_pressure_fallback":@(total.pressured.fallback),
        @"memory_pressure_missing":@(total.pressured.missing),
        @"memory_pressure_enhanced_pct":total.pressured.size()?(id)@(total.pressured.pct()):(id)NSNull.null,
        @"projection_decision_us":@(rt.decisions?rt.decision_us/rt.decisions:0.)};
    };
    for (int tick=0;tick<experiment_ticks;++tick) {
      @autoreleasepool {
        stop();
        std::this_thread::sleep_until(origin+step*tick);
        if (tick%10==0) {
          const auto manual=controls.requested.load();
          requested=manual ? manual : scripted_demand(tick);
          check(requested>0 && requested<=48,"请求数量超出范围");
          const auto stamp=controls.pressure.load();
          const auto memory_request=controls.memory_pressure.load();
          if(memory_request!=memory_pressure_id){
            memory_pressure_id=memory_request;
            memory_pulse.trigger(memory_request);
          }
          if (stamp!=pressure_id) { pressure_id=stamp; pressure_until=tick+300; }
          pressure=(tick>=1000 && tick<1300) || tick<pressure_until;
          rotate=controls.rotate.load();
          router->set_policy(rotate?ProjectionPolicy::RoundRobin:ProjectionPolicy::Automatic);
          forecast=engine.estimate("hush/1").cpu_us;
          const auto misses=total.fallback+total.missing;
          auto decision=admission.update(requested,forecast,rolling,queue,misses>lastMiss);
          lastMiss=misses;
          const int old=static_cast<int>(engine.active_cpu_workers());
          engine.set_active_cpu_workers(controls.fixed_workers?4:decision.workers);
          const auto was=admitted;
          while (admitted>decision.admitted) {
            auto& c=calls[--admitted];
            std::lock_guard guard(c.io);
            c.close(total);
          }
          while (admitted<decision.admitted) {
            auto& c=calls[admitted];
            std::lock_guard guard(c.io);
            if(c.begin>=0)break;
            c.start(tick,origin+tick*step);
            ++admitted;
          }
          peak_admitted=std::max(peak_admitted,admitted);
          peak_requested=std::max(peak_requested,requested);
          if (decision.constrained) reason=@"交付余量不足，保护已接入会话";
          else if (admitted<decision.admitted) reason=@"等待旧代次排空后接入";
          else if (requested>capacity && admitted==capacity) reason=@"达到 32 路上限，其余请求等待";
          else if (was<admitted) reason=@"分批接入，每次最多增加 4 路";
          else if (was>admitted) reason=@"需求下降，排空退出会话";
          else if (decision.workers<old) reason=@"负载稳定，收回一条工作队列";
          else if (decision.workers>old) reason=@"增加 CPU 工作队列";
          else if (pressure) reason=@"后台加压，每 20 毫秒到达一批";
          else reason=@"按预测耗时保留前台余量";
        }
        if (tick%(pressure?2:10)==0) ++due;
        if (bg.dispatched<due) bg.submit(*lane);
        for (int j=0;j<admitted;++j) {
          auto& call=calls[j];
          const bool inject=controls.inject_gap && j==0 && tick>=150 && !total.injected_gaps;
          // Inject after the current due interval, with no slot lock held.
          if(inject)playback.await(tick);
          std::lock_guard guard(call.io);
          call.submit(tick,inputs[j].data()+tick*hop,total,inject);
        }
        if (tick%10==9) {
          playback.await(tick);
          harvest(tick,false);
          queue=0;
          for (int j=0;j<admitted;++j){
            std::lock_guard guard(calls[j].io);
            queue=std::max(queue,int(calls[j].stream->metrics().processing.queued));
          }
          total.high_water=std::max(queue,total.high_water);
          auto row=snapshot(tick+1,false);
          [points addObject:row];
          if (progress) progress(row);
        }
      }
    }
    for(int j=0;j<admitted;++j) {
      std::lock_guard guard(calls[j].io);
      calls[j].close(total);
    }
    playback.finish();
    memory_pulse.stop();
    while (bg.dispatched<due) {
      stop();
      lane->wait();
      check(bg.submit(*lane),"后台未能完成排尾");
    }
    lane->wait();
    harvest(experiment_ticks+playback_lag,true);
    check(total.submitted && total.elapsed.size()+total.state_only+total.window_repairs+total.discarded==total.submitted &&
          total.consumption.size()==total.delivered &&
          total.submitted+total.dropped_input==total.delivered &&
          total.resets==total.queue_full+total.queue_busy+total.injected_gaps &&
          total.reset_missing>=total.dropped_input &&
          total.delivered==total.enhanced+total.fallback+total.missing &&
          lane->completed()==std::size_t(due) && bg.completed.load()==due,
          "前台或后台工作量不一致");
    if (controls.inject_gap)
      check(total.injected_gaps==1 && total.recovered_tick>total.injected_tick+3,
            "注入断点后未观察到新代次按时增强");
    NSMutableDictionary* result=[snapshot(experiment_ticks,true) mutableCopy];
    result[@"all_p99_ms"]=@(Totals::p99(total.elapsed));
    result[@"all_consume_p99_ms"]=@(Totals::p99(total.consumption));
    result[@"budget_ms"]=@(budget.count());
    result[@"window_scope"]=@"per-window stream statistics; cumulative counters; final streams cover the full run";
    std::size_t weights=0,pools=0,ready_records=0,delivery_records=0;
    NSMutableArray* pool_peaks=[NSMutableArray arrayWithCapacity:capacity];
    for(const auto* g:{&model.encoder,&model.erb_decoder,&model.df_decoder})
      for(const auto& w:g->initializers)weights+=w.values.size()*sizeof(float);
    for(auto& c:calls){
      check(c.begin<0 && c.deliveries.size()==c.streaks.size(),"退出会话还有未交付帧");
      const auto peak_bytes=c.stream->metrics().processing.workspace_peak;
      pools+=peak_bytes;
      [pool_peaks addObject:@{@"id":@(c.stream->id()),@"peak_bytes":@(peak_bytes)}];
      ready_records+=c.ready.capacity()*sizeof(double);
      delivery_records+=c.deliveries.capacity()*sizeof(DeliveryRecord);
    }
    const auto aggregate_records=(total.elapsed.capacity()+total.consumption.capacity()+total.window.capacity()+
                                  total.consumption_window.capacity())*sizeof(double);
    const auto records=ready_records+delivery_records+aggregate_records;
    const auto prepared=HushPlan::compile(model);
    const auto ws=prepared?prepared->workspace_bytes():0;
    // Payload estimates for this matched 16 kHz plan. The three workspace
    // components below overlap workspace_bytes(); never add it a second time.
    const auto& cfg=model.config;
    const auto bins=cfg.fft_size/2+1, bank=bins*cfg.erb_bands*sizeof(float);
    const auto overlap=(cfg.fft_size-cfg.hop_size)*sizeof(float);
    const auto read_slots=options.observation_capacity?options.observation_capacity:options.capacity;
    const auto windows_erb=ws?96*sizeof(float):0;
    const auto windows_spec=ws?384*sizeof(float):0;
    const auto recurrent=ws?2*5*256*sizeof(float):0;
    const auto scratch=ws?(2048+1024+640+128)*sizeof(float):0;
    const auto trace_bytes=read_slots*capacity*sizeof(Result);
    NSDictionary* persistent=@{
      @"analysis_overlap":@(overlap),@"erb_normalization":@(cfg.erb_bands*sizeof(float)),
      @"df_normalization":@(cfg.df_bins*sizeof(float)),
      @"df_spectrum_history":@((cfg.df_order-1)*cfg.df_bins*2*sizeof(float)),
      @"synthesis_overlap":@(overlap),@"previous_pcm":@(sizeof(PCM)),
      @"speech_guard":@(sizeof(SpeechGuard)),@"plan_erb_window":@(windows_erb),
      @"plan_spec_window":@(windows_spec),@"plan_gru_state_banks":@(recurrent),
      @"erb_band_widths":@(cfg.erb_bands*sizeof(std::size_t)),
      @"erb_filterbank":@(bank),@"erb_inverse_filterbank":@(bank),
      @"input_queue_pcm":@(options.capacity*sizeof(PCM)),@"partial_pcm":@(sizeof(PCM)),
      @"aligned_raw_pcm":@(options.capacity*sizeof(PCM)),
      @"delivery_result_slots":@(options.capacity*sizeof(std::optional<Result>)),
      @"completion_slots":@(read_slots*sizeof(Result))};
    std::size_t persistent_payload=0;
    for(NSNumber* field in persistent.allValues)persistent_payload+=field.unsignedLongLongValue;
    NSDictionary* per_stream=@{@"persistent":persistent,
      @"persistent_payload_bytes":@(persistent_payload),
      @"temporary":@{@"plan_scratch_bytes":@(scratch),@"foreground_pool_peaks":pool_peaks},
      @"static_workspace_bytes":@(ws),
      @"static_workspace_metadata_padding_bytes":@(ws-windows_erb-windows_spec-recurrent-scratch),
      @"shared_projection_optional_payload_bytes":@(2*256*sizeof(float)),
      @"slots_provisioned":@(capacity)};
    NSDictionary* trace=@{@"runtime_trace_slots":@(read_slots*capacity),
      @"runtime_trace_ring_bytes":@(trace_bytes),@"ready_history_bytes":@(ready_records),
      @"delivery_history_bytes":@(delivery_records),@"aggregate_buffers_bytes":@(aggregate_records),
      @"total_buffer_capacity_bytes":@(trace_bytes+records),@"timeline_windows":@(points.count)};
    result[@"memory"]=@{@"units":@"bytes",@"baseline_footprint":@(baseline.bytes),
      @"per_stream":per_stream,@"trace":trace,
      @"unattributed":@[@"system_libraries",@"device_drivers_and_device_residency",
                         @"allocator_and_container_overhead",@"thread_stacks",@"objc_timeline_and_webkit"],
      @"estimate_scope":@"Matched Hush payload sizes. Static workspace overlaps plan windows, GRU and scratch. Pool figures are nonconcurrent high-water marks. Process footprint is independently sampled.",
      @"memory_pressure_working_set_bytes":@(memory_pressure_id?MemoryPulse::bytes:0),
      @"model_loaded_footprint":@(loaded.bytes),@"after_warmup_footprint":@(warmed.bytes),
      @"end_footprint":@(memory.bytes),@"sampled_peak_footprint":@(peak.bytes),@"sampled_peak_rss":@(peak.rss),
      @"growth_after_warmup":@(static_cast<int64_t>(memory.bytes)-static_cast<int64_t>(warmed.bytes)),
      @"shared_initializer_bytes":@(weights),@"plan_workspace_bytes_per_stream":@(ws),
      @"all_plan_workspace_bytes":@(ws*capacity),@"sum_foreground_pool_peaks":@(pools),
      @"background_pool_peak":@(bg.pool.peak_bytes()),@"aligned_input_capacity_bytes":@(sizeof(PCM)*options.capacity*capacity),
      @"trace_ring_capacity_bytes":@(trace_bytes),
      @"recorder_capacity_bytes":@(records),@"source_mix_bytes":@(sizeof(float)*capacity*experiment_ticks*hop),
      @"pressure_probe_bytes":@(32*1024*1024),@"recording_pcm_bytes":@0};
    result[@"duration_s"]=@20;
    result[@"peak_admitted"]=@(peak_admitted);
    result[@"peak_requested"]=@(peak_requested);
    result[@"background_by_last_deadline"]=@(bg.on_time);
    result[@"peak_sampled_queue"]=@(total.high_water);
    result[@"warmup_ms"]=@(warm_ms);
    result[@"preflight_max_error"]=@(preflight);
    result[@"backend"]=@"cpu-planned+df-router";
    result[@"fixed_workers"]=@(controls.fixed_workers);
    result[@"timeline"]=points;
    if(trial.mode) result[@"recovery"]=trial.report(model,inputs[0],total.state_only,total.window_repairs,
                                                   calls[0].stream_resets);
    result[@"message"]=total.resets ? @"已排空全部交付时刻，断点和缺失已单独记录。" :
                                      @"所有已接入会话均已排空";
    return result;
  } catch (const Cancelled&) {
    return @{@"type":@"cancelled",@"ok":@NO,@"message":@"已停止本轮实测"};
  } catch (const std::exception& e) {
    return @{@"type":@"error",@"ok":@NO,@"message":@(e.what())};
  }
}
