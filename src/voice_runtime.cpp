#include "runtime/voice_runtime.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <future>
#include <thread>
#include <unordered_map>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace runtime::voiceflow {
namespace {
Time origin(Time requested) {
  return requested == Time{} ? Clock::now() : requested;
}

std::size_t slots(const RuntimeOptions& options) {
  if (options.deadline_guard < std::chrono::microseconds::zero())
    throw std::invalid_argument("negative deadline guard");
  if (!options.max_streams || options.max_streams > 4096 || options.max_background > 4096)
    throw std::invalid_argument("invalid stream or background capacity");
  // At most one task per open handle. Background admission cannot consume
  // the foreground's reserved slots, even when every stream has work.
  return options.max_streams + options.max_background;
}

RoutingPolicy resolve(const Backend* metal, RoutingPolicy policy) {
  if (!metal && policy == RoutingPolicy::MetalOnly)
    throw std::invalid_argument("MetalOnly requires a Metal backend");
  return metal ? policy : RoutingPolicy::CPUOnly;
}
}  // namespace

struct VoiceRuntime::Resources {
  const std::shared_ptr<const Backend> cpu, metal;
  const CostTable costs;
  const RuntimeOptions options;
  ComputeScheduler scheduler;
  std::mutex control;
  std::unordered_map<std::string, std::size_t> streams;
  std::uint64_t sequence = 0;
  std::size_t foreground = 0, background = 0;

  Resources(std::shared_ptr<const Backend> host, std::shared_ptr<const Backend> gpu,
            CostTable table, RuntimeOptions limits)
      : cpu(std::move(host)), metal(std::move(gpu)), costs(std::move(table)), options(limits),
        scheduler(costs, resolve(metal.get(), limits.policy), slots(limits), limits.cpu_workers, limits.online_costs) {
    if (!cpu) throw std::invalid_argument("a CPU backend is required");
  }

  // Reserve one step for every open foreground stream. Idle but open
  // handles count too. Re-evaluate after every slice, including a load change.
  double slice_budget(std::chrono::microseconds quantum) {
    std::lock_guard lock(control);
    double total = 0, longest = 0;
    for (const auto& [signature, count] : streams) {
      const auto cost = scheduler.estimate(signature).cpu_us;
      total += count * cost;
      longest = std::max(longest, cost);
    }
    const double reserve = std::max(longest, total / scheduler.active_cpu_workers());
    return std::max(0., double(quantum.count()) - options.deadline_guard.count() - reserve);
  }

  // This member is destroyed last in each child, after all callbacks have
  // stopped. Failed construction also releases the reservation.
  struct Lease {
    std::shared_ptr<Resources> owner;
    const bool auxiliary;
    std::uint64_t id;

    const std::string signature;
    Lease(std::shared_ptr<Resources> resources, bool bg, std::string key = {})
        : owner(std::move(resources)), auxiliary(bg), signature(std::move(key)) {
      std::lock_guard lock(owner->control);
      auto& count = bg ? owner->background : owner->foreground;
      const auto limit = bg ? owner->options.max_background : owner->options.max_streams;
      if (count >= limit) throw std::length_error("runtime handle capacity reached");
      if (!auxiliary) {
        if (!owner->costs.contains(signature)) throw std::invalid_argument("unregistered pipeline");
        ++owner->streams[signature];
      }
      id = ++owner->sequence;
      ++count;
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
      std::lock_guard lock(owner->control);
      if (!auxiliary) {
        auto it = owner->streams.find(signature);
        if (!--it->second) owner->streams.erase(it);
      }
      --(auxiliary ? owner->background : owner->foreground);
    }
  };
};

struct VoiceStream::Impl {
  struct Entry {
    PCM raw{};
    std::optional<Result> result;
  };

  VoiceRuntime::Resources::Lease lease;
  Pipeline factory;
  StreamOptions config;
  PipelinePlan plan;
  std::unique_ptr<StreamSession> session;
  StreamMetrics stats;
  std::vector<Entry> pending;
  std::vector<Result> traces;
  std::size_t trace_head = 0, trace_count = 0;
  bool sealed = false;
  bool minimize_cpu = false;

  Impl(std::shared_ptr<VoiceRuntime::Resources> owner, Pipeline pipeline, StreamOptions options)
      : lease(std::move(owner), false, pipeline.signature), factory(std::move(pipeline)), config(options) {
    auto& runtime = *lease.owner;
    if (!factory.create)
      throw std::invalid_argument("expected a registered cost signature and a node factory");
    auto nodes = factory.create(*runtime.cpu);
    plan = compile_plan(nodes);
    if (config.capacity < 2 || config.capacity > 4096 || config.capacity <= plan.delay_steps ||
        config.budget <= hop_period * static_cast<int>(plan.delay_steps) ||
        config.budget > hop_period * static_cast<int>(config.capacity))
      throw std::invalid_argument("budget must cover pipeline delay and fit the delivery window");
    // A CPU-only signature has no route choice and needs no selection guard.
    minimize_cpu = runtime.metal && runtime.costs.at(factory.signature).metal_eligible &&
                   runtime.options.policy == RoutingPolicy::MinimizeCPU;
    if (minimize_cpu &&
        runtime.options.deadline_guard >= config.budget - hop_period * static_cast<int>(plan.delay_steps))
      throw std::invalid_argument("deadline guard consumes the processing budget");
    pending.resize(config.capacity);
    if(config.observation_capacity && (config.observation_capacity<config.capacity || config.observation_capacity>4096))
      throw std::invalid_argument("invalid observation buffer capacity");
    traces.resize(config.observation_capacity?config.observation_capacity:config.capacity);
    session = std::make_unique<StreamSession>(
        lease.id, std::move(nodes), runtime.scheduler, *runtime.cpu,
        runtime.metal ? *runtime.metal : *runtime.cpu, factory.signature, config.capacity, config.first_sample, config.observation_capacity);
    config.first_release = origin(config.first_release);
    stats.epoch = 1;
  }

  // The delivery ledger and the trace ring are independent. A stopped
  // trace reader must never delay, change or duplicate audio delivery.
  void collect() {
    Result result;
    for (std::size_t n = 0; n < pending.size() && session->poll(result); ++n) {
      if (result.key.stream != lease.id || result.key.epoch != stats.epoch ||
          result.key.sample < config.first_sample) continue;
      const auto offset = result.key.sample - config.first_sample;
      if (offset % hop || offset >= stats.submitted_samples) continue;
      const auto index = offset / hop;
      if (index < stats.delivered) {
        ++stats.late_results;
      } else {
        pending[index % pending.size()].result = result;
      }
      if (trace_count == traces.size()) {
        trace_head = (trace_head + 1) % traces.size();
        --trace_count;
        ++stats.trace_dropped;
      }
      traces[(trace_head + trace_count++) % traces.size()] = result;
    }
  }

  Time deadline(std::size_t index) const {
    return config.first_release + config.budget + hop_period * static_cast<std::int64_t>(index);
  }
};

VoiceStream::VoiceStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VoiceStream::~VoiceStream() = default;
std::uint64_t VoiceStream::id() const { return impl_->lease.id; }
PipelinePlan VoiceStream::plan() const { return impl_->plan; }

Push VoiceStream::push(AudioBlock block) {
  auto& s = *impl_;
  if (s.sealed) return Push::Closed;
  const auto offset = s.stats.submitted_samples;
  if (block.start_sample != s.config.first_sample + offset ||
      block.samples.size() > std::numeric_limits<std::uint64_t>::max() - block.start_sample)
    return Push::OutOfOrder;
  const std::size_t held = offset - s.stats.delivered * hop;
  if (block.samples.size() > s.pending.size() * hop - held) {
    ++s.stats.window_full;
    return Push::Full;
  }
  const auto& options = s.lease.owner->options;
  std::optional<Time> deadline;
  if (s.minimize_cpu || s.config.route_deadlines)
    deadline = s.deadline(offset / hop) - options.deadline_guard;
  std::optional<Time> expiration;
  if (s.config.fast_catch_up) expiration = s.deadline(offset / hop);
  const auto status = s.session->submit(block, deadline, expiration);
  if (status != Push::Accepted) return status;
  if (s.config.late == LateAction::AlignedInput) {
    auto position = offset;
    while (!block.samples.empty()) {
      auto& raw = s.pending[(position / hop) % s.pending.size()].raw;
      auto count = std::min(hop - position % hop, block.samples.size());
      std::copy_n(block.samples.begin(), count, raw.begin() + position % hop);
      position += count;
      block.samples = block.samples.subspan(count);
    }
    s.stats.submitted_samples = position;
  } else {
    s.stats.submitted_samples += block.samples.size();
  }
  return Push::Accepted;
}

Push VoiceStream::finish() {
  auto& s = *impl_;
  if (s.sealed) return Push::Closed;
  const auto status = s.session->flush();
  if (status == Push::Accepted) s.sealed = true;
  return status;
}

Read VoiceStream::read(Time now, Packet& packet) {
  auto& s = *impl_;
  s.collect();
  auto& m = s.stats;
  const auto offset = m.delivered * hop;
  if (offset >= m.submitted_samples) return s.sealed ? Read::End : Read::Pending;
  const auto valid = std::min(hop, m.submitted_samples - offset);
  if (valid < hop && !s.sealed) return Read::Pending;
  const auto deadline = s.deadline(m.delivered);
  if (now < deadline) return Read::Pending;
  auto& entry = s.pending[m.delivered % s.pending.size()];
  const Key key{s.lease.id, m.epoch, s.config.first_sample + offset};
  const auto* result = entry.result ? &*entry.result : nullptr;
  if (result && result->ready > deadline) ++m.late_results;
  const auto* raw = s.config.late == LateAction::AlignedInput ? &entry.raw : nullptr;
  packet = {key, valid, deadline, deliver(key, deadline, result, raw)};
  switch (packet.delivery.outcome) {
    case Outcome::Enhanced: ++m.enhanced; break;
    case Outcome::Fallback: ++m.fallback; break;
    case Outcome::Missing: ++m.missing; break;
  }
  ++m.delivered;
  entry = {};
  return Read::Ready;
}

bool VoiceStream::poll_trace(Result& result) {
  auto& s = *impl_;
  if (!s.trace_count) s.collect();
  if (!s.trace_count) return false;
  result = s.traces[s.trace_head];
  s.trace_head = (s.trace_head + 1) % s.traces.size();
  --s.trace_count;
  return true;
}

bool VoiceStream::wait(std::chrono::milliseconds timeout) {
  const bool done = impl_->session->wait(timeout);
  impl_->collect();
  return done;
}

void VoiceStream::reset(Time first_release, std::uint64_t first_sample) {
  auto& s = *impl_;
  const auto next = s.session->reset(first_sample);
  s.config.first_sample = first_sample;
  std::fill(s.pending.begin(), s.pending.end(), Impl::Entry{});
  std::fill(s.traces.begin(), s.traces.end(), Result{});
  s.trace_count = s.trace_head = 0;
  s.stats = {};
  s.stats.epoch = next;
  s.sealed = false;
  s.config.first_release = origin(first_release);
}

StreamMetrics VoiceStream::metrics() const {
  auto result = impl_->stats;
  result.processing = impl_->session->stats();
  return result;
}

struct BackgroundLane::Impl {
  VoiceRuntime::Resources::Lease lease;
  std::future<RouteResult> job;
  RouteObserver observer;
  std::size_t completed = 0;

  // Created only on first use of slicing. Never occupy a compute worker
  // while waiting for a previous slice or submit from inside a callback.
  std::future<void> batch;
  std::mutex mutex;
  std::condition_variable wake;
  std::packaged_task<void()> pending;
  bool closing = false;
  std::thread coordinator;

  explicit Impl(std::shared_ptr<VoiceRuntime::Resources> owner) : lease(std::move(owner), true) {}
  ~Impl() {
    if (job.valid()) job.wait();
    if (coordinator.joinable()) {
      {
        std::lock_guard lock(mutex);
        closing = true;
      }
      wake.notify_one();
      coordinator.join();
    }
  }

  void dispatch(std::packaged_task<void()> task) {
    if (!coordinator.joinable()) {
      coordinator = std::thread([this] {
        for (;;) {
          std::unique_lock lock(mutex);
          wake.wait(lock, [&] { return closing || pending.valid(); });
          if (!pending.valid()) return;
          auto task = std::move(pending);
          lock.unlock();
          task();  // Exceptions are transported to wait(), never retried.
        }
      });
    }
    batch = task.get_future();
    {
      std::lock_guard lock(mutex);
      pending = std::move(task);
    }
    wake.notify_one();
  }

  bool busy() const {
    const auto zero = std::chrono::seconds(0);
    return (job.valid() && job.wait_for(zero) != std::future_status::ready) ||
           (batch.valid() && batch.wait_for(zero) != std::future_status::ready);
  }
};

BackgroundLane::BackgroundLane(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
BackgroundLane::~BackgroundLane() = default;

bool BackgroundLane::try_submit(const std::string& signature,
                                std::function<void(const Backend&)> work, RouteObserver observe) {
  auto& s = *impl_;
  if (!work) throw std::invalid_argument("empty background work");
  if (s.busy()) return false;
  wait();
  auto* resources = s.lease.owner.get();
  s.job = resources->scheduler.submit(s.lease.id, signature,
      [resources, task = std::move(work)](ComputePath path) {
        task(path == ComputePath::CPU ? *resources->cpu : *resources->metal);
      }, {}, true);
  s.observer = std::move(observe);
  return true;
}

bool BackgroundLane::try_submit_sliced(BackgroundBatch plan,
    std::function<void(const Backend&, BackgroundSlice)> work, RouteObserver observe) {
  auto& s = *impl_;
  if (!work || !plan.steps || plan.quantum.count() <= 0)
    throw std::invalid_argument("invalid sliced batch");
  if (s.busy()) return false;
  wait();
  auto& resources = *s.lease.owner;
  for (auto it = plan.signatures.begin(); it != plan.signatures.end(); ++it) {
    if (!resources.costs.contains(*it) || resources.costs.at(*it).metal_eligible ||
        std::find(plan.signatures.begin(), it, *it) != it)
      throw std::invalid_argument("need four distinct CPU-only slice profiles");
  }
  s.dispatch(std::packaged_task<void()>(
      [plan = std::move(plan), work = std::move(work), observe = std::move(observe),
       &resources, id = s.lease.id] {
        auto& scheduler = resources.scheduler;
        for (std::size_t offset = 0; offset < plan.steps;) {
          const double available = resources.slice_budget(plan.quantum);
          std::size_t i = plan.signatures.size()-1;
          while (i && ((std::size_t{1} << i) > plan.steps-offset ||
                       scheduler.estimate(plan.signatures[i]).cpu_us > available)) --i;
          // One step is the indivisible unit, even when no estimate fits.
          const BackgroundSlice slice{offset, std::size_t{1} << i, available};
          auto result = scheduler.submit(id, plan.signatures[i], [&, slice](ComputePath) {
            work(*resources.cpu, slice);
          }, {}, true).get();
          if (observe) observe(result);
          offset += slice.steps;
        }
      }));
  return true;
}

void BackgroundLane::wait() {
  auto& s = *impl_;
  if (s.job.valid()) {
    auto observe = std::move(s.observer);
    auto result = s.job.get();
    ++s.completed;
    if (observe) observe(result);
  } else if (s.batch.valid()) {
    s.batch.get();
    ++s.completed;
  }
}
std::size_t BackgroundLane::completed() const { return impl_->completed; }

VoiceRuntime::VoiceRuntime(std::shared_ptr<const Backend> cpu, std::shared_ptr<const Backend> metal,
                           CostTable costs, RuntimeOptions options)
    : resources_(std::make_shared<Resources>(std::move(cpu), std::move(metal),
                                              std::move(costs), options)) {}

std::unique_ptr<VoiceStream> VoiceRuntime::open(Pipeline pipeline, StreamOptions options) const {
  return std::unique_ptr<VoiceStream>(new VoiceStream(
      std::make_unique<VoiceStream::Impl>(resources_, std::move(pipeline), options)));
}

ServiceCost VoiceRuntime::estimate(const std::string& signature) const {
  return resources_->scheduler.estimate(signature);
}

void VoiceRuntime::set_active_cpu_workers(std::size_t count) {
  resources_->scheduler.set_active_cpu_workers(count);
}

std::size_t VoiceRuntime::active_cpu_workers() const {
  return resources_->scheduler.active_cpu_workers();
}

std::unique_ptr<BackgroundLane> VoiceRuntime::background() const {
  return std::unique_ptr<BackgroundLane>(new BackgroundLane(
      std::make_unique<BackgroundLane::Impl>(resources_)));
}
}  // namespace runtime::voiceflow
