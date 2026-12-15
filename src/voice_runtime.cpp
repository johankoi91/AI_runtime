#include "runtime/voice_runtime.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace runtime::voiceflow {
namespace {
constexpr auto period = std::chrono::milliseconds(10);

Time origin(Time requested) {
  return requested == Time{} ? Clock::now() : requested;
}

std::size_t slots(const RuntimeOptions& options) {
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
  std::uint64_t sequence = 0;
  std::size_t foreground = 0, background = 0;

  Resources(std::shared_ptr<const Backend> host, std::shared_ptr<const Backend> gpu,
            CostTable table, RuntimeOptions limits)
      : cpu(std::move(host)), metal(std::move(gpu)), costs(std::move(table)), options(limits),
        scheduler(costs, resolve(metal.get(), limits.policy), slots(limits), limits.cpu_workers) {
    if (!cpu) throw std::invalid_argument("a CPU backend is required");
  }

  // This member is destroyed last in each child, after all callbacks have
  // stopped. Failed construction also releases the reservation.
  struct Lease {
    std::shared_ptr<Resources> owner;
    const bool auxiliary;
    std::uint64_t id;

    Lease(std::shared_ptr<Resources> resources, bool bg)
        : owner(std::move(resources)), auxiliary(bg) {
      std::lock_guard lock(owner->control);
      auto& count = bg ? owner->background : owner->foreground;
      const auto limit = bg ? owner->options.max_background : owner->options.max_streams;
      if (count >= limit) throw std::length_error("runtime handle capacity reached");
      id = ++owner->sequence;
      ++count;
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
      std::lock_guard lock(owner->control);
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

  Impl(std::shared_ptr<VoiceRuntime::Resources> owner, Pipeline pipeline, StreamOptions options)
      : lease(std::move(owner), false), factory(std::move(pipeline)), config(options) {
    auto& runtime = *lease.owner;
    if (!factory.create || !runtime.costs.contains(factory.signature))
      throw std::invalid_argument("expected a registered cost signature and a node factory");
    auto nodes = factory.create(*runtime.cpu);
    plan = compile_plan(nodes);
    if (config.capacity < 2 || config.capacity > 4096 || config.capacity <= plan.delay_steps ||
        config.budget <= period * static_cast<int>(plan.delay_steps) ||
        config.budget > period * static_cast<int>(config.capacity))
      throw std::invalid_argument("budget must cover pipeline delay and fit the delivery window");
    pending.resize(config.capacity);
    traces.resize(config.capacity);
    session = std::make_unique<StreamSession>(
        lease.id, std::move(nodes), runtime.scheduler, *runtime.cpu,
        runtime.metal ? *runtime.metal : *runtime.cpu, factory.signature, config.capacity, config.first_sample);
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
  const auto status = s.session->submit(block);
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
  const auto deadline = s.config.first_release + s.config.budget +
                        period * static_cast<std::int64_t>(m.delivered);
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
  std::size_t completed = 0;

  explicit Impl(std::shared_ptr<VoiceRuntime::Resources> owner) : lease(std::move(owner), true) {}
  ~Impl() { if (job.valid()) job.wait(); }
};

BackgroundLane::BackgroundLane(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
BackgroundLane::~BackgroundLane() = default;

bool BackgroundLane::try_submit(const std::string& signature,
                                std::function<void(const Backend&)> work) {
  auto& s = *impl_;
  if (!work) throw std::invalid_argument("empty background work");
  if (s.job.valid()) {
    if (s.job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    wait();
  }
  auto* resources = s.lease.owner.get();
  s.job = resources->scheduler.submit(s.lease.id, signature,
      [resources, task = std::move(work)](ComputePath path) {
        task(path == ComputePath::CPU ? *resources->cpu : *resources->metal);
      });
  return true;
}

void BackgroundLane::wait() {
  auto& s = *impl_;
  if (s.job.valid()) {
    s.job.get();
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

std::unique_ptr<BackgroundLane> VoiceRuntime::background() const {
  return std::unique_ptr<BackgroundLane>(new BackgroundLane(
      std::make_unique<BackgroundLane::Impl>(resources_)));
}
}  // namespace runtime::voiceflow
