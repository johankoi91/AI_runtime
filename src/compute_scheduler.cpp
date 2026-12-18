#include "runtime/compute_scheduler.h"

#include <algorithm>
#include <vector>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace runtime {
namespace {
using Clock = std::chrono::steady_clock;
using Instant = Clock::time_point;
double us(Instant from, Instant to) {
  return std::chrono::duration<double, std::micro>(to - from).count();
}
struct History {
  double older, newer;

  // The middle of three samples is insensitive to one isolated stall.
  // Seed both slots with the calibration until real observations arrive.
  double observe(double sample) {
    const auto median = std::clamp(sample, std::min(older, newer), std::max(older, newer));
    older = newer;
    newer = sample;
    return median;
  }
};
struct Profile {
  ServiceCost cost;
  History cpu{cost.cpu_us, cost.cpu_us}, metal{cost.metal_us, cost.metal_us};
  double metal_credit = 0;

  void learn(ComputePath path, double elapsed, bool online) {
    const bool host = path == ComputePath::CPU;
    auto& prediction = host ? cost.cpu_us : cost.metal_us;
    if (online) elapsed = (host ? cpu : metal).observe(elapsed);
    const double sample = std::clamp(elapsed, prediction * 0.5, prediction * 2);
    prediction += (online ? 0.35 : 0.2) * (sample - prediction);
  }
};
struct Job {
  std::uint64_t stream;
  Profile* profile;
  std::function<void(ComputePath)> work;
  std::promise<RouteResult> result;
  Instant submitted, queued;
  RouteResult stats;
  double estimate;
  std::function<bool()> accept_timing;
};
struct Lane {
  std::deque<Job> foreground, background;
  std::condition_variable wake;
  std::thread worker;
  double active_us = 0;
  Instant started{};

  bool empty() const { return foreground.empty() && background.empty(); }

  double backlog(Instant now, bool low_priority) const {
    double estimate = active_us > 0 ? std::max(0.0, active_us - us(started, now)) : 0;
    for (const auto& job : foreground) estimate += job.estimate;
    if (low_priority)
      for (const auto& job : background) estimate += job.estimate;
    return estimate;
  }
};
}  // namespace

struct ComputeScheduler::Impl {
  std::mutex mutex;
  std::vector<Lane> lanes;  // last lane owns the Metal queue
  std::unordered_set<std::uint64_t> busy;
  std::unordered_map<std::string, Profile> profiles;
  const RoutingPolicy policy;
  const std::size_t capacity;
  const bool online_costs;
  std::size_t active_workers;  // Eligible CPU lanes, protected by mutex.
  bool closing = false;
  bool alternate = false;

  Impl(const CostTable& table, RoutingPolicy mode, std::size_t limit, std::size_t workers, bool online)
      : lanes(workers + 1), policy(mode), capacity(limit), online_costs(online),
        active_workers(workers) {
    if (table.empty() || !capacity) throw std::invalid_argument("missing profiles or capacity");
    for (const auto& [key, cost] : table) {
      if (key.empty() || !std::isfinite(cost.cpu_us) || !std::isfinite(cost.metal_us) ||
          cost.cpu_us <= 0 || cost.metal_us <= 0 ||
          !std::isfinite(cost.cpu_process_us) || !std::isfinite(cost.metal_process_us) ||
          cost.cpu_process_us < 0 || cost.metal_process_us < 0 ||
          ((cost.cpu_process_us == 0) != (cost.metal_process_us == 0)))
        throw std::invalid_argument("invalid calibration");
      profiles.emplace(key, Profile{cost});
    }
    try {
      for (auto& lane : lanes) lane.worker = std::thread([this, &lane] { run(lane); });
    } catch (...) {
      stop();
      throw;
    }
  }

  void stop() {
    {
      std::lock_guard lock(mutex);
      closing = true;
    }
    for (auto& lane : lanes) lane.wake.notify_one();
    for (auto& lane : lanes) if (lane.worker.joinable()) lane.worker.join();
  }

  ~Impl() { stop(); }

  Profile& profile_for(const std::string& signature) {
    auto found = profiles.find(signature);
    if (found == profiles.end()) throw std::invalid_argument("uncalibrated task: " + signature);
    return found->second;
  }

  bool select_metal(Profile& p, const ServiceCost& backlog, std::optional<double> remaining) {
    if (!p.cost.metal_eligible) return false;
    const auto cpu = p.cost.cpu_us, metal = p.cost.metal_us;
    switch (policy) {
      case RoutingPolicy::CPUOnly: return false;
      case RoutingPolicy::MetalOnly: return true;
      case RoutingPolicy::FastestIsolated: return metal < cpu;
      case RoutingPolicy::RoundRobin: return std::exchange(alternate, !alternate);
      case RoutingPolicy::Weighted:
        // Split by active service capacity, independent of queue depth.
        p.metal_credit += cpu / (cpu + active_workers * metal);
        if (p.metal_credit < 1) return false;
        p.metal_credit -= 1;
        return true;
      case RoutingPolicy::MinimizeCPU:
        if (remaining && backlog.cpu_us + cpu <= *remaining &&
            backlog.metal_us + metal <= *remaining &&
            p.cost.cpu_process_us != p.cost.metal_process_us)
          return p.cost.metal_process_us < p.cost.cpu_process_us;
        // When neither fits, finish the state transition as early as possible.
        // Equal or unknown CPU costs also use earliest finish.
        [[fallthrough]];
      case RoutingPolicy::EarliestFinish:
      case RoutingPolicy::Adaptive:
        return backlog.metal_us + metal < backlog.cpu_us + cpu;
    }
    throw std::invalid_argument("unknown policy");
  }

  void run(Lane& lane) {
    for (;;) {
      std::unique_lock lock(mutex);
      lane.wake.wait(lock, [&] { return closing || !lane.empty(); });
      if (lane.empty()) return;
      auto& queue = lane.foreground.empty() ? lane.background : lane.foreground;
      Job job = std::move(queue.front());
      queue.pop_front();
      lane.active_us = job.estimate;
      lane.started = Clock::now();
      const auto start = lane.started;
      lock.unlock();
      std::exception_ptr error;
      try {
        job.work(job.stats.path);
      } catch (...) {
        error = std::current_exception();
      }
      const auto finish = Clock::now();
      bool representative = !error;
      if (representative && job.accept_timing) {
        try {
          representative = job.accept_timing();
        } catch (...) {
          representative = false;
          error = std::current_exception();
        }
      }
      job.stats.wait_us = us(job.queued, start);
      job.stats.execution_us = us(start, finish);
      job.stats.total_us = us(job.submitted, finish);
      lock.lock();
      lane.active_us = 0;
      if (representative && (online_costs || policy == RoutingPolicy::Adaptive ||
                             policy == RoutingPolicy::MinimizeCPU))
        job.profile->learn(job.stats.path, job.stats.execution_us, online_costs);
      busy.erase(job.stream);
      lock.unlock();
      if (error) job.result.set_exception(error);
      else job.result.set_value(job.stats);
    }
  }
};

ComputeScheduler::ComputeScheduler(CostTable table, RoutingPolicy policy, std::size_t capacity,
                                   std::size_t cpu_workers, bool online_costs) {
  if (cpu_workers == 0 || cpu_workers > 128) throw std::invalid_argument("invalid CPU worker count");
  impl_ = std::make_unique<Impl>(table, policy, capacity, cpu_workers, online_costs);
}
ComputeScheduler::~ComputeScheduler() = default;

void ComputeScheduler::set_active_cpu_workers(std::size_t count) {
  std::lock_guard lock(impl_->mutex);
  if (count == 0 || count >= impl_->lanes.size())
    throw std::invalid_argument("active CPU workers outside pool capacity");
  // Only admission changes. All lane threads continue draining both queues.
  impl_->active_workers = count;
}

std::size_t ComputeScheduler::active_cpu_workers() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->active_workers;
}

ServiceCost ComputeScheduler::estimate(const std::string& signature) const {
  std::lock_guard lock(impl_->mutex);
  return impl_->profile_for(signature).cost;
}

std::future<RouteResult> ComputeScheduler::submit(
    std::uint64_t stream, const std::string& signature, std::function<void(ComputePath)> work,
    std::optional<Instant> deadline, bool background, std::function<bool()> accept_timing) {
  const auto start = Clock::now();
  if (!work) throw std::invalid_argument("empty compute task");
  auto& s = *impl_;
  std::unique_lock lock(s.mutex);
  auto& profile = s.profile_for(signature);
  if (s.busy.size() >= s.capacity) throw std::length_error("compute queue full");
  if (!s.busy.insert(stream).second) throw std::logic_error("stream already in flight");
  try {
    const auto now = Clock::now();
    std::size_t cpu = 0;
    double wait = s.lanes[0].backlog(now, background);
    for (std::size_t i = 1; i < s.active_workers; ++i) {
      const double other = s.lanes[i].backlog(now, background);
      if (other < wait || (other == wait && s.lanes[cpu].active_us > 0 &&
                           s.lanes[i].active_us == 0)) {
        cpu = i;
        wait = other;
      }
    }
    const ServiceCost backlog{wait, s.lanes.back().backlog(now, background)};
    std::optional<double> remaining;
    if (deadline) remaining = us(now, *deadline);
    const bool metal = s.select_metal(profile, backlog, remaining);
    const std::size_t worker = metal ? s.lanes.size() - 1 : cpu;
    auto& lane = s.lanes[worker];
    const auto path = metal ? ComputePath::Metal : ComputePath::CPU;
    const auto cost = profile.cost;
    std::promise<RouteResult> result;
    auto future = result.get_future();
    const auto queued = Clock::now();
    auto& queue = background ? lane.background : lane.foreground;
    queue.push_back(Job{stream, &profile, std::move(work), std::move(result), start,
                        queued, {path, worker, cost, backlog, us(start, queued), 0, 0, 0, remaining},
                        metal ? cost.metal_us : cost.cpu_us, std::move(accept_timing)});
    lock.unlock();
    lane.wake.notify_one();
    return future;
  } catch (...) {
    s.busy.erase(stream);
    throw;
  }
}
}  // namespace runtime
