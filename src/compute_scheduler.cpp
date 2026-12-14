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
struct Profile {
  ServiceCost cost;
  double metal_credit = 0;
};
struct Job {
  std::uint64_t stream;
  Profile* profile;
  std::function<void(ComputePath)> work;
  std::promise<RouteResult> result;
  Instant submitted, queued;
  RouteResult stats;
  double estimate;
};
struct Lane {
  std::deque<Job> queue;
  std::condition_variable wake;
  std::thread worker;
  double active_us = 0;
  Instant started{};

  double backlog(Instant now) const {
    double estimate = active_us > 0 ? std::max(0.0, active_us - us(started, now)) : 0;
    for (const auto& job : queue) estimate += job.estimate;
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
  bool closing = false;
  bool alternate = false;

  Impl(const CostTable& table, RoutingPolicy mode, std::size_t limit, std::size_t workers)
      : lanes(workers + 1), policy(mode), capacity(limit) {
    if (table.empty() || !capacity) throw std::invalid_argument("missing profiles or capacity");
    for (const auto& [key, cost] : table) {
      if (key.empty() || !std::isfinite(cost.cpu_us) || !std::isfinite(cost.metal_us) ||
          cost.cpu_us <= 0 || cost.metal_us <= 0)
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

  bool select_metal(Profile& p, ServiceCost backlog) {
    const auto [cpu, metal] = p.cost;
    switch (policy) {
      case RoutingPolicy::CPUOnly: return false;
      case RoutingPolicy::MetalOnly: return true;
      case RoutingPolicy::FastestIsolated: return metal < cpu;
      case RoutingPolicy::RoundRobin: return std::exchange(alternate, !alternate);
      case RoutingPolicy::Weighted:
        // A static service-rate split per shape, independent of current load.
        p.metal_credit += cpu / (cpu + (lanes.size() - 1) * metal);
        if (p.metal_credit < 1) return false;
        p.metal_credit -= 1;
        return true;
      case RoutingPolicy::EarliestFinish:
      case RoutingPolicy::Adaptive:
        return backlog.metal_us + metal < backlog.cpu_us + cpu;
    }
    throw std::invalid_argument("unknown policy");
  }

  void run(Lane& lane) {
    for (;;) {
      std::unique_lock lock(mutex);
      lane.wake.wait(lock, [&] { return closing || !lane.queue.empty(); });
      if (lane.queue.empty()) return;
      Job job = std::move(lane.queue.front());
      lane.queue.pop_front();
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
      job.stats.wait_us = us(job.queued, start);
      job.stats.execution_us = us(start, finish);
      job.stats.total_us = us(job.submitted, finish);
      lock.lock();
      lane.active_us = 0;
      if (!error && policy == RoutingPolicy::Adaptive) {
        auto& costs = job.profile->cost;
        auto& estimate = job.stats.path == ComputePath::CPU ? costs.cpu_us : costs.metal_us;
        // Bound one outlier's influence. Learn service time, never queue delay.
        const double sample = std::clamp(job.stats.execution_us, estimate * 0.5, estimate * 2);
        estimate += 0.2 * (sample - estimate);
      }
      busy.erase(job.stream);
      lock.unlock();
      if (error) job.result.set_exception(error);
      else job.result.set_value(job.stats);
    }
  }
};

ComputeScheduler::ComputeScheduler(CostTable table, RoutingPolicy policy, std::size_t capacity,
                                   std::size_t cpu_workers) {
  if (cpu_workers == 0 || cpu_workers > 128) throw std::invalid_argument("invalid CPU worker count");
  impl_ = std::make_unique<Impl>(table, policy, capacity, cpu_workers);
}
ComputeScheduler::~ComputeScheduler() = default;

std::future<RouteResult> ComputeScheduler::submit(
    std::uint64_t stream, const std::string& signature, std::function<void(ComputePath)> work) {
  const auto start = Clock::now();
  if (!work) throw std::invalid_argument("empty compute task");
  auto& s = *impl_;
  std::unique_lock lock(s.mutex);
  auto found = s.profiles.find(signature);
  if (found == s.profiles.end()) throw std::invalid_argument("uncalibrated task: " + signature);
  if (s.busy.size() >= s.capacity) throw std::length_error("compute queue full");
  if (!s.busy.insert(stream).second) throw std::logic_error("stream already in flight");
  try {
    const auto now = Clock::now();
    std::size_t cpu = 0;
    double wait = s.lanes[0].backlog(now);
    for (std::size_t i = 1; i + 1 < s.lanes.size(); ++i) {
      const double other = s.lanes[i].backlog(now);
      if (other < wait || (other == wait && s.lanes[cpu].active_us > 0 &&
                           s.lanes[i].active_us == 0)) {
        cpu = i;
        wait = other;
      }
    }
    const ServiceCost backlog{wait, s.lanes.back().backlog(now)};
    auto& profile = found->second;
    const bool metal = s.select_metal(profile, backlog);
    const std::size_t worker = metal ? s.lanes.size() - 1 : cpu;
    auto& lane = s.lanes[worker];
    const auto path = metal ? ComputePath::Metal : ComputePath::CPU;
    const auto cost = profile.cost;
    std::promise<RouteResult> result;
    auto future = result.get_future();
    const auto queued = Clock::now();
    lane.queue.push_back(Job{stream, &profile, std::move(work), std::move(result), start,
                             queued, {path, worker, cost, backlog, us(start, queued), 0, 0, 0},
                             metal ? cost.metal_us : cost.cpu_us});
    lock.unlock();
    lane.wake.notify_one();
    return future;
  } catch (...) {
    s.busy.erase(stream);
    throw;
  }
}
}  // namespace runtime
