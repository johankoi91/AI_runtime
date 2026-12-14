#include "runtime/compute_scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using runtime::ComputePath;
using runtime::ComputeScheduler;
using runtime::CostTable;
using runtime::RouteResult;
using runtime::RoutingPolicy;
using runtime::ServiceCost;
constexpr auto cpu = ComputePath::CPU;
constexpr auto metal = ComputePath::Metal;
constexpr auto noop = [](ComputePath) {};

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Exception, class F>
void expect_throw(F action, const char* message) {
  try {
    action();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error(message);
}

// The timeout only diagnoses stalled workers. The promises determine ordering.
class Gate {
 public:
  auto callback() {
    return [started = std::move(started_), release = release_.get_future().share()]
           (ComputePath) mutable {
      started->set_value();
      check(release.wait_for(10s) == std::future_status::ready, "gate was never released");
      release.get();
    };
  }

  void await_start() {
    check(entered_.wait_for(10s) == std::future_status::ready, "worker did not start");
    entered_.get();
  }

  void open() { release_.set_value(); }

 private:
  std::shared_ptr<std::promise<void>> started_ = std::make_shared<std::promise<void>>();
  std::future<void> entered_ = started_->get_future();
  std::promise<void> release_;
};

void validation() {
  const CostTable valid{{"x", {3, 5}}};
  expect_throw<std::invalid_argument>([] { ComputeScheduler s({}); }, "accepted empty table");
  expect_throw<std::invalid_argument>([&] { ComputeScheduler s(valid, RoutingPolicy::CPUOnly, 0); },
                                      "accepted zero capacity");
  expect_throw<std::invalid_argument>([] { ComputeScheduler s({{"", {1, 1}}}); },
                                      "accepted empty signature");
  for (double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    for (auto cost : {ServiceCost{bad, 1}, ServiceCost{1, bad}}) {
      expect_throw<std::invalid_argument>([&] { ComputeScheduler s({{"x", cost}}); },
                                          "accepted invalid service cost");
    }
  }
  ComputeScheduler s(valid);
  expect_throw<std::invalid_argument>([&] { s.submit(1, "other", noop); }, "accepted unknown shape");
  expect_throw<std::invalid_argument>([&] { s.submit(1, "x", {}); }, "accepted empty callback");
  check(s.submit(1, "x", noop).get().path == cpu, "validation consumed stream id");
}

void policies() {
  const CostTable costs{{"a", {1, 3}}, {"b", {3, 1}}};
  auto verify = [&](RoutingPolicy policy, const std::vector<ComputePath>& expected) {
    ComputeScheduler s(costs, policy);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const auto result = s.submit(1, i % 2 ? "b" : "a", [path = expected[i]](ComputePath actual) {
        check(actual == path, "callback got wrong path");
      }).get();
      check(result.path == expected[i], "reported path differs from policy");
      check(result.decision_us >= 0 && result.wait_us >= 0 && result.execution_us >= 0 &&
            std::isfinite(result.total_us) &&
            std::abs(result.total_us - result.decision_us - result.wait_us - result.execution_us)
                < 1e-5, "inconsistent timing breakdown");
    }
  };
  verify(RoutingPolicy::CPUOnly, {cpu, cpu});
  verify(RoutingPolicy::MetalOnly, {metal, metal});
  verify(RoutingPolicy::FastestIsolated, {cpu, metal});
  verify(RoutingPolicy::RoundRobin, {cpu, metal, cpu, metal});
  // Per-signature Metal shares are 1/4 and 3/4. Interleaving must not pool credit.
  verify(RoutingPolicy::Weighted, {cpu, cpu, cpu, metal, cpu, metal, metal, metal});
}

void queued_pressure(RoutingPolicy policy, ComputePath expected) {
  // The running job contributes at most 1 us. Only the queued job is large
  // enough to outweigh the probe's isolated CPU advantage.
  ComputeScheduler s({{"hold", {1, 1e8}}, {"queued", {2e6, 1e8}}, {"probe", {100, 200}}}, policy);
  check(s.submit(1, "probe", noop).get().path == cpu, "unexpected idle route");
  Gate gate;
  auto running = s.submit(2, "hold", gate.callback());
  gate.await_start();
  auto pending = s.submit(3, "queued", noop);
  auto probe = s.submit(4, "probe", noop);
  if (expected == metal) {
    check(probe.wait_for(10s) == std::future_status::ready, "independent Metal lane stalled");
  }
  gate.open();
  check(running.get().path == cpu && pending.get().path == cpu, "wrong pressure setup");
  const auto result = probe.get();
  check(result.backlog_us.cpu_us >= 2e6 && result.backlog_us.metal_us == 0,
        "queued work missing from backlog");
  check(result.path == expected, "wrong route under queue pressure");
  check(s.submit(4, "probe", noop).get().path == cpu, "stale backlog after drain");
}

void stream_and_capacity() {
  ComputeScheduler s({{"a", {1, 2}}, {"b", {3, 4}}}, RoutingPolicy::CPUOnly, 3);
  Gate gate;
  auto first = s.submit(10, "a", gate.callback());
  gate.await_start();
  expect_throw<std::logic_error>([&] { s.submit(10, "b", noop); }, "overlapping running stream");
  auto second = s.submit(11, "a", noop);
  expect_throw<std::logic_error>([&] { s.submit(11, "b", noop); }, "overlapping queued stream");
  auto third = s.submit(12, "b", noop);
  expect_throw<std::length_error>([&] { s.submit(13, "a", noop); }, "capacity ignored active job");
  gate.open();
  first.get();
  second.get();
  third.get();
  s.submit(10, "b", noop).get();
  s.submit(13, "a", noop).get();
}

void multiple_cpu_workers() {
  const CostTable table{{"a", {2e6, 3e6}}};
  expect_throw<std::invalid_argument>([&] { ComputeScheduler s(table, RoutingPolicy::Adaptive, 8, 0); },
                                      "zero CPU workers");
  ComputeScheduler s(table, RoutingPolicy::Adaptive, 8, 2);
  Gate left, right;
  auto first = s.submit(1, "a", left.callback());
  left.await_start();
  auto second = s.submit(2, "a", right.callback());
  right.await_start();
  auto third = s.submit(3, "a", noop);
  check(third.wait_for(5s) == std::future_status::ready, "third task did not use Metal");
  left.open();
  right.open();
  const auto a = first.get(), b = second.get(), c = third.get();
  check(a.path == cpu && b.path == cpu && a.worker != b.worker, "expected two CPU lanes");
  check(c.path == metal && c.worker == 2, "wrong Metal lane");
}

void failure() {
  struct TaskError {};
  std::atomic<int> attempts{0};
  ComputeScheduler s({{"x", {1e9, 2e9}}}, RoutingPolicy::Adaptive, 1);
  auto failed = s.submit(9, "x", [&](ComputePath) {
    ++attempts;
    throw TaskError{};
  });
  expect_throw<TaskError>([&] { failed.get(); }, "callback exception lost");
  const auto next = s.submit(9, "x", noop).get();
  check(attempts == 1, "failed callback replayed");
  check(next.path == cpu && next.service_us.cpu_us == 1e9 && next.service_us.metal_us == 2e9,
        "failure modified estimates or left stream busy");
}

void learning(RoutingPolicy policy) {
  // Large calibration values force a measurable lower-clamp update with a no-op.
  const CostTable costs{{"cpu", {1e9, 2e9}}, {"metal", {2e9, 1e9}}};
  ComputeScheduler s(costs, policy);
  for (const auto& [shape, initial] : costs) {
    const auto first = s.submit(8, shape, noop).get();
    check(first.service_us.cpu_us == initial.cpu_us && first.service_us.metal_us == initial.metal_us,
          "learning leaked across signatures");
    const auto next = s.submit(8, shape, noop).get();
    const auto expected = policy == RoutingPolicy::Adaptive
        ? 1e9 + 0.2 * (std::clamp(first.execution_us, 5e8, 2e9) - 1e9) : 1e9;
    check(first.path == (shape == "cpu" ? cpu : metal), "wrong isolated route");
    check(next.service_us.cpu_us == (first.path == cpu ? expected : 2e9) &&
          next.service_us.metal_us == (first.path == metal ? expected : 2e9),
          "wrong path or policy learned service time");
  }
}

void drain() {
  std::atomic<int> completed{0};
  std::vector<std::future<RouteResult>> results;
  {
    ComputeScheduler s({{"x", {1, 1}}}, RoutingPolicy::RoundRobin);
    Gate left, right;
    results.push_back(s.submit(0, "x", left.callback()));
    results.push_back(s.submit(1, "x", right.callback()));
    left.await_start();
    right.await_start();
    for (int id = 2; id < 64; ++id) {
      results.push_back(s.submit(id, "x", [&](ComputePath) { ++completed; }));
    }
    check(completed == 0, "callbacks overlapped on a serial lane");
    left.open();
    right.open();
  }
  check(completed == 62, "destructor dropped pending jobs");
  for (auto& result : results) {
    check(result.wait_for(0s) == std::future_status::ready, "unfinished future after destruction");
    result.get();
  }
}

}  // namespace

int main() {
  try {
    validation();
    policies();
    queued_pressure(RoutingPolicy::Adaptive, metal);
    queued_pressure(RoutingPolicy::EarliestFinish, metal);
    queued_pressure(RoutingPolicy::FastestIsolated, cpu);
    stream_and_capacity();
    multiple_cpu_workers();
    failure();
    learning(RoutingPolicy::Adaptive);
    learning(RoutingPolicy::EarliestFinish);
    drain();
    std::cout << "compute scheduler tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "compute scheduler test failed: " << e.what() << '\n';
  } catch (...) {
    std::cerr << "compute scheduler test failed with unexpected exception\n";
  }
  return 1;
}
