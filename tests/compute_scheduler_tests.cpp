#include "runtime/compute_scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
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
    for (auto cost : {ServiceCost{bad, 1}, ServiceCost{1, bad},
                      ServiceCost{1, 2, bad, 1}, ServiceCost{1, 2, 1, bad}}) {
      expect_throw<std::invalid_argument>([&] { ComputeScheduler s({{"x", cost}}); },
                                          "accepted invalid service cost");
    }
  }
  ComputeScheduler s(valid);
  expect_throw<std::invalid_argument>([&] { s.submit(1, "other", noop); }, "accepted unknown shape");
  expect_throw<std::invalid_argument>([&] { s.estimate("other"); }, "estimated unknown shape");
  expect_throw<std::invalid_argument>([&] { s.submit(1, "x", {}); }, "accepted empty callback");
  check(s.submit(1, "x", noop).get().path == cpu, "validation consumed stream id");
}

void cpu_budget() {
  using Clock = std::chrono::steady_clock;
  const CostTable costs{{"gpu_saves", {1e4, 2e6, 8e3, 3e3}},
                        {"cpu_saves", {2e6, 1e4, 3e3, 8e3}},
                        {"unknown", {1e4, 2e6}},
                        {"tie", {2e6, 1e4, 3e3, 3e3}},
                        {"unqualified", {1e6, 1, 8e3, 1, false}}};
  ComputeScheduler s(costs, RoutingPolicy::MinimizeCPU);
  auto route = [&](const char* signature, auto budget) {
    return s.submit(1, signature, noop, Clock::now() + budget).get();
  };
  auto result = route("gpu_saves", 10s);
  check(result.path == metal && result.remaining_us && *result.remaining_us > 2e6,
        "slower qualified Metal path should save CPU within deadline");
  check(route("cpu_saves", 10s).path == cpu, "ignored cheaper CPU path");
  check(route("gpu_saves", 1s).path == cpu && route("cpu_saves", 1s).path == metal,
        "CPU cost overrode the only feasible path");
  result = route("cpu_saves", -1s);
  check(result.path == metal && result.remaining_us && *result.remaining_us < 0,
        "overdue work did not advance state on the earliest path");
  check(route("unknown", 10s).path == cpu && route("tie", 10s).path == metal,
        "missing or equal CPU costs should use earliest finish");
  result = s.submit(1, "gpu_saves", noop).get();
  check(result.path == cpu && !result.remaining_us, "background task inherited a deadline");

  for (auto mode : {RoutingPolicy::CPUOnly, RoutingPolicy::MetalOnly, RoutingPolicy::RoundRobin,
                    RoutingPolicy::Weighted, RoutingPolicy::FastestIsolated, RoutingPolicy::Adaptive,
                    RoutingPolicy::EarliestFinish, RoutingPolicy::MinimizeCPU}) {
    ComputeScheduler pinned(costs, mode);
    for (int i = 0; i < 2; ++i)
      check(pinned.submit(1, "unqualified", noop, Clock::now() + 10s).get().path == cpu,
            "policy selected an unqualified backend");
  }
}

void queued_cpu_budget() {
  using Clock = std::chrono::steady_clock;
  ComputeScheduler s({{"hold", {2e8, 1e8}}, {"probe", {1e5, 2e5, 5e4, 2e4}}},
                     RoutingPolicy::MinimizeCPU);
  Gate gate;
  auto running = s.submit(1, "hold", gate.callback());
  gate.await_start();
  auto probe = s.submit(2, "probe", noop, Clock::now() + 10s);
  gate.open();
  check(running.get().path == metal, "pressure test selected wrong lane");
  const auto result = probe.get();
  check(result.path == cpu && result.remaining_us && result.backlog_us.metal_us > *result.remaining_us,
        "ignored Metal backlog while optimizing CPU time");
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

void resize_cpu_workers() {
  // Both callbacks are held by promises. Lane 1 has less estimated work,
  // so the two queued requests land there before it stops accepting work.
  ComputeScheduler s({{"long", {1e9, 1}}, {"short", {1e8, 1}}, {"job", {1000, 1}}},
                     RoutingPolicy::CPUOnly, 12, 2);
  check(s.active_cpu_workers() == 2, "pool did not start with all CPU workers");
  Gate left, right;
  auto a = s.submit(1, "long", left.callback());
  left.await_start();
  auto b = s.submit(2, "short", right.callback());
  right.await_start();
  auto old_front = s.submit(3, "job", noop);
  auto old_back = s.submit(4, "job", noop, {}, true);
  s.set_active_cpu_workers(1);
  expect_throw<std::invalid_argument>([&] { s.set_active_cpu_workers(0); }, "empty active pool");
  expect_throw<std::invalid_argument>([&] { s.set_active_cpu_workers(3); }, "active pool exceeded capacity");
  check(s.active_cpu_workers() == 1, "invalid resize changed the live limit");
  expect_throw<std::logic_error>([&] { s.submit(4, "job", noop); }, "shrink lost a busy stream");
  auto new_front = s.submit(5, "job", noop);
  auto new_back = s.submit(6, "job", noop, {}, true);
  right.open();
  check(old_back.wait_for(5s) == std::future_status::ready, "retiring worker did not drain");
  check(b.get().worker == 1 && old_front.get().worker == 1 && old_back.get().worker == 1,
        "shrink migrated queued work");
  check(new_front.wait_for(0s) != std::future_status::ready &&
        new_back.wait_for(0s) != std::future_status::ready, "inactive lane accepted new work");
  s.set_active_cpu_workers(2);
  auto after = s.submit(7, "job", noop);
  check(after.wait_for(5s) == std::future_status::ready && after.get().worker == 1,
        "expanded pool did not reuse its idle worker");
  left.open();
  check(a.get().worker == 0 && new_front.get().worker == 0 && new_back.get().worker == 0,
        "expansion migrated previously admitted work");

  ComputeScheduler weighted({{"x", {1, 1}}}, RoutingPolicy::Weighted, 4, 3);
  weighted.set_active_cpu_workers(1);
  check(weighted.submit(1, "x", noop).get().path == cpu, "initial weighted route");
  const auto gpu = weighted.submit(2, "x", noop).get();
  check(gpu.path == metal && gpu.worker == 3, "active capacity or Metal index was incorrect");
}

void concurrent_resize() {
  ComputeScheduler s({{"job", {100, 100}}}, RoutingPolicy::CPUOnly, 8, 4);
  std::promise<void> start;
  auto ready = start.get_future().share();
  std::atomic<int> calls{0};
  auto control = std::async(std::launch::async, [&] {
    ready.wait();
    for (int i = 0; i < 512; ++i) {
      s.set_active_cpu_workers(1 + i % 4);
      std::this_thread::yield();
    }
  });
  auto submit = [&](int id) {
    ready.wait();
    for (int i = 0; i < 64; ++i) {
      const auto r = s.submit(id, "job", [&](ComputePath) {
        const auto count = s.active_cpu_workers();
        check(count >= 1 && count <= 4, "inconsistent active count");
        ++calls;
      }, {}, id == 2).get();
      check(r.path == cpu && r.worker < 4, "concurrent resize lost CPU lane");
    }
  };
  auto a = std::async(std::launch::async, submit, 1);
  auto b = std::async(std::launch::async, submit, 2);
  start.set_value();
  control.get();
  a.get();
  b.get();
  check(calls == 128 && s.active_cpu_workers() == 4, "concurrent resize lost or replayed work");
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
    const auto expected = (policy == RoutingPolicy::Adaptive || policy == RoutingPolicy::MinimizeCPU)
        ? 1e9 + 0.2 * (std::clamp(first.execution_us, 5e8, 2e9) - 1e9) : 1e9;
    check(first.path == (shape == "cpu" ? cpu : metal), "wrong isolated route");
    check(next.service_us.cpu_us == (first.path == cpu ? expected : 2e9) &&
          next.service_us.metal_us == (first.path == metal ? expected : 2e9),
          "wrong path or policy learned service time");
  }
}

void online_learning() {
  const CostTable costs{{"step", {1e9, 1e9, 123, 45}}, {"other", {1e9, 1e9}}};
  for (auto policy : {RoutingPolicy::CPUOnly, RoutingPolicy::MetalOnly}) {
    ComputeScheduler fixed(costs, policy);
    ComputeScheduler online(costs, policy, 4, 1, true);
    const auto path = policy == RoutingPolicy::CPUOnly ? cpu : metal;
    for (int i = 0; i < 3; ++i) {
      fixed.submit(1, "step", noop).get();
      const auto before = online.estimate("step");
      const auto result = online.submit(1, "step", noop).get();
      check(result.path == path && result.service_us.cpu_us == before.cpu_us &&
            result.service_us.metal_us == before.metal_us,
            "online update rewrote the prediction used to route a task");
    }
    const auto original = fixed.estimate("step"), learned = online.estimate("step");
    check(original.cpu_us == 1e9 && original.metal_us == 1e9, "fixed policy learned by default");
    check(learned.cpu_process_us == 123 && learned.metal_process_us == 45,
          "elapsed samples replaced calibrated process CPU time");
    check((path == cpu ? learned.cpu_us : learned.metal_us) < 1e9 &&
          (path == cpu ? learned.metal_us : learned.cpu_us) == 1e9 &&
          online.estimate("other").cpu_us == 1e9 && online.estimate("other").metal_us == 1e9,
          "online updates leaked across paths or signatures");
  }

  // Each sleep exceeds twice the initial estimate. No upper timing bound
  // is needed to verify clipping, failure isolation and the median filter.
  ComputeScheduler s({{"step", {100, 200}}}, RoutingPolicy::CPUOnly, 4, 1, true);
  const auto slow = [](ComputePath) { std::this_thread::sleep_for(1ms); };
  auto failed = s.submit(1, "step", [&](ComputePath path) {
    slow(path);
    throw std::domain_error("expected");
  });
  expect_throw<std::domain_error>([&] { failed.get(); }, "online mode lost callback error");
  s.submit(1, "step", slow).get();
  check(s.estimate("step").cpu_us == 100, "failure or single outlier moved the estimate");
  s.submit(1, "step", slow).get();
  check(s.estimate("step").cpu_us == 135, "sustained slowdown did not trigger a bounded update");
}

void online_queue_wait() {
  ComputeScheduler s({{"hold", {1e8, 1e8}}, {"probe", {1000, 2000}}},
                     RoutingPolicy::CPUOnly, 4, 1, true);
  Gate gate;
  auto running = s.submit(1, "hold", gate.callback());
  gate.await_start();
  auto first = s.submit(2, "probe", noop);
  auto second = s.submit(3, "probe", noop);
  std::this_thread::sleep_for(3ms);
  const auto before = s.estimate("probe");
  gate.open();
  running.get();
  const auto a = first.get(), b = second.get();
  double samples[] = {before.cpu_us, a.execution_us, b.execution_us};
  std::sort(std::begin(samples), std::end(samples));
  const auto expected = 1000 + 0.35 * (std::clamp(samples[1], 500., 2000.) - 1000);
  check(before.cpu_us == 1000 && std::abs(s.estimate("probe").cpu_us - expected) < 1e-6,
        "queue waiting time contaminated learned service time");
}

void background_priority(RoutingPolicy policy) {
  ComputeScheduler s({{"running", {1e8, 1e8}}, {"front", {1e6, 1e6}},
                      {"back", {5e8, 5e8}}}, policy, 5);
  Gate gate;
  auto running = s.submit(1, "running", gate.callback(), {}, true);
  gate.await_start();
  std::atomic<int> order{0};
  auto at = [&](int expected) {
    return [&, expected](ComputePath) {
      check(order++ == expected, "background priority or FIFO order violated");
    };
  };
  auto back1 = s.submit(2, "back", at(2), {}, true);
  auto front1 = s.submit(3, "front", at(0));
  auto back2 = s.submit(4, "back", at(3), {}, true);
  auto front2 = s.submit(5, "front", at(1));
  expect_throw<std::length_error>([&] { s.submit(6, "front", noop); },
                                  "background work escaped capacity");
  gate.open();
  const auto path = running.get().path;
  auto backlog = [path](const RouteResult& result) {
    check(result.path == path, "unexpected priority test lane");
    return path == cpu ? result.backlog_us.cpu_us : result.backlog_us.metal_us;
  };
  const double a = backlog(front1.get()), b = backlog(front2.get());
  const double c = backlog(back1.get()), d = backlog(back2.get());
  check(a > 0 && a <= 1e8 && b >= 1e6 && b <= 1e8 + 1e6,
        "foreground backlog included queued background work or excluded active work");
  check(c > 0 && c <= 1e8 && d >= 5e8 + 1e6 && d <= 6e8 + 1e6 && order == 4,
        "background backlog did not include both FIFO queues");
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
    cpu_budget();
    queued_cpu_budget();
    queued_pressure(RoutingPolicy::Adaptive, metal);
    queued_pressure(RoutingPolicy::EarliestFinish, metal);
    queued_pressure(RoutingPolicy::FastestIsolated, cpu);
    stream_and_capacity();
    multiple_cpu_workers();
    resize_cpu_workers();
    concurrent_resize();
    failure();
    learning(RoutingPolicy::Adaptive);
    learning(RoutingPolicy::MinimizeCPU);
    learning(RoutingPolicy::EarliestFinish);
    online_learning();
    online_queue_wait();
    background_priority(RoutingPolicy::CPUOnly);
    background_priority(RoutingPolicy::MetalOnly);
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
