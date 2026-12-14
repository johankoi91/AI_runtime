#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>

#include "runtime/compute_scheduler.h"
#include "runtime/cpu_backend.h"
#include "runtime/metal_backend.h"

namespace {
using namespace runtime;
using Clock = std::chrono::steady_clock;
constexpr std::size_t kBurst = 16;

template <class Operation>
double median_us(Operation operation) {
  for (int i = 0; i < 3; ++i) operation();
  std::array<double, 11> times;
  for (double& elapsed : times) {
    const auto start = Clock::now();
    operation();
    elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

// Keep each in-flight output alive until validation, outside the timed callback.
struct Slot {
  MemoryPool pool;
  Tensor output;
  Tensor optimized;
};

void measure(std::size_t n, const CPUBackend& cpu, const MetalBackend& metal) {
  const Shape shape{n, n};
  Tensor a = Tensor::empty(shape), b = Tensor::empty(shape), reference = Tensor::empty(shape);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> value(-0.25f, 0.25f);
  for (std::size_t i = 0; i < n * n; ++i) {
    a.data<float>()[i] = value(rng);
    b.data<float>()[i] = value(rng);
  }

  // Keep a separate BLAS reference for validation of every submitted task.
  const auto dim = static_cast<int>(n);
  const double blas_us = median_us([&] {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0f,
                a.data<float>(), dim, b.data<float>(), dim, 0.0f, reference.data<float>(), dim);
  });
  std::array<Slot, kBurst> slots;
  for (auto& slot : slots) {
    slot.pool.allocate_tensor(shape).fill(0.0f);
    slot.optimized = Tensor::empty(shape);
  }
  auto run = [&](std::size_t i, ComputePath path, bool optimized = false) {
    auto& slot = slots[i];
    slot.pool.reset();
    if (path == ComputePath::Metal) {
      @autoreleasepool {
        // MetalBackend waits for completion and copies the result into the host tensor.
        slot.output = metal.matmul(a, b, slot.pool);
      }
    } else if (optimized) {
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0f,
                  a.data<float>(), dim, b.data<float>(), dim, 0.0f, slot.optimized.data<float>(), dim);
      slot.output = slot.optimized;
    } else {
      slot.output = cpu.matmul(a, b, slot.pool);
    }
  };
  float max_error = 0;
  auto check = [&](const Tensor& result) {
    if (result.shape() != shape) throw std::runtime_error("wrong output shape");
    for (std::size_t i = 0; i < n * n; ++i) {
      const float delta = std::abs(result.data<float>()[i] - reference.data<float>()[i]);
      if (!std::isfinite(delta)) throw std::runtime_error("non-finite matrix result");
      max_error = std::max(delta, max_error);
    }
  };
  const double cpu_us = median_us([&] { run(0, ComputePath::CPU); });
  check(slots[0].output);
  const double metal_us = median_us([&] { run(0, ComputePath::Metal); });
  check(slots[0].output);

  const auto signature = "matmul.fp32.square." + std::to_string(n);
  // Recalibrate the routing decision after replacing the CPU implementation.
  for (const bool optimized : {false, true}) {
    const double host_us = optimized ? blas_us : cpu_us;
    ComputeScheduler scheduler({{signature, {host_us, metal_us}}}, RoutingPolicy::Adaptive);
    const auto idle = scheduler.submit(0, signature, [&](ComputePath path) { run(0, path, optimized); }).get();
    check(slots[0].output);
    std::array<std::future<RouteResult>, kBurst> jobs;
    for (std::size_t i = 0; i < kBurst; ++i) {
      jobs[i] = scheduler.submit(i, signature, [&, i](ComputePath path) { run(i, path, optimized); });
    }
    std::size_t cpu_count = 0;
    for (auto& job : jobs) cpu_count += job.get().path == ComputePath::CPU;
    for (const auto& slot : slots) check(slot.output);
    std::cout << n << ',' << (optimized ? "accelerate" : "native") << ',' << std::fixed
              << std::setprecision(3) << host_us << ',' << metal_us << ','
              << (idle.path == ComputePath::CPU ? "cpu" : "metal") << ','
              << cpu_count << ',' << (kBurst - cpu_count) << ','
              << std::scientific << std::setprecision(6) << max_error << std::endl;
  }
  if (max_error > 1e-4f) throw std::runtime_error("matmul differs from SGEMM by more than 1e-4");
}
}  // namespace

int main() {
  @autoreleasepool {
    try {
      char device[256]{};
      std::size_t length = sizeof(device);
      if (sysctlbyname("machdep.cpu.brand_string", device, &length, nullptr, 0) != 0 ||
          std::string(device) != "Apple M5 Pro")
        throw std::runtime_error("this benchmark is configured for Apple M5 Pro");
      runtime::CPUBackend cpu;
      runtime::MetalBackend metal;
      std::cout << "n,cpu_impl,cpu_us,metal_us,idle_path,burst_cpu,burst_metal,max_abs_error\n";
      for (auto n : {16, 32, 64, 96, 128, 192, 256, 384, 512, 768}) measure(n, cpu, metal);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "route_matmul: " << error.what() << '\n';
      return 1;
    }
  }
}
