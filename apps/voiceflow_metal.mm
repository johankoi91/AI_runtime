// Standalone macOS probe. Link Foundation, Metal and Accelerate, using ARC and C++20.
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Pipeline = id<MTLComputePipelineState>;
constexpr int kWarm = 5, kSamples = 31;
constexpr float kTolerance = 2e-4f;
constexpr auto kShared = MTLResourceStorageModeShared;

const char* shader = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void product(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
                    device float* c [[buffer(2)]], constant int& n [[buffer(3)]],
                    uint2 p [[thread_position_in_grid]]) {
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum = fma(float(a[p.y*n+k]),float(b[k*n+p.x]),sum);
    c[p.y*n+p.x] = sum;
}
)msl";

// MPP's MPPTensorOpsMatMul2d.h uses four SIMD groups per 64x32 output tile.
// Strides of inline tensors are packed. Their first dimension varies fastest.
const char* tensorShader = R"msl(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void product(device half* a [[buffer(0)]], device half* b [[buffer(1)]],
                    device float* c [[buffer(2)]], constant int& n [[buffer(3)]],
                    uint2 g [[threadgroup_position_in_grid]]) {
    using dims = dextents<int, 2>;
    tensor<device half, dims, tensor_inline> A(a, dims(n, n));
    tensor<device half, dims, tensor_inline> B(b, dims(n, n));
    tensor<device float, dims, tensor_inline> C(c, dims(n, n));
    auto left = A.slice(0, int(g.y)*64);
    auto right = B.slice(int(g.x)*32, 0);
    auto out = C.slice(int(g.x)*32, int(g.y)*64);
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent),
                                               false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(left, right, out);
}
)msl";

Pipeline compile(id<MTLDevice> device, bool tensor, NSMutableArray* errors) {
  if (!device) return nil;
  auto options = [MTLCompileOptions new];
  if (tensor) {
    if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
    else {
      [errors addObject:@"TensorOps requires macOS 26 or higher"];
      return nil;
    }
  }
  NSError* error = nil;
  NSString* source = [NSString stringWithUTF8String:tensor ? tensorShader : shader];
  auto library = [device newLibraryWithSource:source options:options error:&error];
  auto function = [library newFunctionWithName:@"product"];
  Pipeline pipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
  if (!pipeline) {
    NSString* reason = error.localizedDescription;
    [errors addObject:[NSString stringWithFormat:@"%@ compilation: %@", tensor ? @"TensorOps" : @"shader",
                       reason ? reason : @"product kernel unavailable"]];
  }
  return pipeline;
}

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// Both backgrounds run the same FP32 update with the same worker count.
// The accounting is logical read+write traffic. It cannot measure DRAM transactions.
class Pressure {
  static constexpr int kChunk = 8192;
  struct alignas(128) Worker {
    std::atomic<std::uint64_t> chunks{0};
    std::vector<float> data;
  };
  std::array<Worker, 4> workers;
  std::vector<std::jthread> threads;
 public:
  explicit Pressure(std::size_t bytes) {
    if (!bytes) return;
    for (auto& worker : workers) worker.data.assign(bytes / sizeof(float), 0.5f);
    for (auto& worker : workers) {
      threads.emplace_back([&worker](std::stop_token stop) {
        std::size_t offset = 0;
        while (!stop.stop_requested()) {
          float* p = worker.data.data() + offset;
          for (int i = 0; i < kChunk; ++i) p[i] = p[i] * 0.99991f + 0.000013f;
          offset += kChunk;
          if (offset == worker.data.size()) offset = 0;
          worker.chunks.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (auto& worker : workers)
      while (!worker.chunks.load()) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  std::uint64_t elements() const {
    std::uint64_t total = 0;
    for (auto& worker : workers) total += worker.chunks.load(std::memory_order_relaxed);
    return total * kChunk;
  }
  double finish() {
    for (auto& thread : threads) thread.request_stop();
    threads.clear();
    double checksum = 0;
    for (auto& worker : workers) for (float value : worker.data) checksum += value;
    return checksum;
  }
};

struct Input {
  int n;
  std::vector<__fp16> a, b;
  std::vector<float> af, bf, reference, result;
  id<MTLBuffer> x, y, z;
  Input(int size, id<MTLDevice> device, unsigned seed) : n(size), a(n*n), b(n*n), af(n*n), bf(n*n),
                                        reference(n*n), result(n*n) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> random(-0.25f, 0.25f);
    for (int i = 0; i < n*n; ++i) {
      a[i] = random(rng); b[i] = random(rng);
      af[i] = a[i]; bf[i] = b[i];
    }
    blas(reference.data());
    if (!device) return;
    x = [device newBufferWithBytes:a.data() length:a.size()*2 options:kShared];
    y = [device newBufferWithBytes:b.data() length:b.size()*2 options:kShared];
    z = [device newBufferWithLength:result.size()*4 options:kShared];
    if (!x || !y || !z) throw std::runtime_error("Metal shared buffer allocation failed");
  }
  void blas(float* out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                1, af.data(), n, bf.data(), n, 0, out, n);
  }
  double gpu(id<MTLCommandQueue> queue, Pipeline pipeline, bool tensor, bool copy) {
    @autoreleasepool {
      if (copy) {
        std::memcpy(x.contents, a.data(), a.size()*2);
        std::memcpy(y.contents, b.data(), b.size()*2);
      }
      auto command = [queue commandBuffer];
      auto encoder = [command computeCommandEncoder];
      if (!encoder) throw std::runtime_error("no Metal compute encoder");
      [encoder setComputePipelineState:pipeline];
      [encoder setBuffer:x offset:0 atIndex:0];
      [encoder setBuffer:y offset:0 atIndex:1];
      [encoder setBuffer:z offset:0 atIndex:2];
      [encoder setBytes:&n length:sizeof(n) atIndex:3];
      if (tensor) {
        const auto threads = pipeline.threadExecutionWidth * 4;
        if (threads > pipeline.maxTotalThreadsPerThreadgroup)
          throw std::runtime_error("four SIMD groups exceed the threadgroup limit");
        [encoder dispatchThreadgroups:MTLSizeMake(n/32, n/64, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      } else {
        [encoder dispatchThreads:MTLSizeMake(n,n,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
      }
      [encoder endEncoding];
      [command commit];
      [command waitUntilCompleted];
      if (command.status != MTLCommandBufferStatusCompleted) {
        const char* reason = command.error.localizedDescription.UTF8String;
        throw std::runtime_error(reason ? reason : "Metal command failed");
      }
      if (copy) std::memcpy(result.data(), z.contents, result.size()*4);
      return (command.GPUEndTime - command.GPUStartTime) * 1e6;
    }
  }
};

template <int Samples = kSamples, int Warm = kWarm>
NSDictionary* probe(Input& data, id<MTLCommandQueue> queue, Pipeline pipeline,
                    bool tensor, bool copy, const Pressure& pressure) {
  std::array<double, Samples> wall{}, device{};
  auto execute = [&] {
    if (pipeline) return data.gpu(queue, pipeline, tensor, copy);
    data.blas(data.result.data());
    return 0.0;
  };
  // Poison once per variant so a kernel that does no work cannot reuse earlier results.
  std::fill(data.result.begin(), data.result.end(), NAN);
  if (pipeline) std::memset(data.z.contents, 0xff, data.z.length);
  for (int i = 0; i < Warm; ++i) execute();
  const auto before = pressure.elements();
  const auto window = Clock::now();
  for (int i = 0; i < Samples; ++i) {
    const auto start = Clock::now();
    device[i] = execute();
    wall[i] = elapsed(start);
  }
  const double interval = elapsed(window);
  const auto elements = pressure.elements() - before;
  const float* out = pipeline && !copy ? static_cast<const float*>(data.z.contents) : data.result.data();
  float error = 0;
  for (std::size_t i = 0; i < data.result.size(); ++i) {
    const float diff = std::abs(out[i] - data.reference[i]);
    if (!std::isfinite(diff)) throw std::runtime_error("non-finite output or mismatched grid");
    error = std::max(error, diff);
  }
  auto samples = [NSMutableArray array];
  for (double t : wall) [samples addObject:@(t)];
  std::sort(wall.begin(), wall.end());
  std::sort(device.begin(), device.end());
  return @{@"n": @(data.n), @"path": !pipeline ? @"accelerate" : tensor ? @"tensorops" : @"shader",
           @"io": !pipeline ? @"host" : copy ? @"copy" : @"shared",
           @"explicit_copy_bytes_per_call": @(copy ? 8ULL*data.n*data.n : 0),
           @"flops_per_call": @(2ULL*data.n*data.n*data.n),
           @"median_us": @(wall[Samples/2]), @"p95_us": @(wall[(95*Samples+99)/100-1]),
           @"gpu_median_us": pipeline && device[Samples/2] > 0 ? @(device[Samples/2]) : NSNull.null,
           @"max_abs_error": @(error), @"correct": @(error <= kTolerance),
           @"background_elements": @(elements), @"window_us": @(interval),
           @"logical_background_GB_s": @(elements * 8.0 / (interval * 1000.0)),
           @"wall_us": samples};
}

// A shape-only choice minimizes mean service time under a uniform mixture of
// 3 backgrounds x 2 residency contracts. CPU costs apply under both contracts.
// Table keys: background (idle/small/large), IO (shared/copy), route (CPU/shader/MPP).
using Costs = std::array<double, 3>;
using Calibration = std::array<std::array<Costs, 2>, 3>;
struct Choice {
  int path = -1;
  double us = std::numeric_limits<double>::infinity();
};

Choice fastest(const Costs& costs) {
  Choice best;
  for (int path = 0; path < 3; ++path)
    if (costs[path] > 0 && costs[path] < best.us) best = {path, costs[path]};
  return best;
}

struct Policy {
  Choice fixed;
  std::array<std::array<Choice, 2>, 3> contextual;
  explicit Policy(const Calibration& table) {
    Costs means{};
    for (int condition = 0; condition < 3; ++condition) {
      for (int io = 0; io < 2; ++io) {
        const auto& costs = table[condition][io];
        contextual[condition][io] = fastest(costs);
        for (int path = 0; path < 3; ++path) {
          if (costs[path] > 0) means[path] += costs[path] / 6;
          else means[path] = std::numeric_limits<double>::infinity();
        }
      }
    }
    fixed = fastest(means);
  }
};

constexpr int kTrialSamples = 15, kTrialWarm = 3;
NSDictionary* trial(Choice choice, Input& data, id<MTLCommandQueue> queue, Pipeline plain,
                    Pipeline mpp, bool copy, const Pressure& pressure) {
  if (choice.path < 0) throw std::runtime_error("no valid calibration for this policy");
  Pipeline pipe = choice.path == 0 ? nil : choice.path == 1 ? plain : mpp;
  if (choice.path && !pipe) throw std::runtime_error("calibrated pipeline unavailable");
  NSMutableDictionary* row = [probe<kTrialSamples, kTrialWarm>(
      data, queue, pipe, choice.path == 2, choice.path && copy, pressure) mutableCopy];
  row[@"predicted_us"] = @(choice.us);
  return row;
}
}  // namespace

int main() {
  @autoreleasepool {
    auto errors = [NSMutableArray array];
    auto blocks = [NSMutableArray array];
    auto trials = [NSMutableArray array];
    auto report = [NSMutableDictionary dictionaryWithDictionary:@{
      @"schema": @"voiceflow.metal.v1", @"errors": errors, @"blocks": blocks,
      @"policy_trials": trials, @"policy_samples": @(kTrialSamples), @"policy_warmup": @(kTrialWarm),
      @"policy_protocol": @"Freeze choices after blocks 0–2. Shape-only minimizes the mean of six calibration medians. Context uses known background and requested GPU I/O. Each trial runs both choices separately, alternating order. No DRAM counters. Timing excludes table lookup.",
      @"os": NSProcessInfo.processInfo.operatingSystemVersionString,
      @"warmup": @(kWarm), @"samples": @(kSamples), @"absolute_tolerance": @(kTolerance),
      @"inputs": @"FP16, expanded once to FP32 for Accelerate SGEMM. All outputs FP32.",
      @"hardware_accelerator_verified": @NO,
      @"background": @"Identical FP32 affine updates. Logical bytes count one read and one write per element. No hardware counter.",
      @"timing": @"Wall includes encoding, submit, wait and selected copies. Shared buffers remain resident. Final output checked outside timing."}];
    int status = 0;
    try {
      auto device = MTLCreateSystemDefaultDevice();
      auto queue = [device newCommandQueue];
      report[@"device"] = device.name ? device.name : @"none";
      report[@"unified_memory"] = @(device.hasUnifiedMemory);
      if (!queue) [errors addObject:@"Metal unavailable, running Accelerate control only"];
      auto plain = compile(queue ? device : nil, false, errors);
      auto mpp = compile(queue ? device : nil, true, errors);
      report[@"shader_compiled"] = @(plain != nil);
      report[@"tensorops_compiled"] = @(mpp != nil);
      std::map<int, Calibration> calibration;
      std::map<int, Policy> policies;
      // Measure both orders to reveal heating and phase-order effects.
      for (int index : {0, 1, 2, 2, 1, 0}) {
        const int block = static_cast<int>(blocks.count);
        const bool training = block < 3;
        if (block == 3)
          for (const auto& [n, costs] : calibration) policies.try_emplace(n, costs);
        NSString* condition = index == 0 ? @"idle" : index == 1 ? @"small" : @"large";
        const unsigned seed = training ? 42u : 73u;
        const std::size_t bytes = index == 0 ? 0 : index == 1 ? 32*1024 : 64*1024*1024;
        Pressure pressure(bytes);
        auto rows = [NSMutableArray array];
        for (int n : {128, 384, 448, 512, 1024}) {
          if (training) calibration.try_emplace(n);
          Input data(n, queue ? device : nil, seed);
          // Use fresh timings for both policies, even when they select the same path.
          // These runs precede all held-out per-path measurements for this shape.
          if (!training) {
            const auto& policy = policies.at(n);
            for (int io : {0, 1}) {
              const bool contextFirst = (block + n/64 + io) % 2;
              auto pair = [NSMutableDictionary dictionaryWithDictionary:@{
                @"block": @(block), @"n": @(n), @"condition": condition, @"seed": @(seed),
                @"requested_io": io ? @"copy" : @"shared",
                @"first": contextFirst ? @"context" : @"shape_only"}];
              for (bool useContext : {contextFirst, !contextFirst}) {
                NSString* key = useContext ? @"context" : @"shape_only";
                try {
                  const Choice choice = useContext ? policy.contextual[index][io] : policy.fixed;
                  auto row = trial(choice, data, queue, plain, mpp, io, pressure);
                  pair[key] = row;
                  if (![row[@"correct"] boolValue]) throw std::runtime_error("numerical mismatch");
                } catch (const std::exception& error) {
                  [errors addObject:[NSString stringWithFormat:@"trial %@ %@ n=%d io=%d %s",
                                    condition, key, n, io, error.what()]];
                }
              }
              [trials addObject:pair];
            }
          }
          for (int variant = 0; variant < 5; ++variant) {
            const bool tensor = variant >= 3;
            Pipeline pipe = variant == 0 ? nil : tensor ? mpp : plain;
            if (variant && !pipe) continue;
            try {
              auto row = probe(data, queue, pipe, tensor, variant == 2 || variant == 4, pressure);
              [rows addObject:row];
              if (training && [row[@"correct"] boolValue]) {
                auto& costs = calibration[n][index];
                const double us = [row[@"median_us"] doubleValue];
                if (!variant) costs[0][0] = costs[1][0] = us;
                else costs[(variant-1)%2][tensor ? 2 : 1] = us;
              }
              if (![row[@"correct"] boolValue]) [errors addObject:[NSString stringWithFormat:
                @"%@ %@ n=%d numerical mismatch", row[@"path"], row[@"io"], n]];
            } catch (const std::exception& error) {
              [errors addObject:[NSString stringWithFormat:@"n=%d variant=%d %s", n, variant, error.what()]];
            }
          }
        }
        [blocks addObject:@{@"condition": condition, @"phase": training ? @"calibration" : @"validation",
                            @"seed": @(seed),
                            @"workers": @(index ? 4 : 0), @"bytes_per_worker": @(bytes),
                            @"checksum": @(pressure.finish()), @"rows": rows}];
      }
    } catch (const std::exception& error) {
      [errors addObject:[NSString stringWithUTF8String:error.what()]];
      status = 1;
    }
    report[@"status"] = status ? @"failed" : errors.count ? @"partial" : @"ok";
    NSData* json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nil];
    if (!json) { std::puts("{\"status\":\"failed\",\"errors\":[\"JSON encoding failed\"]}"); return 1; }
    std::fwrite(json.bytes, 1, json.length, stdout);
    std::putchar('\n');
    return status;
  }
}
