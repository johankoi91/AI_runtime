// Standalone macOS probe. Link Foundation, Metal and Accelerate, using ARC and C++20.
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/signpost.h>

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
  // Profiling is a separate instantiation. No counter or signpost setup in the normal probe.
  template <bool Profile = false>
  double gpu(id<MTLCommandQueue> queue, Pipeline pipeline, bool tensor, bool copy,
             id<MTLCounterSampleBuffer> buffer = nil, bool stage = false) {
    @autoreleasepool {
      if (copy) {
        std::memcpy(x.contents, a.data(), a.size()*2);
        std::memcpy(y.contents, b.data(), b.size()*2);
      }
      auto command = [queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder = nil;
      if constexpr (Profile) {
        command.label = tensor ? @"VoiceFlow.TensorOps" : @"VoiceFlow.Shader";
        if (buffer && stage) {
          auto pass = [MTLComputePassDescriptor computePassDescriptor];
          auto attachment = pass.sampleBufferAttachments[0];
          attachment.sampleBuffer = buffer;
          attachment.startOfEncoderSampleIndex = 0;
          attachment.endOfEncoderSampleIndex = 1;
          encoder = [command computeCommandEncoderWithDescriptor:pass];
        } else {
          encoder = [command computeCommandEncoder];
        }
        encoder.label = command.label;
      } else {
        encoder = [command computeCommandEncoder];
      }
      if (!encoder) throw std::runtime_error("no Metal compute encoder");
      [encoder setComputePipelineState:pipeline];
      [encoder setBuffer:x offset:0 atIndex:0];
      [encoder setBuffer:y offset:0 atIndex:1];
      [encoder setBuffer:z offset:0 atIndex:2];
      [encoder setBytes:&n length:sizeof(n) atIndex:3];
      if constexpr (Profile) {
        if (buffer && !stage) [encoder sampleCountersInBuffer:buffer atSampleIndex:0 withBarrier:YES];
      }
      if (tensor) {
        const auto threads = pipeline.threadExecutionWidth * 4;
        if (threads > pipeline.maxTotalThreadsPerThreadgroup)
          throw std::runtime_error("four SIMD groups exceed the threadgroup limit");
        [encoder dispatchThreadgroups:MTLSizeMake(n/32, n/64, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      } else {
        [encoder dispatchThreads:MTLSizeMake(n,n,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
      }
      if constexpr (Profile) {
        if (buffer && !stage) [encoder sampleCountersInBuffer:buffer atSampleIndex:1 withBarrier:YES];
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

// MTLCounters.h defines fixed layouts for the three common sets. An omitted
// field still occupies space and contains MTLCounterErrorValue. Never infer an
// implementation-specific layout from the order of the advertised names.
NSDictionary* resolvedCounters(id<MTLCounterSet> set, NSData* raw) {
  if (!raw.length) throw std::runtime_error("empty resolved counter data");
  auto result = [NSMutableDictionary dictionaryWithDictionary:@{
      @"resolved_bytes": @(raw.length), @"raw_base64": [raw base64EncodedStringWithOptions:0]}];
  auto record = [&](NSString* key, uint64_t a, uint64_t b) {
    if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) {
      result[key] = NSNull.null;
    } else {
      result[key] = @{@"start": @(a), @"end": @(b), @"delta": @(b-a)};
    }
  };
  if ([set.name isEqualToString:MTLCommonCounterSetTimestamp] &&
      raw.length == 2*sizeof(MTLCounterResultTimestamp)) {
    MTLCounterResultTimestamp v[2];
    [raw getBytes:v length:sizeof(v)];
    record(@"timestamp", v[0].timestamp, v[1].timestamp);
  } else if ([set.name isEqualToString:MTLCommonCounterSetStatistic] &&
             raw.length == 2*sizeof(MTLCounterResultStatistic)) {
    MTLCounterResultStatistic v[2];
    [raw getBytes:v length:sizeof(v)];
    record(@"compute_invocations", v[0].computeKernelInvocations, v[1].computeKernelInvocations);
  } else if ([set.name isEqualToString:MTLCommonCounterSetStageUtilization] &&
             raw.length == 2*sizeof(MTLCounterResultStageUtilization)) {
    MTLCounterResultStageUtilization v[2];
    [raw getBytes:v length:sizeof(v)];
    record(@"total_cycles", v[0].totalCycles, v[1].totalCycles);
  } else {
    result[@"layout"] = @"No matching public result structure. Raw bytes retained for review.";
  }
  return result;
}

float checkShared(const Input& input) {
  const auto* out = static_cast<const float*>(input.z.contents);
  float maxError = 0;
  for (std::size_t i = 0; i < input.reference.size(); ++i) {
    const float error = std::abs(out[i] - input.reference[i]);
    if (!std::isfinite(error)) throw std::runtime_error("non-finite diagnostic output");
    maxError = std::max(maxError, error);
  }
  if (maxError > kTolerance) throw std::runtime_error("diagnostic output outside tolerance");
  return maxError;
}

void sampleSet(id<MTLCounterSet> set, id<MTLCommandQueue> queue, Pipeline plain, Pipeline mpp,
               Input& input, bool stage, NSMutableArray* rows) {
  auto desc = [MTLCounterSampleBufferDescriptor new];
  desc.counterSet = set;
  desc.storageMode = MTLStorageModeShared;
  desc.sampleCount = 2;
  desc.label = @"VoiceFlow compute interval";
  for (int run = 0; run < 3; ++run) {
    for (bool tensor : {bool(run % 2), !bool(run % 2)}) {
      @autoreleasepool {
        NSError* error = nil;
        auto buffer = [queue.device newCounterSampleBufferWithDescriptor:desc error:&error];
        if (!buffer) {
          const auto* reason = error.localizedDescription.UTF8String;
          throw std::runtime_error(reason ? reason : "counter sample buffer unavailable");
        }
        std::memset(input.z.contents, 0xff, input.z.length);
        const double gpu = input.gpu<true>(queue, tensor ? mpp : plain, tensor, false, buffer, stage);
        const auto counters = resolvedCounters(set, [buffer resolveCounterRange:NSMakeRange(0, 2)]);
        [rows addObject:@{@"repeat": @(run), @"path": tensor ? @"tensorops" : @"shader",
                           @"boundary": stage ? @"stage" : @"dispatch", @"gpu_us": @(gpu),
                           @"max_abs_error": @(checkShared(input)), @"counters": counters}];
      }
    }
  }
}

// Instruments' Metal System Trace can expose more counters than MTLDevice.
// Use separate labels and idle gaps for range selection, with no counter buffers
// attached in this mode. Report actual dispatch counts for the equal-time phases.
void tracePhases(id<MTLCommandQueue> queue, Pipeline plain, Pipeline mpp,
                 Input& input, NSMutableArray* phases) {
  auto log = os_log_create("org.airuntime.voiceflow", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
  for (bool tensor : {false, true, true, false}) {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    std::memset(input.z.contents, 0xff, input.z.length);
    auto sid = os_signpost_id_generate(log);
    const auto start = Clock::now();
    const double uptime = NSProcessInfo.processInfo.systemUptime;
    if (tensor) os_signpost_interval_begin(log, sid, "TensorOps");
    else os_signpost_interval_begin(log, sid, "Shader");
    int count = 0;
    double gpu = 0;
    do {
      gpu += input.gpu<true>(queue, tensor ? mpp : plain, tensor, false);
      ++count;
    } while (elapsed(start) < 1000000);
    if (tensor) os_signpost_interval_end(log, sid, "TensorOps");
    else os_signpost_interval_end(log, sid, "Shader");
    const double duration = elapsed(start);
    [phases addObject:@{@"path": tensor ? @"tensorops" : @"shader", @"dispatches": @(count),
                         @"start_uptime_s": @(uptime), @"wall_us": @(duration), @"sum_gpu_us": @(gpu),
                         @"max_abs_error": @(checkShared(input))}];
  }
}

// Record just one matched pair so the Metal debugger can inspect each kernel.
// The document alone does not establish Neural Accelerator instruction counts.
void capturePair(id<MTLCommandQueue> queue, Pipeline plain, Pipeline mpp,
                 Input& input, const char* path, NSMutableArray* phases) {
  auto manager = MTLCaptureManager.sharedCaptureManager;
  if (![manager supportsDestination:MTLCaptureDestinationGPUTraceDocument])
    throw std::runtime_error("GPU capture unavailable. Run with MTL_CAPTURE_ENABLED=1.");
  auto desc = [MTLCaptureDescriptor new];
  desc.captureObject = queue;
  desc.destination = MTLCaptureDestinationGPUTraceDocument;
  desc.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
  if ([NSFileManager.defaultManager fileExistsAtPath:desc.outputURL.path])
    throw std::runtime_error("capture destination already exists");
  NSError* error = nil;
  if (![manager startCaptureWithDescriptor:desc error:&error])
    throw std::runtime_error(error ? error.localizedDescription.UTF8String : "cannot start capture");
  try {
    for (bool tensor : {false, true}) {
      std::memset(input.z.contents, 0xff, input.z.length);
      input.gpu<true>(queue, tensor ? mpp : plain, tensor, false);
      const double diff = checkShared(input);
      [phases addObject:@{@"path": tensor ? @"tensorops" : @"shader", @"dispatches": @1,
                           @"max_abs_error": @(diff)}];
      if (!(diff <= kTolerance)) throw std::runtime_error("captured kernel output mismatch");
    }
  } catch (...) {
    [manager stopCapture];
    throw;
  }
  [manager stopCapture];
}

int diagnostics(bool tracing, const char* capture = nullptr) {
  auto errors = [NSMutableArray array];
  auto inventory = [NSMutableArray array];
  auto candidates = [NSMutableArray array];
  auto phases = [NSMutableArray array];
  auto gpuRows = [NSMutableArray array];
  auto report = [NSMutableDictionary dictionaryWithDictionary:@{
    @"schema": @"voiceflow.metal.counters.v1", @"mode": capture ? @"capture" : tracing ? @"trace" : @"counters",
    @"os": NSProcessInfo.processInfo.operatingSystemVersionString, @"errors": errors,
    @"counter_sets": inventory, @"candidate_names": candidates, @"phases": phases,
    @"unprofiled_controls": gpuRows, @"n": @1024, @"seed": @73, @"io": @"shared",
    @"absolute_tolerance": @(kTolerance), @"hardware_accelerator_verified": @NO,
    @"interpretation": @"Timing, shader invocation counts, GPU family and successful MPP execution alone cannot identify the physical execution unit.",
    @"instruments_counter": @"Neural Accelerator Utilization",
    @"reference": @"https://developer.apple.com/videos/play/tech-talks/111432/"}];
  int status = 0;
  try {
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("no Metal GPU");
    report[@"device"] = device.name;
    report[@"unified_memory"] = @(device.hasUnifiedMemory);
    if (@available(macOS 14.0, *)) report[@"architecture"] = device.architecture.name;
    if (@available(macOS 26.0, *)) {
      report[@"metal4_family"] = @([device supportsFamily:MTLGPUFamilyMetal4]);
      report[@"apple10_family"] = @([device supportsFamily:MTLGPUFamilyApple10]);
    }
    const bool stage = [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
    const bool dispatch = [device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
    report[@"sampling"] = @{@"stage": @(stage), @"dispatch": @(dispatch)};
    const auto sets = device.counterSets;
    for (id<MTLCounterSet> set in sets) {
      auto names = [NSMutableArray array];
      for (id<MTLCounter> counter in set.counters) {
        [names addObject:counter.name];
        auto name = [NSString stringWithFormat:@"%@ / %@", set.name, counter.name];
        for (NSString* word in @[@"neural", @"tensor", @"matrix", @"mma", @"accelerator"]) {
          if ([name localizedCaseInsensitiveContainsString:word]) {
            [candidates addObject:name];
            break;
          }
        }
      }
      [inventory addObject:@{@"name": set.name, @"counters": names, @"samples": [NSMutableArray array]}];
    }
    report[@"evidence_limit"] = !sets.count ? @"The device did not expose counter sets to this process."
        : !candidates.count ? @"No dedicated accelerator counter identified in the advertised sets."
        : @"Potential accelerator counters require documented layout and semantics before attribution.";
    auto queue = [device newCommandQueue];
    auto plain = compile(device, false, errors);
    auto mpp = compile(device, true, errors);
    report[@"shader_compiled"] = @(plain != nil);
    report[@"tensorops_compiled"] = @(mpp != nil);
    if (!queue || !plain || !mpp) throw std::runtime_error("matched GPU controls unavailable");
    report[@"shader_simd_width"] = @(plain.threadExecutionWidth);
    report[@"tensorops_simd_width"] = @(mpp.threadExecutionWidth);
    report[@"mpp_threadgroup_size"] = @(mpp.threadExecutionWidth * 4);
    Input input(1024, device, 73);
    Pressure idle(0);
    for (bool tensor : {false, true}) {
      auto row = probe(input, queue, tensor ? mpp : plain, tensor, false, idle);
      [gpuRows addObject:row];
      if (![row[@"correct"] boolValue]) throw std::runtime_error("unprofiled control failed");
    }
    if (capture) {
      capturePair(queue, plain, mpp, input, capture, phases);
    } else if (tracing) {
      tracePhases(queue, plain, mpp, input, phases);
    } else if (stage || dispatch) {
      for (NSUInteger i = 0; i < sets.count; ++i) {
        @try {
          try {
            sampleSet(sets[i], queue, plain, mpp, input, stage, inventory[i][@"samples"]);
          } catch (const std::exception& error) {
            [errors addObject:[NSString stringWithFormat:@"%@: %s", sets[i].name, error.what()]];
          }
        } @catch (NSException* exception) {
          [errors addObject:[NSString stringWithFormat:@"%@: %@", sets[i].name, exception.reason]];
        }
      }
    } else {
      report[@"sampling_limit"] = @"No supported compute stage or dispatch boundary.";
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
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc == 2 && !std::strcmp(argv[1], "--counters")) return diagnostics(false);
    if (argc == 2 && !std::strcmp(argv[1], "--trace")) return diagnostics(true);
    if (argc == 3 && !std::strcmp(argv[1], "--capture")) return diagnostics(false, argv[2]);
    if (argc != 1) {
      std::fprintf(stderr, "usage: voiceflow_metal [--counters|--trace|--capture OUTPUT.gputrace]\n");
      return 2;
    }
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
