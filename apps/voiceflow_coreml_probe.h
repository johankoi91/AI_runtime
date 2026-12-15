#pragma once
// Shared Hush layer, deterministic inputs and Core ML helpers for the two probe tools.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/hush_model.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr char node_name[] = "/erb_conv1/erb_conv1.1/Conv";
constexpr int channels = 16, width = 16, warmup = 10;

double elapsed_us(Clock::time_point begin) {
  return std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
}

[[noreturn]] void fail(const char* context, NSError* error) {
  throw std::runtime_error(std::string(context) + ": " +
      (error ? error.localizedDescription.UTF8String : "no error details"));
}

// Only the fields needed for this fixed Model.proto/NeuralNetwork.proto graph.
// Repeated integer fields use protobuf's unpacked encoding. Apple Silicon is little endian.
using Bytes = std::string;
Bytes varint(std::uint64_t x) {
  Bytes out;
  while (x >= 128) {
    out.push_back(static_cast<char>((x & 127) | 128));
    x >>= 7;
  }
  out.push_back(static_cast<char>(x));
  return out;
}
Bytes integer(unsigned id, std::uint64_t x) { return varint(id << 3) + varint(x); }
Bytes field(unsigned id, const Bytes& data) {
  return varint((id << 3) | 2) + varint(data.size()) + data;
}
Bytes floats(const std::vector<float>& data) {
  return field(1, Bytes(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float)));
}
Bytes model_bytes(const runtime::WeightTensor& kernel, const runtime::WeightTensor& bias, int steps) {
  const auto outputs = kernel.shape.at(0);
  const auto feature = [&](const char* name, std::size_t count) {
    const Bytes array = integer(1, 1) + integer(1, count) + integer(1, steps) +
                        integer(1, width) + integer(2, MLMultiArrayDataTypeFloat32);
    return field(1, name) + field(3, field(5, array));
  };
  const Bytes description = field(1, feature("x", channels)) + field(10, feature("y", outputs));
  const Bytes conv = integer(1, outputs) + integer(2, channels) + integer(10, 1) +
      integer(20, 1) + integer(20, 1) + integer(30, 1) + integer(30, 1) +
      integer(40, 1) + integer(40, 1) + field(50, {}) + integer(70, 1) +
      field(90, floats(kernel.values)) + field(91, floats(bias.values));
  const Bytes layer = field(1, outputs == channels ? "hush_erb_conv1_pointwise" : "hush_radix16_products") + field(2, "x") +
                      field(3, "y") + field(100, conv);
  const Bytes network = field(1, layer) + integer(5, 1);  // EXACT_ARRAY_MAPPING
  return integer(1, 4) + field(2, description) + field(500, network);
}

struct ModelFiles {
  NSURL* source = [[NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES]
      URLByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"mlmodel"]];
  NSURL* compiled = nil;
  double compile(const Bytes& bytes) {
    NSError* error = nil;
    if (![[NSData dataWithBytes:bytes.data() length:bytes.size()] writeToURL:source
        options:NSDataWritingWithoutOverwriting error:&error]) fail("save model", error);
    auto start = Clock::now();
    compiled = [MLModel compileModelAtURL:source error:&error];
    if (!compiled) fail("compile model", error);
    return elapsed_us(start);
  }
  ~ModelFiles() {
    if (compiled) [NSFileManager.defaultManager removeItemAtURL:compiled error:nil];
    [NSFileManager.defaultManager removeItemAtURL:source error:nil];
  }
};

NSDictionary* compute_plan(NSURL* compiled, MLModelConfiguration* config) {
  if (@available(macOS 14.4, *)) {
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    __block MLComputePlan* plan = nil;
    __block NSError* failure = nil;
    [MLComputePlan loadContentsOfURL:compiled configuration:config
        completionHandler:^(MLComputePlan* value, NSError* error) {
          plan = value;
          failure = error;
          dispatch_semaphore_signal(ready);
        }];
    if (dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC)))
      return @{@"status": @"timeout"};
    if (!plan) return @{@"status": @"unavailable", @"reason": failure ? failure.localizedDescription : @"unknown"};
    NSMutableArray* rows = [NSMutableArray array];
    for (MLModelStructureNeuralNetworkLayer* layer in plan.modelStructure.neuralNetwork.layers) {
      MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForNeuralNetworkLayer:layer];
      NSMutableArray* supported = [NSMutableArray array];
      for (id device in usage.supportedComputeDevices) [supported addObject:NSStringFromClass([device class])];
      NSString* preferred = usage ? NSStringFromClass([(id)usage.preferredComputeDevice class]) : nil;
      [rows addObject:@{@"name": layer.name, @"type": layer.type,
                        @"preferred": preferred ? preferred : @"unknown", @"supported": supported}];
    }
    return @{@"status": rows.count ? @"available" : @"no_neural_network_layers", @"layers": rows};
  }
  return @{@"status": @"requires_macos_14_4"};
}

struct Example {
  MLDictionaryFeatureProvider* input;
  std::vector<float> values;
  std::vector<double> reference;
};

Example make_example(int seed, NSArray<NSNumber*>* shape, const runtime::WeightTensor& w,
                     const runtime::WeightTensor& b) {
  NSError* error = nil;
  MLMultiArray* x = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:&error];
  if (!x) fail("allocate tensor", error);
  const int plane = shape[2].intValue * width;
  std::vector<float> values(channels * plane);
  for (int i = 0; i < channels * plane; ++i) {
    values[i] = static_cast<float>(0.7 * std::sin(i * 0.071 + seed) + 0.3 * std::cos(i * 0.013 - seed));
    x[i] = @(values[i]);
  }
  std::vector<double> reference(channels * plane);
  for (int out = 0; out < channels; ++out) {
    for (int i = 0; i < plane; ++i) {
      double sum = b.values[out];
      for (int in = 0; in < channels; ++in)
        sum += static_cast<double>(values[in * plane + i]) * w.values[out * channels + in];
      reference[out * plane + i] = sum;
    }
  }
  auto input = [[MLDictionaryFeatureProvider alloc]
      initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:x]} error:&error];
  if (!input) fail("construct input", error);
  return {input, std::move(values), std::move(reference)};
}

// Copy predictions in logical NCHW order, even for a padded Core ML buffer.
API_AVAILABLE(macos(12.3))
void materialize(MLMultiArray* y, NSArray<NSNumber*>* expected, float* dest) {
  if (y.dataType != MLMultiArrayDataTypeFloat32 || ![y.shape isEqualToArray:expected])
    throw std::runtime_error("unexpected output shape or precision");
  const int t = expected[2].intValue;
  [y getBytesWithHandler:^(const void* data, NSInteger) {
    const float* values = static_cast<const float*>(data);
    NSArray<NSNumber*>* strides = y.strides;
    const NSInteger sc = strides[1].integerValue, st = strides[2].integerValue, sw = strides[3].integerValue;
    const int count = expected[1].intValue;
    for (int c = 0; c < count; ++c)
      for (int h = 0; h < t; ++h)
        for (int x = 0; x < width; ++x)
          dest[(c * t + h) * width + x] = values[c * sc + h * st + x * sw];
  }];
}

int number(const char* text, int maximum) {
  std::size_t consumed = 0;
  const int n = std::stoi(text, &consumed);
  if (consumed != std::strlen(text) || n < 1 || n > maximum)
    throw std::invalid_argument("expected an integer in 1.." + std::to_string(maximum));
  return n;
}
}  // namespace
