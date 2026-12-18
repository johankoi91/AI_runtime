#pragma once
// Core ML network fields, compiled-model lifetime and device preference.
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

} // namespace
