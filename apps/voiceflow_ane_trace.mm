// Hardware profiling of the same layer and inputs used by voiceflow_coreml.
#include "voiceflow_coreml_probe.h"

#import <os/signpost.h>
#include <array>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace {
constexpr int trace_steps = 32;
constexpr int rest_ms = 1000;

// A separate stress control, not the Hush graph. Reuse the real pointwise
// weights and bias in each layer. The bounded nonlinearity avoids overflow
// and prevents replacing the chain with one composed linear map.
Bytes stress_model(const runtime::WeightTensor& w, const runtime::WeightTensor& b, int depth) {
  const auto array = integer(1, 1) + integer(1, channels) + integer(1, trace_steps) +
                     integer(1, width) + integer(2, MLMultiArrayDataTypeFloat32);
  auto feature = [&](const char* key) { return field(1, key) + field(3, field(5, array)); };
  const auto conv = integer(1, channels) + integer(2, channels) + integer(10, 1) +
      integer(20, 1) + integer(20, 1) + integer(30, 1) + integer(30, 1) +
      integer(40, 1) + integer(40, 1) + field(50, {}) + integer(70, 1) +
      field(90, floats(w.values)) + field(91, floats(b.values));
  Bytes network;
  Bytes input = "x";
  for (int i = 0; i < depth; ++i) {
    const Bytes tag = std::to_string(i), c = "conv_" + tag, a = "act_" + tag;
    const Bytes output = i + 1 == depth ? "y" : c;
    network += field(1, field(1, c) + field(2, input) + field(3, output) + field(100, conv));
    if (i + 1 < depth) {
      network += field(1, field(1, a) + field(2, c) + field(3, a) + field(130, field(30, {}))); // tanh
      input = a;
    }
  }
  return integer(1, 4) + field(2, field(1, feature("x")) + field(10, feature("y"))) +
         field(500, network + integer(5, 1));
}

struct Stamp {
  std::uint64_t wall = clock_gettime_nsec_np(CLOCK_REALTIME);
  std::uint64_t uptime = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
};

API_AVAILABLE(macos(13.0))
int trace(int argc, char** argv) {
  if (argc < 2 || argc > 5)
    throw std::invalid_argument("usage: voiceflow_ane_trace MODEL [segment_ms=2500] [rounds=2] [depth=1]");
  const auto duration = argc > 2 ? number(argv[2], 30000) : 2500;
  const auto rounds = argc > 3 ? number(argv[3], 20) : 2;
  const auto depth = argc > 4 ? number(argv[4], 128) : 1;
  auto log = os_log_create("org.voiceflow.hardware", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
  const auto hush = runtime::HushModel::load_for_inspection(argv[1]);
  const auto& g = hush.encoder;
  auto it = std::find_if(g.nodes.begin(), g.nodes.end(), [](const auto& n) { return n.name == node_name; });
  if (it == g.nodes.end() || it->op_type != "Conv" || it->inputs.size() != 3 ||
      g.attribute(*it, "group").integer != 1 ||
      g.attribute(*it, "strides").integers != std::vector<std::int64_t>{1, 1} ||
      g.attribute(*it, "pads").integers != std::vector<std::int64_t>{0, 0, 0, 0})
    throw std::runtime_error("expected the Hush pointwise encoder convolution");
  const auto& w = g.initializer(it->inputs[1]);
  const auto& b = g.initializer(it->inputs[2]);
  if (w.shape != std::vector<std::size_t>{16, 16, 1, 1} || b.shape != std::vector<std::size_t>{16})
    throw std::runtime_error("unexpected weight dimensions");
  ModelFiles files;
  files.compile(depth == 1 ? model_bytes(w, b, trace_steps) : stress_model(w, b, depth));
  NSArray<NSNumber*>* shape = @[@1, @(channels), @(trace_steps), @(width)];
  std::vector<Example> examples;
  for (int i = 0; i < 4; ++i) examples.push_back(make_example(i, shape, w, b));
  std::vector<float> output(examples[0].reference.size());
  NSArray<NSString*>* labels = @[@"cpuOnly", @"cpuAndNeuralEngine", @"all"];
  const MLComputeUnits units[] = {MLComputeUnitsCPUOnly, MLComputeUnitsCPUAndNeuralEngine, MLComputeUnitsAll};
  NSMutableArray<MLModel*>* models = [NSMutableArray array];
  NSMutableDictionary* plans = [NSMutableDictionary dictionary];
  auto predict = [&](int index, std::size_t example) {
    @autoreleasepool {
      NSError* error = nil;
      auto prediction = [models[index] predictionFromFeatures:examples[example % examples.size()].input error:&error];
      if (!prediction) fail("prediction", error);
      materialize([prediction featureValueForName:@"y"].multiArrayValue, shape, output.data());
    }
  };
  for (int i = 0; i < 3; ++i) {
    MLModelConfiguration* config = [MLModelConfiguration new];
    config.computeUnits = units[i];
    config.modelDisplayName = [NSString stringWithFormat:@"VoiceFlow-%@-depth%d", labels[i], depth];
    NSError* error = nil;
    MLModel* model = [MLModel modelWithContentsOfURL:files.compiled configuration:config error:&error];
    if (!model) fail("load model", error);
    [models addObject:model];
    plans[labels[i]] = compute_plan(files.compiled, config);
    for (int j = 0; j < warmup; ++j) predict(i, j);
    if (!std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }))
      throw std::runtime_error("non-finite warmup output");
  }

  NSMutableArray* segments = [NSMutableArray array];
  auto phase = [&](int round, int index) {
    const bool idle = index < 0;
    NSString* name = idle ? @"idle" : labels[index];
    const int requested = idle ? rest_ms : duration;
    const auto sid = os_signpost_id_generate(log);
    std::fprintf(stderr, "round=%d configuration=%s depth=%d segment_ms=%d\n",
                 round, name.UTF8String, depth, requested);
    os_signpost_interval_begin(log, sid, "VoiceFlowCoreML", "configuration=%{public}s round=%d depth=%d",
                               name.UTF8String, round, depth);
    const Stamp start;
    const auto end_at = start.uptime + static_cast<std::uint64_t>(requested) * 1000000;
    std::size_t count = 0;
    double checksum = 0;
    if (idle) {
      std::this_thread::sleep_for(std::chrono::milliseconds(requested));
    } else {
      do {
        predict(index, count);
        checksum += output[count % output.size()];
        ++count;
      } while (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < end_at);
    }
    const Stamp stop;
    os_signpost_interval_end(log, sid, "VoiceFlowCoreML", "configuration=%{public}s predictions=%llu",
                             name.UTF8String, static_cast<unsigned long long>(count));
    if (!std::isfinite(checksum)) throw std::runtime_error("non-finite output checksum");
    [segments addObject:@{@"round": @(round), @"configuration": name, @"predictions": @(count),
        @"start_epoch_ns": @(start.wall), @"end_epoch_ns": @(stop.wall),
        @"start_uptime_ns": @(start.uptime), @"end_uptime_ns": @(stop.uptime),
        @"duration_ms": @((stop.uptime - start.uptime) / 1e6), @"checksum": @(checksum)}];
  };
  for (int r = 1; r <= rounds; ++r) {
    for (int i : std::array<int, 3>{0, 1, 2}) {
      phase(r, -1);
      phase(r, i);
    }
  }
  phase(rounds, -1);

  NSDictionary* report = @{
    @"pid": @(getpid()), @"node": [NSString stringWithUTF8String:node_name],
    @"workload": depth == 1 ? @"Hush pointwise convolution" : @"synthetic repeated Hush weights with tanh between layers",
    @"input_shape_nchw": shape, @"depth": @(depth), @"rounds": @(rounds), @"segment_ms": @(duration),
    @"idle_ms": @(rest_ms), @"warmup_per_model": @(warmup), @"synthetic_activations": @YES,
    @"clock": @"CLOCK_REALTIME and CLOCK_UPTIME_RAW in ns", @"signpost": @"org.voiceflow.hardware / VoiceFlowCoreML",
    @"plans": plans, @"segments": segments,
    @"scope": @"Configuration and plan preferences only. Correlate segments with independent runtime traces."};
  NSError* error = nil;
  NSData* data = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:&error];
  if (!data) fail("JSON", error);
  std::fwrite(data.bytes, 1, data.length, stdout);
  std::fputc('\n', stdout);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (@available(macOS 13.0, *)) return trace(argc, argv);
      throw std::runtime_error("macOS 13.0 or newer required");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "voiceflow_ane_trace: %s\n", e.what());
      return 1;
    }
  }
}
