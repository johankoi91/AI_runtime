// Standalone Core ML probe: a single static Hush encoder convolution.
// Usage: voiceflow_coreml HUSH_BUNDLE [iterations=100] [time_steps=1] [--compensated]
#include "voiceflow_coreml_probe.h"

namespace {
constexpr double atol = 0.003, rtol = 0.005;

// A single expanded Core ML convolution computes every digit-pair product.
// x ≈ sx * sum(x_i / 16^i), and likewise for the weights. All digits are
// integers in [-8, 8]. For this 16-channel layer any partial dot product has
// magnitude <= 16*8*8 = 1024, exactly representable even in IEEE binary16.
// The runtime implementation may still differ, so test every assembled output.
constexpr int digits = 6;
double digit_scale(const std::vector<float>& values) {
  double peak = 0;
  for (float v : values) {
    if (!std::isfinite(v)) throw std::runtime_error("non-finite convolution operand");
    peak = std::max(peak, std::abs(double(v)));
  }
  return peak == 0 ? 1.0 : std::ldexp(1.0, std::ilogb(peak) - 2);
}

void split_digits(double value, float* dest, std::size_t stride) {
  for (int d = 0; d < digits; ++d) {
    const double part = std::nearbyint(value);
    dest[d * stride] = static_cast<float>(part);
    value = (value - part) * 16;
  }
}

struct Compensated {
  const std::vector<float>& bias;
  const double weight_scale;
  const int plane;
  MLMultiArray* x;
  MLDictionaryFeatureProvider* input;
  NSArray<NSNumber*>* output_shape;
  std::vector<float> products;
  ModelFiles files;
  double compile_us;

  Compensated(const runtime::WeightTensor& w, const runtime::WeightTensor& b, int steps)
      : bias(b.values), weight_scale(digit_scale(w.values)), plane(steps * width),
        products(channels * digits * digits * plane) {
    auto weight_digits = w;
    weight_digits.shape[0] *= digits;
    weight_digits.values.resize(w.values.size() * digits);
    for (std::size_t i = 0; i < w.values.size(); ++i)
      split_digits(w.values[i] / weight_scale, weight_digits.values.data() + i, w.values.size());
    auto zero = b;
    zero.shape[0] *= digits;
    zero.values.assign(channels * digits, 0);
    compile_us = files.compile(model_bytes(weight_digits, zero, steps * digits));
    NSError* error = nil;
    x = [[MLMultiArray alloc] initWithShape:@[@1, @(channels), @(steps * digits), @(width)]
                                   dataType:MLMultiArrayDataTypeFloat32 error:&error];
    if (!x) fail("allocate packed input", error);
    input = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:x]} error:&error];
    if (!input) fail("create packed feature provider", error);
    output_shape = @[@1, @(channels * digits), @(steps * digits), @(width)];
  }

  API_AVAILABLE(macos(12.3))
  double pack(const std::vector<float>& values) {
    const double scale = digit_scale(values);
    const int area = plane;
    [x getMutableBytesWithHandler:^(void* buffer, NSInteger, NSArray<NSNumber*>* strides) {
      auto dest = static_cast<float*>(buffer);
      const auto sc = strides[1].integerValue, st = strides[2].integerValue, sw = strides[3].integerValue;
      for (int c = 0; c < channels; ++c)
        for (int i = 0; i < area; ++i)
          split_digits(values[c * area + i] / scale, dest + c * sc + (i / width) * st + (i % width) * sw,
                       (area / width) * st);
    }];
    return scale;
  }

  // No reference, CPU dot product, or correction selected by ground truth.
  // Weight digits occupy output channels, input digits occupy spatial rows.
  void combine(double input_scale, float* dest) const {
    for (int c = 0; c < channels; ++c) {
      for (int i = 0; i < plane; ++i) {
        double sum = 0;
        for (int w = digits - 1; w >= 0; --w) {
          double row = 0;
          const auto base = (w * channels + c) * digits * plane + i;
          for (int d = digits - 1; d >= 0; --d) row = row / 16 + products[base + d * plane];
          sum = sum / 16 + row;
        }
        dest[c * plane + i] = static_cast<float>(sum * weight_scale * input_scale + bias[c]);
      }
    }
  }
};

API_AVAILABLE(macos(13.0))
NSDictionary* measure(NSURL* compiled, NSString* label, MLComputeUnits units, int iterations,
                      NSArray<NSNumber*>* shape, const std::vector<Example>& examples,
                      Compensated* packed) {
  MLModelConfiguration* config = [MLModelConfiguration new];
  config.computeUnits = units;
  NSError* error = nil;
  auto start = Clock::now();
  MLModel* model = [MLModel modelWithContentsOfURL:compiled configuration:config error:&error];
  if (!model) fail("load model", error);
  const double load_us = elapsed_us(start);
  std::vector<double> times;
  std::vector<float> output(examples.front().reference.size());
  double max_error = 0, sum_sq = 0, first_us = 0;
  std::size_t violations = 0;
  for (int i = 0; i < warmup + iterations; ++i) {
    @autoreleasepool {
      const auto& example = examples[i % examples.size()];
      start = Clock::now();
      const double scale = packed ? packed->pack(example.values) : 1;
      auto prediction = [model predictionFromFeatures:(packed ? packed->input : example.input) error:&error];
      if (!prediction) fail("predict", error);
      auto y = [prediction featureValueForName:@"y"].multiArrayValue;
      if (packed) {
        materialize(y, packed->output_shape, packed->products.data());
        packed->combine(scale, output.data());
      } else {
        materialize(y, shape, output.data());
      }
      const double us = elapsed_us(start);
      if (!i) first_us = us;
      if (i < warmup) continue;
      times.push_back(us);
      for (std::size_t j = 0; j < output.size(); ++j) {
        const double delta = std::abs(output[j] - example.reference[j]);
        if (!std::isfinite(delta)) throw std::runtime_error("non-finite output or reference");
        max_error = std::max(max_error, delta);
        sum_sq += delta * delta;
        violations += delta > atol + rtol * std::abs(example.reference[j]);
      }
    }
  }
  auto samples = [NSMutableArray arrayWithCapacity:times.size()];
  for (double t : times) [samples addObject:@(t)];
  std::sort(times.begin(), times.end());
  auto quantile = [&](double p) { return times[static_cast<std::size_t>(std::ceil(p * times.size())) - 1]; };
  return @{@"configuration": label, @"status": violations ? @"accuracy_failed" : @"ok",
           @"load_us": @(load_us), @"first_prediction_us": @(first_us),
           @"p50_us": @(quantile(0.50)), @"p95_us": @(quantile(0.95)), @"p99_us": @(quantile(0.99)),
           @"max_abs_error": @(max_error), @"rmse": @(std::sqrt(sum_sq / (iterations * output.size()))),
           @"violations": @(violations), @"samples_us": samples, @"compute_plan": compute_plan(compiled, config)};
}

API_AVAILABLE(macos(13.0))
int run(int argc, char** argv) {
  const bool compensate = argc > 1 && std::strcmp(argv[argc - 1], "--compensated") == 0;
  if (compensate) --argc;
  if (argc < 2 || argc > 4)
    throw std::invalid_argument("usage: voiceflow_coreml HUSH_BUNDLE [iterations=100] [time_steps=1] [--compensated]");
  const int iterations = argc > 2 ? number(argv[2], 100000) : 100;
  const int steps = argc > 3 ? number(argv[3], 32) : 1;
  const auto hush = runtime::HushModel::load_for_inspection(argv[1]);
  const auto& encoder = hush.encoder;
  const auto it = std::find_if(encoder.nodes.begin(), encoder.nodes.end(),
                               [](const auto& node) { return node.name == node_name; });
  if (it == encoder.nodes.end() || it->op_type != "Conv" || it->inputs.size() != 3 ||
      encoder.attribute(*it, "group").integer != 1 ||
      encoder.attribute(*it, "strides").integers != std::vector<std::int64_t>{1, 1} ||
      encoder.attribute(*it, "pads").integers != std::vector<std::int64_t>{0, 0, 0, 0})
    throw std::runtime_error("unsupported Hush ERB convolution");
  const auto& kernel = encoder.initializer(it->inputs[1]);
  const auto& bias = encoder.initializer(it->inputs[2]);
  if (kernel.shape != std::vector<std::size_t>{16, 16, 1, 1} || bias.shape != std::vector<std::size_t>{16})
    throw std::runtime_error("unexpected Hush ERB weight dimensions");

  ModelFiles files;
  NSError* error = nil;
  const double compile_us = files.compile(model_bytes(kernel, bias, steps));

  NSArray<NSNumber*>* shape = @[@1, @(channels), @(steps), @(width)];
  std::vector<Example> examples;
  for (int seed = 0; seed < 4; ++seed) examples.push_back(make_example(seed, shape, kernel, bias));
  auto suite = [&](NSURL* compiled, Compensated* packed) {
    NSMutableArray* results = [NSMutableArray array];
    bool ok = true;
    auto test = [&](NSString* label, MLComputeUnits units) {
      @autoreleasepool {
        try {
          NSDictionary* row = measure(compiled, label, units, iterations, shape, examples, packed);
          [results addObject:row];
          ok &= [row[@"status"] isEqual:@"ok"];
        } catch (const std::exception& e) {
          ok = false;
          [results addObject:@{@"configuration": label, @"status": @"error",
                               @"error": [NSString stringWithUTF8String:e.what()]}];
        }
      }
    };
    test(@"cpuOnly", MLComputeUnitsCPUOnly);
    test(@"cpuAndNeuralEngine", MLComputeUnitsCPUAndNeuralEngine);
    test(@"all", MLComputeUnitsAll);
    return [@{@"results": results, @"passed": @(ok)} mutableCopy];
  };
  NSMutableDictionary* report = suite(files.compiled, nullptr);
  [report addEntriesFromDictionary:@{
      @"node": [NSString stringWithUTF8String:node_name], @"input_shape_nchw": shape,
      @"source": @"Hush enc.onnx weights and bias, four synthetic input activations",
      @"reference": @"float64 scalar 1x1 cross-correlation", @"atol": @(atol), @"rtol": @(rtol),
      @"timed_region": @"synchronous prediction and output copy, prebuilt input provider",
      @"device_evidence": @"MLComputePlan preferences only. Actual hardware execution unverified.",
      @"compile_us": @(compile_us), @"warmup": @(warmup), @"iterations": @(iterations)}];
  bool ok = [report[@"passed"] boolValue];
  if (compensate) {
    NSMutableDictionary* candidate;
    try {
      Compensated packed(kernel, bias, steps);
      candidate = suite(packed.files.compiled, &packed);
      [candidate addEntriesFromDictionary:@{
          @"compile_us": @(packed.compile_us), @"input_shape_nchw": packed.x.shape,
          @"output_shape_nchw": packed.output_shape,
          @"weight_scale": @(packed.weight_scale), @"digits": @(digits),
          @"mac_multiplier": @(digits * digits),
          @"timed_region": @"CPU input packing, one Core ML prediction, expanded output copy, CPU float64 recombination and bias"}];
    } catch (const std::exception& e) {
      candidate = [@{@"passed": @NO, @"results": @[], @"error": [NSString stringWithUTF8String:e.what()]} mutableCopy];
    }
    candidate[@"method"] = @"signed_radix16";
    candidate[@"atol"] = @(atol);
    candidate[@"rtol"] = @(rtol);
    candidate[@"production_enabled"] = @NO;
    candidate[@"device_evidence"] = report[@"device_evidence"];
    report[@"compensated"] = candidate;
    ok &= [candidate[@"passed"] boolValue];
  }
  NSData* json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:&error];
  if (!json) fail("encode report", error);
  std::fwrite(json.bytes, 1, json.length, stdout);
  std::fputc('\n', stdout);
  return ok ? 0 : 2;
}
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (@available(macOS 13.0, *)) return run(argc, argv);
      throw std::runtime_error("macOS 13.0 or newer required");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "voiceflow_coreml: %s\n", e.what());
      return 1;
    }
  }
}
