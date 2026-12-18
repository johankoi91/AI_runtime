// Standalone comparison library. Each callback runs exactly one dynamic batch.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#ifdef VOICEFLOW_COREML_COMPARE
constexpr int capacity=128;
constexpr const char* version="1.32.0";
#else
constexpr int capacity=32;
constexpr const char* version="1.23.2";
#endif
struct BatchGraph {
  static Ort::SessionOptions options() {
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(1);
    o.SetInterOpNumThreads(1);
    o.SetExecutionMode(ORT_SEQUENTIAL);
    o.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    o.AddConfigEntry("session.intra_op.allow_spinning", "0");
    o.AddConfigEntry("session.inter_op.allow_spinning", "0");
#ifdef VOICEFLOW_COREML_COMPARE
    const char* units=std::getenv("ORT_ML_COMPUTE_UNITS");
    o.AppendExecutionProvider("CoreML",{{"ModelFormat","NeuralNetwork"},
      {"MLComputeUnits",units?units:"ALL"},{"AllowLowPrecisionAccumulationOnGPU","0"}});
    if(auto prefix=std::getenv("ORT_PROFILE"))o.EnableProfiling(prefix);
#endif
    return o;
  }
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "hush-batched-comparison"};
  Ort::Session session{env, "graph/hush-batched.onnx", options()};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int,capacity+1> histogram{};

  BatchGraph() {
    if (session.GetInputNames() != std::vector<std::string>{"packed"} ||
        session.GetOutputNames() != std::vector<std::string>{"result"})
      throw std::invalid_argument("unexpected batched Hush signature");
    for (int side : {0, 1}) {
      auto type = side ? session.GetOutputTypeInfo(0) : session.GetInputTypeInfo(0);
      auto info = type.GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          info.GetShape() != std::vector<int64_t>{-1, side ? 2272 : 1760})
        throw std::invalid_argument("expected FP32 Hush with dynamic stream count");
    }
  }
  void step(int n, float* x, float* y) {
    const char* input = "packed";
    const char* output = "result";
    const int64_t xs[]{n, 1760}, ys[]{n, 2272};
    auto src = Ort::Value::CreateTensor<float>(memory, x, n * 1760, xs, 2);
    auto dst = Ort::Value::CreateTensor<float>(memory, y, n * 2272, ys, 2);
    session.Run(Ort::RunOptions{nullptr}, &input, &src, 1, &output, &dst, 1);
    ++histogram[n];
  }
};
std::unique_ptr<BatchGraph> graph;
}  // namespace

extern "C" int onnx_open() {
  try {
    if (std::string(OrtGetApiBase()->GetVersionString()) != version) return -1;
    auto candidate = std::make_unique<BatchGraph>();
    std::vector<float> x(32 * 1760), y(32 * 2272);
    for (int n : {1, 8, 32, 8, 1}) {
      candidate->step(n, x.data(), y.data());
      if (!std::all_of(y.begin(), y.begin() + n * 2272, [](float f){return std::isfinite(f);}))
        throw std::runtime_error("invalid batched Hush warmup output");
    }
#ifdef VOICEFLOW_COREML_COMPARE
    if(std::getenv("ORT_PROFILE"))candidate->session.EndProfilingAllocated(Ort::AllocatorWithDefaultOptions{});
#endif
    candidate->histogram.fill(0);
    graph = std::move(candidate);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -1;
  }
}
extern "C" int onnx_apply(int n, float* x, float* y) {
  if (!graph || n < 1 || n > capacity || !x || !y) return -1;
  try {
    graph->step(n, x, y);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -1;
  }
}
extern "C" void onnx_close(int* histogram) {
  if (histogram && graph)
    std::copy(graph->histogram.begin(), graph->histogram.end(), histogram);
  graph.reset();
}
