#include "runtime/hush_device_projection.h"

#import <Metal/Metal.h>
#include "hush_coreml_model.h"
#include "runtime/graph_partition.h"


#include <array>
#include <utility>

namespace runtime {
namespace {
constexpr int inputs = 256, outputs = 640, tile_columns = 32;
constexpr std::size_t input_bytes = inputs * sizeof(float);
constexpr std::size_t output_bytes = outputs * sizeof(float);
using Pipeline = id<MTLComputePipelineState>;

const std::vector<float>& projection_weights(const HushModel& model) {
  const auto& graph = model.df_decoder;
  const auto part = find_hush_df_projection(graph);
  if (!part) throw std::invalid_argument("unsupported DF projection");
  const auto& w = graph.initializer(graph.nodes.at(part->nodes.front()).inputs.at(1));
  if (w.shape != std::vector<std::size_t>{1, inputs, outputs} || w.values.size() != inputs * outputs ||
      !std::all_of(w.values.begin(), w.values.end(), [](float x) { return std::isfinite(x); }))
    throw std::invalid_argument("invalid Hush DF projection weights");
  return w.values;
}

constexpr char shader_source[] = R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void project_df(device const float* x [[buffer(0)]],
                       device const float* w [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant uint& activate [[buffer(3)]],
                       uint j [[thread_position_in_grid]]) {
    float sum = 0.0f;
    for (uint k=0; k<256; ++k) sum = fma(x[k], w[k*640+j], sum);
    y[j] = activate ? tanh(sum) : sum;
}
)metal";

// Evaluate W^T x. Split each FP32 operand into hi + lo / 1024, retaining
// all four partial products in FP32. The first two columns represent one
// actual input step; the remaining 30 are zero padding for MPP's 64x32 tile.
// Padding is never counted as extra audio or as additional useful projections.
constexpr char tensor_source[] = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void split_df(device const float* x [[buffer(0)]], device half* parts [[buffer(1)]],
                     uint k [[thread_position_in_grid]]) {
    half hi = half(x[k]);
    parts[32*k] = hi;
    parts[32*k+1] = half((x[k]-float(hi))*1024.0f);
}
kernel void multiply_df(device half* w [[buffer(0)]], device half* x [[buffer(1)]],
                        device float* products [[buffer(2)]],
                        uint g [[threadgroup_position_in_grid]]) {
    using dims = dextents<int, 2>;
    tensor<device half, dims, tensor_inline> A(w, dims(256, 1280));
    tensor<device half, dims, tensor_inline> B(x, dims(32, 256));
    tensor<device float, dims, tensor_inline> C(products, dims(32, 1280));
    auto left = A.slice(0, int(g)*64);
    auto right = B.slice(0, 0);
    auto dst = C.slice(0, int(g)*64);
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent),
                                              false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(left, right, dst);
}
kernel void merge_df(device const float* products [[buffer(0)]], device float* y [[buffer(1)]],
                     constant uint& activate [[buffer(2)]], uint j [[thread_position_in_grid]]) {
    const uint high = 32*j, low = 32*(j+640);
    const float sum = products[high] +
        (products[high+1] + products[low] + products[low+1]/1024.0f)/1024.0f;
    y[j] = activate ? tanh(sum) : sum;
}
)metal";

id<MTLBuffer> allocate(id<MTLDevice> gpu, std::size_t bytes) {
  auto b = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!b || !b.contents) throw std::runtime_error("cannot allocate shared DF tensor");
  return b;
}

struct MetalProjection {
  id<MTLCommandQueue> queue = nil;
  id<MTLBuffer> x = nil, y = nil, w = nil, packed = nil, products = nil;
  Pipeline multiply = nil, split = nil, merge = nil;
  NSUInteger group = 0;

  MetalProjection(const std::vector<float>& weights, bool tensor) {
    auto gpu = MTLCreateSystemDefaultDevice();
    queue = [gpu newCommandQueue];
    if (!queue) throw std::runtime_error("no Metal device or command queue");
    auto options = [MTLCompileOptions new];
    if (tensor) {
      if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
      else throw std::runtime_error("TensorOps requires macOS 26 or newer");
    }
    NSError* error = nil;
    auto source = [NSString stringWithUTF8String:tensor ? tensor_source : shader_source];
    auto library = [gpu newLibraryWithSource:source options:options error:&error];
    if (!library) fail("compile DF projection", error);
    auto compile = [&](NSString* name) -> Pipeline {
      NSError* err = nil;
      auto function = [library newFunctionWithName:name];
      if (!function) throw std::runtime_error("missing Metal DF function");
      auto pipeline = [gpu newComputePipelineStateWithFunction:function error:&err];
      if (!pipeline) fail("create DF pipeline", err);
      return pipeline;
    };
    x = allocate(gpu, input_bytes);
    y = allocate(gpu, output_bytes);
    if (!tensor) {
      multiply = compile(@"project_df");
      w = allocate(gpu, weights.size() * sizeof(float));
      std::memcpy(w.contents, weights.data(), w.length);
      return;
    }
    split = compile(@"split_df");
    multiply = compile(@"multiply_df");
    merge = compile(@"merge_df");
    group = 4 * multiply.threadExecutionWidth;
    if (group > multiply.maxTotalThreadsPerThreadgroup)
      throw std::runtime_error("TensorOps requires four SIMD groups per threadgroup");
    w = allocate(gpu, 2 * weights.size() * sizeof(__fp16));
    packed = allocate(gpu, inputs * tile_columns * sizeof(__fp16));
    products = allocate(gpu, 2 * outputs * tile_columns * sizeof(float));
    std::memset(packed.contents, 0, packed.length);
    auto* parts = static_cast<__fp16*>(w.contents);
    for (int j = 0; j < outputs; ++j)
      for (int k = 0; k < inputs; ++k) {
        const float v = weights[k * outputs + j];
        const int i = j * inputs + k;
        parts[i] = static_cast<__fp16>(v);
        parts[weights.size() + i] = static_cast<__fp16>((v - float(parts[i])) * 1024.f);
        if (!std::isfinite(float(parts[i])) || !std::isfinite(float(parts[weights.size() + i])))
          throw std::runtime_error("DF weight outside compensated FP16 range");
      }
  }

  void execute(bool activate, ProjectionStats& stats, id<MTLBuffer> mapped) const {
    auto command = [queue commandBuffer];
    auto enc = [command computeCommandEncoder];
    if (!enc) throw std::runtime_error("cannot encode DF projection");
    const std::uint32_t flag = activate;
    const auto io = [&](Pipeline pipeline, id<MTLBuffer> a, id<MTLBuffer> b) {
      [enc setComputePipelineState:pipeline];
      [enc setBuffer:a offset:0 atIndex:0];
      [enc setBuffer:b offset:0 atIndex:1];
    };
    if (split) {
      command.label = @"VoiceFlow.DF.TensorOps";
      io(split, mapped ?: x, packed);
      [enc dispatchThreads:MTLSizeMake(inputs, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(split.threadExecutionWidth, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      io(multiply, w, packed);
      [enc setBuffer:products offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(2 * outputs / 64, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      io(merge, products, y);
      [enc setBytes:&flag length:sizeof(flag) atIndex:2];
    } else {
      command.label = @"VoiceFlow.DF.Shader";
      io(multiply, mapped ?: x, w);
      [enc setBuffer:y offset:0 atIndex:2];
      [enc setBytes:&flag length:sizeof(flag) atIndex:3];
    }
    Pipeline last = split ? merge : multiply;
    [enc dispatchThreads:MTLSizeMake(outputs, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(last.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) fail("execute DF projection", command.error);
    stats.gpu_us = (command.GPUEndTime - command.GPUStartTime) * 1e6;
  }
};

// Core ML represents the 256x640 grouped linear layer as a bias-free 1x1
// convolution. The input and output are NCHW, so W[in,out] -> kernel[out,in].
Bytes coreml_graph(const std::vector<float>& weights, bool activate) {
  auto feature = [](const char* name, int count) {
    const auto shape = integer(1,1) + integer(1,count) + integer(1,1) + integer(1,1) +
                       integer(2,MLMultiArrayDataTypeFloat32);
    return field(1,name) + field(3,field(5,shape));
  };
  std::vector<float> kernel(weights.size());
  for (int j=0; j<outputs; ++j)
    for (int k=0; k<inputs; ++k) kernel[j*inputs+k] = weights[k*outputs+j];
  const auto conv = integer(1,outputs) + integer(2,inputs) + integer(10,1) +
      integer(20,1) + integer(20,1) + integer(30,1) + integer(30,1) +
      integer(40,1) + integer(40,1) + field(50,{}) + field(90,floats(kernel));
  Bytes net = field(1,field(1,"df_out") + field(2,"x") +
                        field(3,activate ? "projection" : "y") + field(100,conv));
  if (activate)
    net += field(1,field(1,"df_tanh") + field(2,"projection") + field(3,"y") +
                   field(130,field(30,{})));
  return integer(1,4) + field(2,field(1,feature("x",inputs)) + field(10,feature("y",outputs))) +
         field(500,net + integer(5,1));
}

struct CoreProjection {
  // Declare backing memory first so the system wrappers release before it.
  alignas(64) std::array<float,inputs> x{};
  alignas(64) std::array<float,outputs> y{};
  ModelFiles files[2];
  MLModel* models[2] = {nil, nil};
  std::string preference[2];
  MLDictionaryFeatureProvider* provider = nil;
  MLMultiArray* backing = nil;
  MLPredictionOptions* options = nil;

  explicit CoreProjection(const std::vector<float>& weights) {
    auto config = [MLModelConfiguration new];
    if (@available(macOS 13.0, *)) config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    else throw std::runtime_error("Core ML CPU and Neural Engine requires macOS 13 or newer");
    for (int i=0; i<2; ++i) {
      files[i].compile(coreml_graph(weights, i != 0));
      NSError* error = nil;
      models[i] = [MLModel modelWithContentsOfURL:files[i].compiled configuration:config error:&error];
      if (!models[i]) fail("load Core ML DF projection", error);
      NSDictionary* plan = compute_plan(files[i].compiled, config);
      NSArray* layers = plan[@"layers"];
      NSString* first = layers.count ? layers[0][@"preferred"] : nil;
      preference[i] = first.length ? first.UTF8String : "unknown";
      for (NSDictionary* layer in layers) {
        NSString* preferred = layer[@"preferred"];
        if (preferred.length && ![preferred isEqualToString:first]) preference[i] = "mixed";
      }
    }
    auto wrap = [](float* storage, int count) {
      NSError* error = nil;
      auto array = [[MLMultiArray alloc] initWithDataPointer:storage shape:@[@1,@(count),@1,@1]
          dataType:MLMultiArrayDataTypeFloat32 strides:@[@(count),@1,@1,@1] deallocator:nil error:&error];
      if (!array) fail("wrap Core ML DF tensor", error);
      return array;
    };
    NSError* error = nil;
    auto input = wrap(x.data(), inputs);
    backing = wrap(y.data(), outputs);
    provider = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"x":[MLFeatureValue featureValueWithMultiArray:input]} error:&error];
    if (!provider) fail("create Core ML DF input", error);
    options = [MLPredictionOptions new];
    options.outputBackings = @{@"y":backing};
  }

  void execute(bool activate, ProjectionStats& stats, MLDictionaryFeatureProvider* mapped) {
    NSError* error = nil;
    auto prediction = [models[activate] predictionFromFeatures:(mapped ?: provider) options:options error:&error];
    if (!prediction) fail("predict Core ML DF projection", error);
    auto result = [prediction featureValueForName:@"y"].multiArrayValue;
    if (result.dataType != MLMultiArrayDataTypeFloat32 ||
        ![result.shape isEqualToArray:@[@1,@(outputs),@1,@1]])
      throw std::runtime_error("unexpected Core ML DF output shape or dtype");
    if (result == backing) return;
    // Output backing is a hint. Account for the host read even if Core ML
    // chooses a padded or privately allocated tensor on a particular device.
    float* dst = y.data();
    [result getBytesWithHandler:^(const void* bytes, NSInteger) {
      const auto* src = static_cast<const float*>(bytes);
      const auto stride = result.strides[1].integerValue;
      for (int i=0; i<outputs; ++i) dst[i] = src[i * stride];
    }];
    stats.output_bytes += output_bytes;
  }
};

}  // namespace

struct SharedProjectionInput::Impl {
  id<MTLBuffer> buffer = nil;
  MLDictionaryFeatureProvider* provider = nil;
  Impl() {
    buffer=allocate(MTLCreateSystemDefaultDevice(),input_bytes);
    std::memset(buffer.contents,0,input_bytes);
    NSError* err=nil;
    auto* x=[[MLMultiArray alloc] initWithDataPointer:buffer.contents shape:@[@1,@256,@1,@1]
        dataType:MLMultiArrayDataTypeFloat32 strides:@[@256,@1,@1,@1] deallocator:nil error:&err];
    if(!x)fail("map shared DF state",err);
    provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:
        @{@"x":[MLFeatureValue featureValueWithMultiArray:x]} error:&err];
    if(!provider)fail("bind shared DF state",err);
  }
};
SharedProjectionInput::SharedProjectionInput():impl_(std::make_unique<Impl>()){}
SharedProjectionInput::~SharedProjectionInput()=default;
float* SharedProjectionInput::data()const{return static_cast<float*>(impl_->buffer.contents);}

struct HushDeviceProjection::Impl {
  std::unique_ptr<MetalProjection> metal;
  std::unique_ptr<CoreProjection> ml;
  float* input = nullptr;
  float* output = nullptr;
  std::string failure;
  bool activated = false;

  template<class Fn>
  bool attempt(Fn&& fn) {
    @autoreleasepool {
      try {
        @try {
          fn();
          return true;
        } @catch (NSException* ex) {
          failure = ex.reason.UTF8String ? ex.reason.UTF8String : "device API exception";
        }
      } catch (const std::exception& error) {
        failure = error.what();
      }
      if (failure.empty()) failure = "DF device projection failed";
      return false;
    }
  }
};

HushDeviceProjection::HushDeviceProjection(const HushModel& model, ProjectionPath path)
    : impl_(std::make_unique<Impl>()) {
  auto& p = *impl_;
  p.attempt([&] {
    const auto& weights = projection_weights(model);
    if (path == ProjectionPath::CoreML) {
      p.ml = std::make_unique<CoreProjection>(weights);
      p.input = p.ml->x.data();
      p.output = p.ml->y.data();
    } else if (path == ProjectionPath::Metal || path == ProjectionPath::TensorOps) {
      p.metal = std::make_unique<MetalProjection>(weights, path == ProjectionPath::TensorOps);
      p.input = static_cast<float*>(p.metal->x.contents);
      p.output = static_cast<float*>(p.metal->y.contents);
    } else throw std::invalid_argument("unknown Hush projection path");
  });
}

HushDeviceProjection::~HushDeviceProjection() = default;
bool HushDeviceProjection::available() const { return impl_->failure.empty(); }
std::string HushDeviceProjection::reason() const { return impl_->failure; }
std::string HushDeviceProjection::preferred_device() const {
  if (impl_->ml) return impl_->ml->preference[impl_->activated];
  return impl_->metal ? "Metal GPU" : "unknown";
}

float* HushDeviceProjection::input_data() const { return impl_->input; }
const float* HushDeviceProjection::output_data() const { return impl_->output; }

bool HushDeviceProjection::run(const float* x, float* y, ProjectionStats& stats, bool activate, const SharedProjectionInput* shared) const {
  stats = {};
  if (!available()) return false;
  auto& p = *impl_;
  return p.attempt([&] {
    if (!x || !std::all_of(x, x + inputs, [](float v) { return std::isfinite(v); }))
      throw std::invalid_argument("missing or non-finite DF projection input");
    if (shared && shared->data()!=x)throw std::invalid_argument("incorrect mapped tensor");
    if (!shared && x != p.input) {
      std::memcpy(p.input, x, input_bytes);
      stats.input_bytes = input_bytes;
    }
    if (p.metal) p.metal->execute(activate, stats, shared?shared->impl_->buffer:nil);
    else p.ml->execute(activate, stats, shared?shared->impl_->provider:nil);
    if (!std::all_of(p.output, p.output + outputs, [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("non-finite DF projection result");
    if (y && y != p.output) {
      std::memcpy(y, p.output, output_bytes);
      stats.output_bytes += output_bytes;
    }
    stats.activated = p.activated = activate;
  });
}
}  // namespace runtime
