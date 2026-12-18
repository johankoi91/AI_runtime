#include "runtime/hush_df_metal.h"
#include "runtime/detail/hush_topology.h"
#include "runtime/hush_model.h"
#include "runtime/hush_frontend.h"
#include "hush_history.h"

#import <Metal/Metal.h>
#include "hush_tensor_kernels.h"
#ifdef VOICEFLOW_TENSOR_STUDY
#include "study_context.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace runtime {
namespace {
constexpr std::size_t hidden = 256, layers = 3, outputs = 640;
constexpr std::size_t matrix = hidden * hidden;
constexpr std::size_t cell = 6 * matrix + 6 * hidden;
constexpr std::size_t total = layers * cell + outputs * hidden;
constexpr std::size_t dense = 128 * hidden;
constexpr std::size_t df_input = 8 * 16 * 32;
constexpr std::size_t extra_total = 2 * cell + 4 * dense + df_input;
constexpr std::size_t group_size = 128; // four SIMD groups, one neuron each
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

// A SIMD group reuses each weight across four streams. Each of the 32
// lanes handles eight input values. All six dot products and the gates
// stay in registers. Only completed GRU states cross dispatch boundaries.
constexpr char source[] = R"metal(
#include <metal_stdlib>
using namespace metal;
#ifndef STATE_LAYERS
#define STATE_LAYERS 3u
#endif

inline float4 dots(float4 w, float4 a, float4 b, float4 c, float4 d) {
  return float4(dot(w, a), dot(w, b), dot(w, c), dot(w, d));
}

kernel void df_gru(device const float4* x [[buffer(0)]],
                   device const float4* prev [[buffer(1)]],
                   device float* dst [[buffer(2)]],
                   device const float4* w [[buffer(3)]],
                   device const float* bias [[buffer(4)]],
                   constant uint2& dims [[buffer(5)]],
                   uint2 tile [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]],
                   ushort simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint j = tile.x * 4 + simd_id;
  const uint n = dims.x;
  const uint base = tile.y * 4;
  const uint4 s = min(uint4(base) + uint4(0,1,2,3), uint4(n - 1));
  const uint4 xs = s * dims.y;
  const uint4 hs = s * (64u * STATE_LAYERS);
  constexpr uint plane = 256 * 64;
  float4 xz = 0.0f, xr = 0.0f, xn = 0.0f;
  float4 hz = 0.0f, hr = 0.0f, hn = 0.0f;
  for (uint k = lane; k < 64; k += 32) {
    const uint p = j * 64 + k;
    const float4 a = x[xs.x+k], b = x[xs.y+k], c = x[xs.z+k], d = x[xs.w+k];
    const float4 e = prev[hs.x+k], f = prev[hs.y+k], g = prev[hs.z+k], h = prev[hs.w+k];
    xz += dots(w[p],           a,b,c,d);
    xr += dots(w[p + plane],   a,b,c,d);
    xn += dots(w[p + 2*plane], a,b,c,d);
    hz += dots(w[p + 3*plane], e,f,g,h);
    hr += dots(w[p + 4*plane], e,f,g,h);
    hn += dots(w[p + 5*plane], e,f,g,h);
  }
  xz = simd_sum(xz); xr = simd_sum(xr); xn = simd_sum(xn);
  hz = simd_sum(hz); hr = simd_sum(hr); hn = simd_sum(hn);
  if (lane < 4 && base + lane < n) {
    // ONNX gate order z,r,h. The candidate's recurrent bias is gated.
    const float z = bias[j] + bias[768+j] + xz[lane] + hz[lane];
    const float r = bias[256+j] + bias[1024+j] + xr[lane] + hr[lane];
    const float update = 1.0f / (1.0f + exp(-z));
    const float reset = 1.0f / (1.0f + exp(-r));
    const float candidate = tanh(bias[512+j] + xn[lane] + reset * (hn[lane] + bias[1280+j]));
    const float old = prev[hs[lane] + j/4][j%4];
    dst[(base+lane)*(256u * STATE_LAYERS) + j] = update * old + (1.0f - update) * candidate;
  }
}

kernel void df_projection(device const float4* x [[buffer(0)]],
                          device const float4* w [[buffer(1)]],
                          device float* dst [[buffer(2)]],
                          constant uint& n [[buffer(3)]],
                          uint2 tile [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint j = tile.x * 4 + simd_id;
  const uint base = tile.y * 4;
  const uint4 s = min(uint4(base) + uint4(0,1,2,3), uint4(n - 1)) * 192u;
  float4 sum = 0.0f;
  for (uint k = lane; k < 64; k += 32)
    sum += dots(w[j*64+k], x[s.x+k], x[s.y+k], x[s.z+k], x[s.w+k]);
  sum = simd_sum(sum);
  if (lane < 4 && base + lane < n)
    dst[(base+lane)*640+j] = tanh(sum[lane]);
}
)metal";

// The optional encoder and ERB layers use the same GRU arithmetic, with
// two states per stream. Both branches consume a shared encoder embedding.
constexpr char extra_source[] = R"metal(
kernel void dense_relu(device const float4* x [[buffer(0)]],
                       device const float4* w [[buffer(1)]],
                       device float* dst [[buffer(2)]],
                       constant uint4& dims [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint j = tile.x * 4 + simd_id;
  const uint base = tile.y * 4;
  const uint4 s = min(uint4(base) + uint4(0,1,2,3), uint4(dims.x - 1)) * dims.y;
  float4 sum = 0.0f;
  for (uint k = lane; k < dims.z; k += 32)
    sum += dots(w[j*dims.z+k], x[s.x+k], x[s.y+k], x[s.z+k], x[s.w+k]);
  sum = simd_sum(sum);
  if (lane < 4 && base + lane < dims.x)
    dst[(base+lane)*dims.w+j] = max(sum[lane], 0.0f);
}

kernel void df_input_relu(device const float* x [[buffer(0)]],
                          device const float* w [[buffer(1)]],
                          device float* dst [[buffer(2)]],
                          uint2 pos [[thread_position_in_grid]]) {
  // Original [group, input, output] layout. Each SIMD group computes
  // the 32 outputs of one independent 16-channel projection.
  const uint group = pos.x / 32;
  const uint row = pos.y * 128 + group * 16;
  const uint col = group * 512 + pos.x % 32;
  float sum = 0.0f;
  for (uint k = 0; k < 16; ++k) sum = fma(x[row + k], w[col + 32*k], sum);
  dst[pos.y*256 + pos.x] = max(sum, 0.0f);
}
)metal";

[[noreturn]] void fail(const char* operation, NSError* error) {
  throw std::runtime_error(std::string(operation) + (error ? error.localizedDescription.UTF8String : ""));
}

Buffer allocate(id<MTLDevice> gpu, std::size_t count) {
  auto buffer = [gpu newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
  if (!buffer || !buffer.contents) throw std::runtime_error("cannot allocate DF shared memory");
  return buffer;
}

const float* values(const OnnxGraph& graph, int index, int slot, std::size_t count) {
  const auto& w = graph.initializer(graph.nodes.at(index).inputs.at(slot)).values;
  if (w.size() != count || !std::all_of(w.begin(), w.end(), [](float v) { return std::isfinite(v); }))
    throw std::invalid_argument("invalid Hush weight");
  return w.data();
}

void pack_cell(const OnnxGraph& graph, int i, float* dst) {
  std::copy_n(values(graph, i, 1, 3 * matrix), 3 * matrix, dst);
  std::copy_n(values(graph, i, 2, 3 * matrix), 3 * matrix, dst + 3 * matrix);
  std::copy_n(values(graph, i, 3, 6 * hidden), 6 * hidden, dst + 6 * matrix);
}

void pack_projection(const OnnxGraph& graph, int i, std::size_t in, std::size_t out, float* dst) {
  const float* p = values(graph, i, 1, in * out);
  for (std::size_t j = 0; j < out; ++j)
    for (std::size_t k = 0; k < in; ++k) dst[j * in + k] = p[k * out + j];
}

void pack(const OnnxGraph& graph, float* dst) {
  for (int i : {38, 45, 52}) {
    pack_cell(graph, i, dst);
    dst += cell;
  }
  pack_projection(graph, 73, hidden, outputs, dst);
}

Pipeline pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name) {
  auto fn = [library newFunctionWithName:name];
  if (!fn) throw std::runtime_error("missing Hush kernel");
  NSError* e = nil;
  auto p = [device newComputePipelineStateWithFunction:fn error:&e];
  if (!p) fail("create Hush pipeline: ", e);
  if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < group_size)
    throw std::runtime_error("Hush requires four 32-lane SIMD groups");
  return p;
}

#include "hush_conv_metal.h"
#include "hush_resident_metal.h"
struct Full {
  Buffer weights, encoded, history, states, output, scratch, embedding;
  Pipeline gru, linear, grouped;

  Full(const HushModel& m, id<MTLDevice> device, std::size_t n) {
    NSError* error = nil;
    const std::string code = std::string("#define STATE_LAYERS 2u\n") + source + extra_source;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:code.c_str()]
                                       options:nil error:&error];
    if (!library) fail("compile full Hush shader: ", error);
    gru = pipeline(device, library, @"df_gru");
    linear = pipeline(device, library, @"dense_relu");
    grouped = pipeline(device, library, @"df_input_relu");
    weights = allocate(device, extra_total);
    auto* data = static_cast<float*>(weights.contents);
    pack_cell(m.encoder, 128, data);
    pack_cell(m.erb_decoder, 43, data + cell);
    data += 2 * cell;
    pack_projection(m.encoder, 108, 128, hidden, data);
    pack_projection(m.encoder, 146, hidden, 128, data + dense);
    pack_projection(m.erb_decoder, 23, 128, hidden, data + 2 * dense);
    pack_projection(m.erb_decoder, 61, hidden, 128, data + 3 * dense);
    std::copy_n(values(m.df_decoder, 14, 1, df_input), df_input, data + 4 * dense);
    encoded = allocate(device, n * 128);
    history = allocate(device, n * 2 * hidden);
    states = allocate(device, n * 2 * hidden);
    output = allocate(device, n * 128);
    scratch = allocate(device, n * hidden);
    embedding = allocate(device, n * 128);
  }

  void encode(id<MTLComputeCommandEncoder> enc, std::uint32_t n, Buffer df,
              const hush_tensor::Kernels* tensor) const {
    const auto threads = MTLSizeMake(group_size, 1, 1);
    const auto grid = MTLSizeMake(hidden / 4, (n + 3) / 4, 1);
    constexpr auto row = hidden * sizeof(float);
    auto project = [&](unsigned index, Buffer src, Buffer dst) {
      // Input projections read the compact [N,128] vector. Output projections
      // read one 256-wide GRU state in the interleaved [N,2,256] buffer.
      const bool from_state = index % 2;
      const std::uint32_t dims[] = {n, from_state ? 128u : 32u, from_state ? 64u : 32u,
                                    from_state ? 128u : 256u};
      [enc setComputePipelineState:linear];
      [enc setBuffer:src offset:(index == 3 ? row : 0) atIndex:0];
      [enc setBuffer:weights offset:(2 * cell + index * dense) * sizeof(float) atIndex:1];
      [enc setBuffer:dst offset:0 atIndex:2];
      [enc setBytes:dims length:sizeof(dims) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(dims[3]/4, grid.height, 1) threadsPerThreadgroup:threads];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    auto recurrent = [&](unsigned index) {
      const auto offset = index * cell * sizeof(float);
      if (tensor) {
        tensor->gru(enc,weights,offset,weights,offset+6*matrix*sizeof(float),
                    n,scratch,0,256,history,index*row,states,index*row,512);
        return;
      }
#ifdef VOICEFLOW_TENSOR_STUDY
      auto& probe=vf_tensor::study;
      if(probe.layer(index)){
        probe.kernel->gru(enc,index,n,scratch,0,256,history,index*row,states,index*row,512);
        ++probe.recurrent;
        return;
      }
#endif
      const std::uint32_t dims[] = {n, 64};
      [enc setComputePipelineState:gru];
      [enc setBuffer:scratch offset:0 atIndex:0];
      [enc setBuffer:history offset:index * row atIndex:1];
      [enc setBuffer:states offset:index * row atIndex:2];
      [enc setBuffer:weights offset:offset atIndex:3];
      [enc setBuffer:weights offset:offset + 6 * matrix * sizeof(float) atIndex:4];
      [enc setBytes:dims length:sizeof(dims) atIndex:5];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:threads];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    project(0, encoded, scratch);
    recurrent(0);
    project(1, states, embedding);
    [enc setComputePipelineState:grouped];
    [enc setBuffer:embedding offset:0 atIndex:0];
    [enc setBuffer:weights offset:(2 * cell + 4 * dense) * sizeof(float) atIndex:1];
    [enc setBuffer:df offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(hidden / group_size, n, 1) threadsPerThreadgroup:threads];
    // ERB input projection is independent of the DF projection. Its trailing
    // barrier also makes the DF input visible to the first DF recurrent layer.
    project(2, embedding, scratch);
    recurrent(1);
    project(3, states, output);
  }

  std::size_t workspace() const {
    return encoded.length + history.length + states.length + output.length + scratch.length +
           embedding.length;
  }
  std::size_t allocated() const {
    return weights.allocatedSize + encoded.allocatedSize + history.allocatedSize + states.allocatedSize +
           output.allocatedSize + scratch.allocatedSize + embedding.allocatedSize;
  }
};
}  // namespace

struct HushDFMetal::Impl {
  std::size_t capacity;
  id<MTLBuffer> weights, x, history, states, y;
  id<MTLCommandQueue> queue;
  id<MTLCommandBuffer> pending = nil;
  Pipeline gru, projection;
  std::unique_ptr<Full> full;
  std::unique_ptr<Resident> resident;
  std::unique_ptr<hush_tensor::Kernels> tensor;
  HushGPUPlan plan=HushGPUPlan::Shader;
  double elapsed = 0;
  bool measured_mac = false;

  Impl(const HushModel& model, std::size_t n) : capacity(n) {
    if (!n || n > 128 || !matches_hush_topology(model))
      throw std::invalid_argument("unsupported Hush DF batch or topology");
    auto device = MTLCreateSystemDefaultDevice();
    measured_mac = [device.name isEqualToString:@"Apple M5 Pro"];
    queue = [device newCommandQueue];
    if (!queue) throw std::runtime_error("cannot create DF Metal queue");
    NSError* error = nil;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                       options:nil error:&error];
    if (!library) fail("compile Hush DF shader: ", error);
    gru = pipeline(device, library, @"df_gru");
    projection = pipeline(device, library, @"df_projection");
    weights = allocate(device, total);
    pack(model.df_decoder, static_cast<float*>(weights.contents));
    x = allocate(device, n * hidden);
    history = allocate(device, n * layers * hidden);
    states = allocate(device, n * layers * hidden);
    y = allocate(device, n * outputs);
  }

  void require_idle() const {
    if (pending) throw std::logic_error("previous DF command still in flight");
  }

  const Full& require_full() const {
    require_idle();
    if (!full) throw std::logic_error("call enable_full before using five-layer Hush");
    return *full;
  }

  template<bool WithEncoder>
  void submit(std::size_t n, HushGPUPlan selected=HushGPUPlan::Shader, Resident* r=nullptr) {
    require_idle();
    if (!n || n > capacity) throw std::invalid_argument("invalid Hush DF batch");
    if constexpr (WithEncoder) require_full();
    const auto* ops=selected==HushGPUPlan::Shader ? nullptr : tensor.get();
    elapsed = 0;
    auto command = [queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    if (!encoder) throw std::runtime_error("cannot encode Hush DF batch");
    command.label = selected==HushGPUPlan::TensorFull ? @"VoiceFlow.Hush.TensorGRU5.TensorProjection"
                  : selected==HushGPUPlan::TensorGRU ? @"VoiceFlow.Hush.TensorGRU5.ShaderProjection"
                  : WithEncoder ? @"VoiceFlow.Hush.GRU5.Projections" : @"VoiceFlow.DF.GRU3.Projection";
    constexpr auto row = hidden * sizeof(float);
    const auto threads = MTLSizeMake(group_size, 1, 1);
    const auto batches = (n + 3) / 4;
    const auto count = static_cast<std::uint32_t>(n);
    if(r){
      r->run(encoder,n,full->history,history);
      if(r->encode())r->conv->encode(encoder,n,r->data,full->encoded);
    }
    if constexpr (WithEncoder) full->encode(encoder, count, x, ops);
    if (!ops) [encoder setComputePipelineState:gru];
    for (std::size_t i = 0; i < layers; ++i) {
      const auto weight_offset = i * cell * sizeof(float);
      if (ops) {
        ops->gru(encoder,weights,weight_offset,weights,weight_offset+6*matrix*sizeof(float),
                 n,i?states:x,i?(i-1)*row:0,i?768:256,history,i*row,states,i*row,768);
        continue;
      }
#ifdef VOICEFLOW_TENSOR_STUDY
      auto& probe=vf_tensor::study;
      if(probe.layer(i+2)){
        probe.kernel->gru(encoder,i+2,n,i?states:x,i?(i-1)*row:0,i?768:256,
                          history,i*row,states,i*row,768);
        ++probe.recurrent;
        [encoder setComputePipelineState:gru];
        continue;
      }
#endif
      const std::uint32_t dims[] = {count, i == 0 ? 64u : 192u};
      [encoder setBuffer:(i == 0 ? x : states) offset:(i == 0 ? 0 : (i - 1) * row) atIndex:0];
      [encoder setBuffer:history offset:i * row atIndex:1];
      [encoder setBuffer:states offset:i * row atIndex:2];
      [encoder setBuffer:weights offset:weight_offset atIndex:3];
      [encoder setBuffer:weights offset:weight_offset + 6 * matrix * sizeof(float) atIndex:4];
      [encoder setBytes:dims length:sizeof(dims) atIndex:5];
      [encoder dispatchThreadgroups:MTLSizeMake(hidden / 4, batches, 1) threadsPerThreadgroup:threads];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (selected==HushGPUPlan::TensorFull) {
      ops->projection(encoder,weights,layers*cell*sizeof(float),n,states,2*row,768,y);
    } else
#ifdef VOICEFLOW_TENSOR_STUDY
    if(vf_tensor::study.layer(5)){
      vf_tensor::study.kernel->projection(encoder,n,states,2*row,768,y);
      ++vf_tensor::study.projections;
    } else
#endif
    {
      [encoder setComputePipelineState:projection];
      [encoder setBuffer:states offset:2 * row atIndex:0];
      [encoder setBuffer:weights offset:layers * cell * sizeof(float) atIndex:1];
      [encoder setBuffer:y offset:0 atIndex:2];
      [encoder setBytes:&count length:sizeof(count) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(outputs / 4, batches, 1) threadsPerThreadgroup:threads];
    }
    if(r){
      if(r->decode())r->conv->decode(encoder,n,r->data,full->output,y);
      else [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      r->run(encoder,n,full->states,states,full->output,y);
    }
    [encoder endEncoding];
    [command commit];
    pending = command;
    plan = selected;
  }

  void wait() {
    if (!pending) throw std::logic_error("no Hush DF command in flight");
    auto command = pending;
    [command waitUntilCompleted];
    pending = nil;
    if (command.status != MTLCommandBufferStatusCompleted) fail("Hush DF execution: ", command.error);
    elapsed = (command.GPUEndTime - command.GPUStartTime) * 1e6;
  }
};

HushDFMetal::HushDFMetal(const HushModel& model, std::size_t n) : model_(&model), capacity_(n) {
  @autoreleasepool { impl_ = std::make_unique<Impl>(model, n); }
}
HushDFMetal::~HushDFMetal() {
  if (impl_->pending) [impl_->pending waitUntilCompleted];
}
bool HushDFMetal::busy() const { return impl_->pending != nil; }
float* HushDFMetal::inputs() { impl_->require_idle(); return static_cast<float*>(impl_->x.contents); }
float* HushDFMetal::previous() { impl_->require_idle(); return static_cast<float*>(impl_->history.contents); }
const float* HushDFMetal::next() const { impl_->require_idle(); return static_cast<const float*>(impl_->states.contents); }
const float* HushDFMetal::projection() const { impl_->require_idle(); return static_cast<const float*>(impl_->y.contents); }
void HushDFMetal::submit(std::size_t n) {
  if (!healthy_) throw std::logic_error("Hush DF device quarantined");
  @autoreleasepool { impl_->submit<false>(n); }
}
void HushDFMetal::enable_full() {
  if (impl_->pending) throw std::logic_error("cannot configure Hush during a command");
  if (impl_->full) return;
  @autoreleasepool {
    impl_->full = std::make_unique<Full>(*model_, impl_->queue.device, capacity_);
  }
}
bool HushDFMetal::full_enabled() const { return bool(impl_->full); }
float* HushDFMetal::encoded() { return static_cast<float*>(impl_->require_full().encoded.contents); }
float* HushDFMetal::extra_previous() { return static_cast<float*>(impl_->require_full().history.contents); }
const float* HushDFMetal::extra_next() const { return static_cast<const float*>(impl_->require_full().states.contents); }
const float* HushDFMetal::erb_projection() const { return static_cast<const float*>(impl_->require_full().output.contents); }
bool HushDFMetal::tensor_supported() const noexcept {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
  if (@available(macOS 26.0,*)) {
    return [impl_->queue.device supportsFamily:MTLGPUFamilyApple10];
  }
#endif
  return false;
}
void HushDFMetal::enable_tensor() {
  impl_->require_full();
  if (!healthy_) throw std::logic_error("Hush DF device quarantined");
  if (tensor_enabled()) return;
  if (!tensor_supported()) throw std::runtime_error("Hush TensorOps requires Apple GPU family 10 and Metal 4");
  @autoreleasepool {
    impl_->tensor=std::make_unique<hush_tensor::Kernels>(impl_->queue.device,capacity_);
    tensor_quarantined_=false;
  }
}
bool HushDFMetal::tensor_enabled() const {
  return healthy_ && !tensor_quarantined_ && bool(impl_->tensor);
}
void HushDFMetal::quarantine_tensor() { tensor_quarantined_=true; }
HushGPUPlan HushDFMetal::last_plan() const { return impl_->plan; }
void HushDFMetal::submit_full(std::size_t n,HushGPUPlan plan) {
  if (!healthy_) throw std::logic_error("Hush DF device quarantined");
  if (plan!=HushGPUPlan::Shader && plan!=HushGPUPlan::TensorGRU && plan!=HushGPUPlan::TensorFull)
    throw std::invalid_argument("unknown Hush GPU plan");
  if (plan!=HushGPUPlan::Shader && !tensor_enabled())
    throw std::logic_error("Hush TensorOps unavailable");
  @autoreleasepool { impl_->submit<true>(n,plan); }
}
void HushDFMetal::enable_residency(unsigned level,std::size_t streams) {
  impl_->require_full();
  if(level>4 || streams>4096)throw std::invalid_argument("invalid residency size");
  if(!level){impl_->resident.reset();return;}
  @autoreleasepool {
    impl_->resident=std::make_unique<Resident>(impl_->queue.device,*model_,capacity_,std::max(streams,capacity_),level);
  }
}
unsigned HushDFMetal::residency() const {return impl_->resident?impl_->resident->level:0;}
void HushDFMetal::inherit_history(HushDFMetal& old) {
  // Called at the queue swap boundary. Idle streams keep their committed
  // bank, without pinning a different allocation on every rebuild.
  auto* a=impl_->resident.get();
  auto* b=old.impl_->resident.get();
  if(!a||!b||a->level!=b->level||a->rows.size()!=b->rows.size()||
     impl_->queue.device!=old.impl_->queue.device)return;
  a->store.swap(b->store);
  a->rows.swap(b->rows);
  std::swap(a->next_row,b->next_row);
}
bool HushDFMetal::owns(const HushHistory& h) const {
  return impl_->resident && impl_->resident->store==h.owner;
}
std::shared_ptr<HushHistory> HushDFMetal::acquire(){
  // A CPU takeover can read the committed bank on another worker.
  auto& pool=*impl_->resident;
  // A simultaneous start should visit every free slot once, instead of
  // doing an atomic write to every already-occupied row for each new lane.
  for(std::size_t i=0;i<pool.rows.size();++i){
    auto& r=pool.rows[pool.next_row];
    if(++pool.next_row==pool.rows.size())pool.next_row=0;
    if(!r->in_use.test(std::memory_order_relaxed) &&
       !r->in_use.test_and_set(std::memory_order_acquire))return r;
  }
  return {};
}
float* HushDFMetal::stage(std::size_t row,const HushHistory& h,unsigned bank){
  impl_->require_idle();
  auto& r=*impl_->resident;
  static_cast<unsigned*>(r.ids.contents)[row]=2*h.index+bank;
  return static_cast<float*>(r.data.contents)+4096*row;
}
void HushDFMetal::submit_resident(std::size_t n,HushGPUPlan plan){
  if(!healthy_ || !residency() || (plan!=HushGPUPlan::Shader && !tensor_enabled()))
    throw std::logic_error("resident GPU unavailable");
  @autoreleasepool {impl_->submit<true>(n,plan,impl_->resident.get());}
}
bool HushDFMetal::valid_resident(std::size_t n) const {
  impl_->require_idle();
  const auto* flags=static_cast<const unsigned*>(impl_->resident->failed.contents);
  return std::all_of(flags,flags+n*4,[](unsigned value){return value==0;});
}
void HushDFMetal::wait() {
  if (!busy()) throw std::logic_error("no Hush DF command in flight");
  try {
    @autoreleasepool { impl_->wait(); }
    if (fail_completion_) {
      fail_completion_=false;
      throw std::runtime_error("injected Metal completion failure");
    }
  }
  catch (...) { quarantine(); throw; }
  if (last_plan()!=HushGPUPlan::Shader && fail_tensor_completion_) {
    fail_tensor_completion_=false;
    quarantine_tensor();
    throw std::runtime_error("injected TensorOps completion failure");
  }
}
void HushDFMetal::run(std::size_t n) { submit(n); wait(); }
bool HushDFMetal::recommended(std::size_t n,double remaining_us) const {
  // Only the synchronized 8/32-lane M5 Pro cases met both energy and
  // deadline goals. Reserve one hop for input, submission and synthesis.
  return healthy_ && !impl_->pending && impl_->measured_mac && n<=capacity_ &&
         (n==8 || n==32) && (remaining_us==0 || remaining_us>=10000.);
}
double HushDFMetal::gpu_us() const { return impl_->elapsed; }
std::size_t HushDFMetal::weight_bytes() const {
  return (impl_->resident && impl_->resident->conv?HushConvMetal::weight_count*sizeof(float):0) + impl_->weights.length + (impl_->full ? impl_->full->weights.length : 0);
}
std::size_t HushDFMetal::workspace_bytes() const {
  return (impl_->resident?impl_->resident->workspace(false):0) + impl_->x.length + impl_->history.length + impl_->states.length + impl_->y.length +
         (impl_->full ? impl_->full->workspace() : 0) +
         (impl_->tensor ? impl_->tensor->workspace_bytes() : 0);
}
std::size_t HushDFMetal::allocated_bytes() const {
  return (impl_->resident?impl_->resident->workspace(true):0) +
         (impl_->resident && impl_->resident->conv?impl_->resident->conv->allocated_bytes():0) +
         impl_->weights.allocatedSize + impl_->x.allocatedSize + impl_->history.allocatedSize +
         impl_->states.allocatedSize + impl_->y.allocatedSize +
         (impl_->full ? impl_->full->allocated() : 0) +
         (impl_->tensor ? impl_->tensor->allocated_bytes() : 0);
}
}  // namespace runtime
