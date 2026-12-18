#pragma once

// Hush FP32 matmul and fused gate kernels. Include from Objective-C++ with ARC.
// One command encoder at a time. Reuses internal panels across all six
// operators; inputs, history and results have the production shader layout.
#import <Metal/Metal.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace runtime::hush_tensor {
namespace impl {
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;

inline constexpr char source[] = R"msl(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// A panel contains 32 plain vectors (FP16 or FP32) or 16 high/low pairs. Zero
// padding is local to the last panel and is never emitted as real audio.
enum : uint { parts = VF_PARTS, width = 32u / VF_PARTS };
using vf_operand = VF_TYPE;
kernel void vf_pack(device const float* x [[buffer(0)]],
                    device const float* h [[buffer(1)]],
                    device vf_operand* packed_x [[buffer(2)]],
                    constant uint4& d [[buffer(3)]],
                    uint3 p [[thread_position_in_grid]]) {
  const uint panel = p.z*d.w + p.y/width;
  const uint base = (panel*256 + p.x)*32 + (p.y%width)*parts;
  float value = 0.0f;
  if (p.y<d.x)
    value = p.z ? h[p.y*d.z+p.x] : x[p.y*d.y+p.x];
  const vf_operand hi = vf_operand(value);
  packed_x[base] = hi;
  if (parts==2) packed_x[base+1] = vf_operand((value-float(hi))*1024.0f);
}

// g.z==0 computes W x, g.z==1 computes R h. The two GRU matrices
// share one dispatch and one tiled product workspace. For projections
// there is just one side. Use fixed panel strides even for partial tiles.
kernel void vf_multiply(device vf_operand* weights [[buffer(0)]],
                        device vf_operand* packed_x [[buffer(1)]],
                        device float* products [[buffer(2)]],
                        constant uint2& shape [[buffer(3)]],
                        uint3 g [[threadgroup_position_in_grid]]) {
  using dims = dextents<int, 2>;
  const uint rows = shape.x*parts;
  const uint panel = g.z*shape.y+g.y;
  tensor<device vf_operand, dims, tensor_inline> A(weights+g.z*rows*256, dims(256,int(rows)));
  tensor<device vf_operand, dims, tensor_inline> B(packed_x+panel*256*32, dims(32,256));
  tensor<device float, dims, tensor_inline> C(products+panel*rows*32, dims(32,int(rows)));
  auto left = A.slice(0,int(g.x)*64);
  auto right = B.slice(0,0);
  auto dst = C.slice(0,int(g.x)*64);
  constexpr auto desc = matmul2d_descriptor(64,32,static_cast<int>(dynamic_extent),
                                            false,false,false);
  matmul2d<desc, execution_simdgroups<4>> op;
  op.run(left,right,dst);
}

inline float restore(device const float* p,uint row,uint rows,uint col) {
  const uint k=row*32+col*parts;
  const float high=p[k];
  if (parts==1) return high;
  const uint lo=k+rows*32;
  return high+(p[k+1]+p[lo]+p[lo+1]/1024.0f)/1024.0f;
}

kernel void vf_project(device const float* products [[buffer(0)]],
                       device float* dst [[buffer(1)]],
                       uint2 p [[thread_position_in_grid]]) {
  device const float* panel=products+(p.y/width)*640*parts*32;
  dst[p.y*640+p.x]=tanh(restore(panel,p.x,640,p.y%width));
}

// z, r, h gate order and ONNX linear_before_reset=1. Bias and all
// nonlinear math stay FP32, as do the five recurrent state vectors.
kernel void vf_gates(device const float* products [[buffer(0)]],
                     device const float* prev [[buffer(1)]],
                     device const float* bias [[buffer(2)]],
                     device float* dst [[buffer(3)]],
                     constant uint2& d [[buffer(4)]],
                     uint2 p [[thread_position_in_grid]]) {
  constexpr uint panel_size = 768*parts*32;
  device const float* x=products+(p.y/width)*panel_size;
  device const float* h=x+d.x*panel_size;
  const uint j=p.x,col=p.y%width,index=p.y*d.y+j;
  const float z=bias[j]+bias[768+j]+restore(x,j,768,col)+restore(h,j,768,col);
  const float r=bias[256+j]+bias[1024+j]+restore(x,256+j,768,col)+restore(h,256+j,768,col);
  const float update=1.0f/(1.0f+exp(-z));
  const float reset=1.0f/(1.0f+exp(-r));
  const float candidate=tanh(bias[512+j]+restore(x,512+j,768,col)
                             +reset*(bias[1280+j]+restore(h,512+j,768,col)));
  dst[index]=update*prev[index]+(1.0f-update)*candidate;
}
)msl";

inline Buffer allocate(id<MTLDevice> dev,std::size_t bytes) {
  auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!b || !b.contents) throw std::runtime_error("TensorOps buffer allocation failed");
  return b;
}
inline Pipeline compile(id<MTLDevice> device,id<MTLLibrary> lib,NSString* name) {
  auto f=[lib newFunctionWithName:name];
  if (!f) throw std::runtime_error("TensorOps kernel not found");
  NSError* error=nil;
  auto p=[device newComputePipelineStateWithFunction:f error:&error];
  if (!p) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "TensorOps pipeline failed");
  if (p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<128)
    throw std::runtime_error("TensorOps requires four SIMD groups of 32");
  return p;
}
} // namespace impl

class Kernels {
  using Buffer=impl::Buffer;
  using Encoder=impl::Encoder;
  using Pipeline=impl::Pipeline;
  using u32=std::uint32_t;
  const std::size_t limit_;
  const u32 parts_;
  const std::size_t operand_bytes_;
  Buffer packed_, products_;
  Pipeline pack_, multiply_, project_, gate_;

  u32 panels(std::size_t n) const {
    if (!n || n>limit_) throw std::invalid_argument("TensorOps invalid batch");
    return static_cast<u32>((n*parts_+31)/32);
  }
  // All offsets use bytes and row strides use float elements.
  void multiply(Encoder enc,Buffer weights,std::size_t offset,u32 sides,std::size_t n,
                Buffer x,std::size_t xo,u32 xs,
                Buffer h,std::size_t ho,u32 hs) const {
    const u32 tiles=panels(n);
    const u32 shape[]={sides==1?640u:768u,tiles};
    const u32 d[]={static_cast<u32>(n),xs,hs,tiles};
    const auto tg=MTLSizeMake(128,1,1);
    [enc setComputePipelineState:pack_];
    [enc setBuffer:x offset:xo atIndex:0];
    [enc setBuffer:h offset:ho atIndex:1];
    [enc setBuffer:packed_ offset:0 atIndex:2];
    [enc setBytes:d length:sizeof(d) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2,tiles*(32/parts_),sides) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:multiply_];
    [enc setBuffer:weights offset:offset atIndex:0];
    [enc setBuffer:packed_ offset:0 atIndex:1];
    [enc setBuffer:products_ offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(shape[0]*parts_/64,tiles,sides) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
 public:
  // Production uses the two-argument constructor. The study harness also
  // runs historical FP16 comparisons against exactly the same MSL functions.
  Kernels(id<MTLDevice> gpu,std::size_t capacity,bool split=false,bool native_fp32=true)
      : limit_(capacity),parts_(split?2:1),operand_bytes_(native_fp32?sizeof(float):sizeof(__fp16)) {
    if (split && native_fp32) throw std::invalid_argument("FP32 operands do not use half splitting");
    if (!gpu || !capacity || capacity>128)
      throw std::invalid_argument("invalid TensorOps capacity");
    MTLCompileOptions* opts=[MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0,*)) opts.languageVersion=MTLLanguageVersion4_0;
    else throw std::runtime_error("TensorOps requires macOS 26 or later");
#else
    throw std::runtime_error("TensorOps requires Metal 4 SDK");
#endif
    auto code=std::string("#define VF_PARTS ")+(split?"2u\n":"1u\n")
              +"#define VF_TYPE "+(native_fp32?"float\n":"half\n")+impl::source;
    NSError* error=nil;
    auto lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:code.c_str()] options:opts error:&error];
    if (!lib) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "TensorOps compile failed");
    pack_=impl::compile(gpu,lib,@"vf_pack");
    multiply_=impl::compile(gpu,lib,@"vf_multiply");
    project_=impl::compile(gpu,lib,@"vf_project");
    gate_=impl::compile(gpu,lib,@"vf_gates");
    packed_=impl::allocate(gpu,2*panels(capacity)*256*32*operand_bytes_);
    products_=impl::allocate(gpu,2*panels(capacity)*768*parts_*32*sizeof(float));
  }

  void gru(Encoder enc,Buffer weights,std::size_t weightOffset,Buffer bias,std::size_t biasOffset,
           std::size_t n,Buffer x,std::size_t xByteOffset,u32 xStride,
           Buffer history,std::size_t historyByteOffset,Buffer next,std::size_t nextByteOffset,
           u32 stateStride) const {
    multiply(enc,weights,weightOffset,2,n,x,xByteOffset,xStride,history,historyByteOffset,stateStride);
    const u32 d[]={panels(n),stateStride};
    [enc setComputePipelineState:gate_];
    [enc setBuffer:products_ offset:0 atIndex:0];
    [enc setBuffer:history offset:historyByteOffset atIndex:1];
    [enc setBuffer:bias offset:biasOffset atIndex:2];
    [enc setBuffer:next offset:nextByteOffset atIndex:3];
    [enc setBytes:d length:sizeof(d) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(2,n,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  void projection(Encoder enc,Buffer weights,std::size_t weightOffset,std::size_t n,
                  Buffer states,std::size_t byteOffset,u32 stride,Buffer y) const {
    multiply(enc,weights,weightOffset,1,n,states,byteOffset,stride,states,byteOffset,stride);
    [enc setComputePipelineState:project_];
    [enc setBuffer:products_ offset:0 atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(5,n,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  std::size_t matmul_threads(std::size_t n) const { return 32*panels(n); }
  std::size_t workspace_bytes() const { return packed_.length+products_.length; }
  std::size_t allocated_bytes() const {
    return packed_.allocatedSize+products_.allocatedSize;
  }
};
} // namespace runtime::hush_tensor
