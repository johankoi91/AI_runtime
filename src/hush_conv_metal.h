#pragma once
// Included inside hush_df_metal.mm after the Metal allocator, checked weight
// accessor and pipeline builder. These dispatches extend the same command as
// the five recurrent layers. No queue, completion handler or CPU staging here.
struct HushConvMetal {
  using Encoder = id<MTLComputeCommandEncoder>;
  static constexpr std::size_t weight_count =
      144 + 16 + 144 + 272 + 4 * 320 + 4096 + 4 * 272 + 3 * 320 + 49 + 170;
  static constexpr char kernels[] = R"msl(
#include <metal_stdlib>
using namespace metal;

// All weights use the original Float32 layouts. A pointwise layer has 16
// input channels. Only the DF skip projects to 10 channels instead of 16.
struct Point { float w[256], bias[16]; };
struct Sep { float depth[48]; Point point; };
struct ConvWeights {
  float first[144], bias[16], spec[144];
  Point mix;
  Sep down[3], spec_down;
  float embedding[4096];
  Point skip[4];
  Sep up[3];
  float mask[48], mask_bias, df[160], df_bias[10];
};
enum : uint {
  row_stride=4096, erb_window=0, spec_window=96, e0=480, e1=992,
  e2=1248, e3=1376, c0=1504, gains=2528, coefficients=2560
};

template<uint width>
inline float causal3(device const float* x, constant const float* w, uint j, float v) {
  #pragma unroll
  for (uint r=0; r<3; ++r) {
    const uint i = r*width + j;
    if (j) v=fma(x[i-1], w[3*r], v);
    v=fma(x[i], w[3*r+1], v);
    if (j+1<width) v=fma(x[i+1], w[3*r+2], v);
  }
  return v;
}

template<uint width>
inline float point(threadgroup const float* x, constant const Point& p, uint i) {
  const uint c=i/width, j=i%width;
  float v=p.bias[c];
  #pragma unroll
  for (uint k=0; k<16; ++k) v=fma(x[k*width+j], p.w[c*16+k], v);
  return max(v,0.0f);
}

template<uint width, uint stride>
inline float depth(threadgroup const float* x, constant const Sep& p, uint i) {
  const uint c=i/(width/stride), j=(i%(width/stride))*stride;
  const uint at=c*width+j;
  const constant float* w=p.depth+3*c;
  float v=j ? x[at-1]*w[0] : 0.0f;
  v=fma(x[at], w[1], v);
  return j+1<width ? fma(x[at+1], w[2], v) : v;
}

template<uint width>
inline float upsample(threadgroup const float* x, constant const Sep& p, uint i) {
  const uint c=i/(2*width), j=(i/2)%width;
  const uint at=c*width+j;
  const constant float* w=p.depth+3*c;
  if (!(i&1)) return x[at]*w[1];
  // Output padding emits the last odd column even without a right neighbour.
  return fma(j+1<width ? x[at+1] : 0.0f, w[0], x[at]*w[2]);
}

// One group per stream. The two branches advance together in alternating
// threadgroup tiles. Persist only the skip maps needed by the decoders.
kernel void hush_conv_encode(device float* data [[buffer(0)]],
                             constant ConvWeights& w [[buffer(1)]],
                             device float* encoded [[buffer(2)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  device float* d=data+row*row_stride;
  threadgroup float a[1536], b[1280];
  for (uint i=t; i<1024; i+=128) {
    const uint c=i/64;
    a[i]=causal3<64>(d+spec_window+(c/8)*192,w.spec+c*9,i%64,0.0f);
  }
  for (uint i=t; i<512; i+=128) {
    const uint c=i/32;
    const float v=max(causal3<32>(d+erb_window,w.first+c*9,i%32,w.bias[c]),0.0f);
    a[1024+i]=v;
    d[e0+i]=v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<1024; i+=128) {
    const float v=point<64>(a,w.mix,i);
    b[i]=v;
    d[c0+i]=v;
  }
  for (uint i=t; i<256; i+=128) b[1024+i]=depth<32,2>(a+1024,w.down[0],i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<512; i+=128) a[i]=depth<64,2>(b,w.spec_down,i);
  for (uint i=t; i<256; i+=128) {
    const float v=point<16>(b+1024,w.down[0].point,i);
    a[512+i]=v;
    d[e1+i]=v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<512; i+=128) b[i]=point<32>(a,w.spec_down.point,i);
  b[512+t]=depth<16,2>(a+512,w.down[1],t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float e2_value=point<8>(b+512,w.down[1].point,t);
  a[t]=e2_value;
  d[e2+t]=e2_value;
  // The spectrum projection consumes [frequency, channel], but the physical
  // map is [channel, frequency]. Fold both transposes into the final indexing.
  const uint g=t/8, col=t%8;
  float projected=0.0f;
  #pragma unroll
  for (uint k=0; k<32; ++k)
    projected=fma(b[(k%16)*32+g*2+k/16], w.embedding[g*256+8*k+col], projected);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  b[t]=depth<8,1>(a,w.down[2],t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint index=(t%16)*8+t/16;
  const float last=point<8>(b,w.down[2].point,index);
  d[e3+index]=last;
  encoded[row*128+t]=max(projected,0.0f)+last;
}

template<uint width>
inline float skip_value(device const float* x, constant const Point& p, uint i) {
  const uint c=i/width, j=i%width;
  float v=p.bias[c];
  #pragma unroll
  for (uint k=0; k<16; ++k) v=fma(x[k*width+j], p.w[c*16+k], v);
  return max(v,0.0f);
}

// The ERB and DF groups are independent. Skip projections precede their
// additions, preserving the ReLU placement in the original static plan.
kernel void hush_conv_decode(device float* data [[buffer(0)]],
                             constant ConvWeights& w [[buffer(1)]],
                             device const float* erb [[buffer(2)]],
                             device const float* df [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  const uint row=group.y;
  device float* d=data+row*row_stride;
  threadgroup float a[1024], b[512];
  if (group.x==1) {
    for (uint i=t; i<640; i+=128) {
      const uint bin=i%64, c=i/64;
      float v=w.df_bias[c];
      #pragma unroll
      for (uint k=0; k<16; ++k) v=fma(d[c0+k*64+bin],w.df[c*16+k],v);
      const uint index=bin*10+c;
      d[coefficients+index]=df[row*640+index]+max(v,0.0f);
    }
    return;
  }
  // The scratch tile mirrors [e0,e1,e2,e3]. Each upsampling stage adds
  // directly into the next skip, so only a depthwise scratch row is needed.
  for (uint i=t; i<512; i+=128) a[i]=skip_value<32>(d+e0,w.skip[3],i);
  for (uint i=t; i<256; i+=128) a[512+i]=skip_value<16>(d+e1,w.skip[2],i);
  a[768+t]=skip_value<8>(d+e2,w.skip[1],t);
  a[896+t]=skip_value<8>(d+e3,w.skip[0],t)+erb[row*128+(t%8)*16+t/8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  b[t]=depth<8,1>(a+896,w.up[0],t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  a[768+t]+=point<8>(b,w.up[0].point,t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<256; i+=128) b[i]=upsample<8>(a+768,w.up[1],i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<256; i+=128) a[512+i]+=point<16>(b,w.up[1].point,i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<512; i+=128) b[i]=upsample<16>(a+512,w.up[2],i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=t; i<512; i+=128) a[i]+=point<32>(b,w.up[2].point,i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t<32) {
    float v=w.mask_bias;
    #pragma unroll
    for (uint k=0; k<16; ++k) {
      const uint j=k*32+t;
      if (t) v=fma(a[j-1],w.mask[k*3],v);
      v=fma(a[j],w.mask[k*3+1],v);
      if (t<31) v=fma(a[j+1],w.mask[k*3+2],v);
    }
    d[gains+t]=1.0f/(1.0f+exp(-v));
  }
}
)msl";

  Buffer weights;
  Pipeline encoder, decoder;
  HushConvMetal(id<MTLDevice> device, const HushModel& model, std::size_t capacity) {
    if (!capacity || capacity>128) throw std::invalid_argument("invalid Hush convolution capacity");
    NSError* error=nil;
    auto library=[device newLibraryWithSource:[NSString stringWithUTF8String:kernels]
                                      options:nil error:&error];
    if (!library) fail("compile Hush convolution shader: ",error);
    encoder=pipeline(device,library,@"hush_conv_encode");
    decoder=pipeline(device,library,@"hush_conv_decode");
    weights=allocate(device,weight_count);
    auto* data=static_cast<float*>(weights.contents);
    std::size_t cursor=0;
    // Match ConvWeights exactly. Only the two causal kernels and the final
    // mask have non-standard shapes. Depthwise convolutions have no bias.
    auto copy=[&](const OnnxGraph& graph,int node,int slot,std::size_t count) {
      if (count>weight_count-cursor) throw std::logic_error("Hush convolution weight overflow");
      std::copy_n(values(graph,node,slot,count),count,data+cursor);
      cursor+=count;
    };
    auto pointwise=[&](const OnnxGraph& graph,int node) {
      copy(graph,node,1,256);
      copy(graph,node,2,16);
    };
    auto separable=[&](const OnnxGraph& graph,int node) {
      copy(graph,node,1,48);
      pointwise(graph,node+1);
    };
    const auto& enc=model.encoder;
    const auto& erb=model.erb_decoder;
    copy(enc,17,1,144);
    copy(enc,17,2,16);
    copy(enc,45,1,144);
    pointwise(enc,46);
    for (int i : {19,22,25,48}) separable(enc,i);
    copy(enc,74,1,4096);
    for (int i : {81,87,93,99}) pointwise(erb,i);
    for (int i : {84,90,96}) separable(erb,i);
    copy(erb,102,1,48);
    copy(erb,102,2,1);
    copy(model.df_decoder,56,1,160);
    copy(model.df_decoder,56,2,10);
    if (cursor!=weight_count) throw std::logic_error("Hush convolution weights incomplete");
  }

  void encode(Encoder enc,std::size_t n,Buffer data,Buffer encoded) const {
    [enc setComputePipelineState:encoder];
    [enc setBuffer:data offset:0 atIndex:0];
    [enc setBuffer:weights offset:0 atIndex:1];
    [enc setBuffer:encoded offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  void decode(Encoder enc,std::size_t n,Buffer data,Buffer erb_projection,Buffer df_projection) const {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:decoder];
    [enc setBuffer:data offset:0 atIndex:0];
    [enc setBuffer:weights offset:0 atIndex:1];
    [enc setBuffer:erb_projection offset:0 atIndex:2];
    [enc setBuffer:df_projection offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2,n,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  std::size_t allocated_bytes() const { return weights.allocatedSize; }
};
