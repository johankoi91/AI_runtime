#pragma once

// Study-only storage for FP16 variants and standalone Hush checkpoints.
// All dispatches reuse the production kernels and panel implementation.
#include "../../src/hush_tensor_kernels.h"
#include "runtime/detail/hush_topology.h"
#include "runtime/hush_model.h"
#include <algorithm>
#include <cmath>

namespace vf_tensor {
namespace impl = runtime::hush_tensor::impl;
class Kernels {
  using Buffer=impl::Buffer;
  using Encoder=impl::Encoder;
  using u32=std::uint32_t;
  static constexpr u32 plane=768*256, bias_count=1536;
  const u32 parts_;
  const std::size_t operand_bytes_;
  Buffer weights_, biases_;
  runtime::hush_tensor::Kernels kernels_;

  template<typename Scalar>
  void prepare_weights(const runtime::HushModel& model) {
    auto* dst=static_cast<Scalar*>(weights_.contents);
    auto* bias=static_cast<float*>(biases_.contents);
    auto read=[](const runtime::OnnxGraph& g,unsigned node,unsigned slot,std::size_t count) {
      const auto& w=g.initializer(g.nodes.at(node).inputs.at(slot)).values;
      if (w.size()!=count || !std::all_of(w.begin(),w.end(),[](float x){return std::isfinite(x);}))
        throw std::invalid_argument("invalid TensorOps Hush weight");
      return w.data();
    };
    auto matrix=[&](const float* w,u32 rows,bool transpose) {
      const u32 count=rows*256;
      for (u32 i=0;i<count;++i) {
        float v=w[transpose ? (i%256)*rows+i/256 : i];
        dst[i]=static_cast<Scalar>(v);
        if (!std::isfinite(float(dst[i]))) throw std::invalid_argument("weight outside operand range");
        if (parts_==2) dst[count+i]=static_cast<Scalar>((v-float(dst[i]))*1024.f);
      }
      dst+=count*parts_;
    };
    auto cell=[&](const runtime::OnnxGraph& g,unsigned node) {
      matrix(read(g,node,1,plane),768,false);
      matrix(read(g,node,2,plane),768,false);
      std::copy_n(read(g,node,3,bias_count),bias_count,bias);
      bias+=bias_count;
    };
    cell(model.encoder,128);
    cell(model.erb_decoder,43);
    for (unsigned i:{38,45,52}) cell(model.df_decoder,i);
    matrix(read(model.df_decoder,73,1,256*640),640,true);
  }

 public:
  Kernels(id<MTLDevice> gpu,const runtime::HushModel& model,std::size_t capacity,bool split,
          bool native_fp32=false)
      : parts_(split?2:1),operand_bytes_(native_fp32?sizeof(float):sizeof(__fp16)),
        kernels_(gpu,capacity,split,native_fp32) {
    if(!runtime::matches_hush_topology(model)) throw std::invalid_argument("invalid Hush model");
    weights_=impl::allocate(gpu,(10*plane+640*256)*parts_*operand_bytes_);
    biases_=impl::allocate(gpu,5*bias_count*sizeof(float));
    if (native_fp32) prepare_weights<float>(model);
    else prepare_weights<__fp16>(model);
  }

  void gru(Encoder enc,u32 layer,std::size_t n,Buffer x,std::size_t xByteOffset,u32 xStride,
           Buffer history,std::size_t historyByteOffset,Buffer next,std::size_t nextByteOffset,
           u32 stateStride) const {
    if (layer>=5) throw std::invalid_argument("invalid GRU layer");
    kernels_.gru(enc,weights_,layer*2*plane*parts_*operand_bytes_,biases_,layer*bias_count*sizeof(float),
                 n,x,xByteOffset,xStride,history,historyByteOffset,next,nextByteOffset,stateStride);
  }
  void projection(Encoder enc,std::size_t n,Buffer states,std::size_t byteOffset,u32 stride,
                  Buffer y) const {
    kernels_.projection(enc,weights_,10*plane*parts_*operand_bytes_,n,states,byteOffset,stride,y);
  }
  std::size_t matmul_threads(std::size_t n) const { return kernels_.matmul_threads(n); }
  std::size_t weight_bytes() const { return weights_.length+biases_.length; }
  std::size_t workspace_bytes() const { return kernels_.workspace_bytes(); }
  std::size_t allocated_bytes() const {
    return weights_.allocatedSize+biases_.allocatedSize+kernels_.allocated_bytes();
  }
};
} // namespace vf_tensor
