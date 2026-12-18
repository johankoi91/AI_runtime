#pragma once

// Single-hop Float32 kernels for validated Hush shapes. Buffers are contiguous
// and disjoint, except that pointwise may overwrite its residual in place.
namespace runtime::hush_ops {

// x[g,in] times the original ONNX matrices w[g,in,out], then optional ReLU.
void project(const float* x, const float* w, float* y, int groups, int in, int out, bool relu);

// x[16,width], w[out,16]. Apply bias, ReLU, then the optional residual.
void pointwise(const float* x, const float* w, const float* bias, float* y,
               int width, int out, const float* residual = nullptr);

// Channels=16, width-three kernel, one zero on either edge. Hush uses
// stride 1 or 2; the transposed stride-2 path includes one output-padding slot.
void depthwise(const float* x, const float* w, float* y, int width, int stride, bool transpose);

// x[channels,3,width], w[16,1,3,3], groups=channels. Bias enables fused ReLU.
void causal(const float* x, const float* w, const float* bias, float* y, int channels, int width);

// Final ERB mask. x[16,32], w[16,3], y[32], width padding 1 and sigmoid.
void mask(const float* x, const float* w, float bias, float* y);

}  // namespace runtime::hush_ops
