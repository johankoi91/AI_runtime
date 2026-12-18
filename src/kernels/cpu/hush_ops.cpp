#include "runtime/detail/hush_ops.h"

#include <algorithm>
#include <cmath>

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace runtime::hush_ops {
namespace {
#if defined(__aarch64__) && defined(__ARM_NEON)
// Keep a full tile in registers. The inner loop reads one contiguous strip
// of the original [in,out] weight matrix per input, with no transposition.
template<int N>
void projection(const float* x, const float* w, float* y, int in, int out, bool relu) {
  for (int j = 0; j < out; j += 4 * N) {
    float32x4_t sum[N]{};
    for (int k = 0; k < in; ++k)
      for (int v = 0; v < N; ++v)
        sum[v] = vfmaq_n_f32(sum[v], vld1q_f32(w + k * out + j + 4 * v), x[k]);
    for (int v = 0; v < N; ++v)
      vst1q_f32(y + j + 4 * v, relu ? vmaxq_f32(sum[v], vdupq_n_f32(0)) : sum[v]);
  }
}

// Fuse two independent output channels over the same contiguous input tile.
template<int N>
void mix(const float* x, const float* w, const float* bias, float* y, int width,
         int out, const float* residual) {
  for (int c = 0; c < out; c += 2) {
    for (int j = 0; j < width; j += 4 * N) {
      float32x4_t a[N], b[N];
      for (int i = 0; i < N; ++i) {
        a[i] = vdupq_n_f32(bias[c]);
        b[i] = vdupq_n_f32(bias[c + 1]);
      }
      for (int k = 0; k < 16; ++k) {
        for (int i = 0; i < N; ++i) {
          const auto v = vld1q_f32(x + k * width + j + i * 4);
          a[i] = vfmaq_n_f32(a[i], v, w[c * 16 + k]);
          b[i] = vfmaq_n_f32(b[i], v, w[c * 16 + k + 16]);
        }
      }
      for (int i = 0; i < N; ++i) {
        const auto pos = c * width + j + i * 4;
        auto first = vmaxq_f32(a[i], vdupq_n_f32(0));
        auto second = vmaxq_f32(b[i], vdupq_n_f32(0));
        if (residual) {
          first = vaddq_f32(first, vld1q_f32(residual + pos));
          second = vaddq_f32(second, vld1q_f32(residual + pos + width));
        }
        vst1q_f32(y + pos, first);
        vst1q_f32(y + pos + width, second);
      }
    }
  }
}
#endif

// A single padded output row covers the causal 3x3 front end, the skip
// connection's 1x3 depthwise convolution and the final 16-channel mask.
template<int Rows>
void convolve(const float* x, const float* w, float* y, int width, float bias, bool relu) {
  int j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  const auto zero = vdupq_n_f32(0);
  if (width % 4 == 0) {
    for (; j < width; j += 4) {
      auto sum = vdupq_n_f32(bias);
      for (int r = 0; r < Rows; ++r) {
        const auto* p = x + r * width + j;
        auto mid = vld1q_f32(p);
        auto left = j ? vld1q_f32(p - 1) : vextq_f32(zero, mid, 3);
        auto right = j + 4 < width ? vld1q_f32(p + 1) : vextq_f32(mid, zero, 1);
        sum = vfmaq_n_f32(sum, left, w[3 * r]);
        sum = vfmaq_n_f32(sum, mid, w[3 * r + 1]);
        sum = vfmaq_n_f32(sum, right, w[3 * r + 2]);
      }
      vst1q_f32(y + j, relu ? vmaxq_f32(zero, sum) : sum);
    }
  }
#endif
  for (; j < width; ++j) {
    float sum = bias;
    for (int r = 0; r < Rows; ++r) {
      const auto* p = x + r * width + j;
      if (j) sum += p[-1] * w[3 * r];
      sum += p[0] * w[3 * r + 1];
      if (j + 1 < width) sum += p[1] * w[3 * r + 2];
    }
    y[j] = relu ? std::max(0.f, sum) : sum;
  }
}
}  // namespace

void project(const float* x, const float* w, float* y, int groups, int in, int out, bool relu) {
#if defined(__APPLE__)
  // On Apple Silicon large single projections amortize the BLAS call.
  // Transpose the operation, keeping the original ONNX matrix in place.
  if (groups == 1 && in >= 128 && out >= 128) {
    cblas_sgemv(CblasRowMajor, CblasTrans, in, out, 1.f, w, out, x, 1, 0.f, y, 1);
    if (relu)
      for (int i = 0; i < out; ++i) y[i] = std::max(0.f, y[i]);
    return;
  }
#endif
  for (int g = 0; g < groups; ++g, x += in, w += in * out, y += out) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (out % 32 == 0) { projection<8>(x, w, y, in, out, relu); continue; }
    if (out == 8) { projection<2>(x, w, y, in, out, relu); continue; }
#endif
    std::fill_n(y, out, 0.f);
    for (int k = 0; k < in; ++k)
      for (int j = 0; j < out; ++j) y[j] += x[k] * w[k * out + j];
    if (relu)
      for (int j = 0; j < out; ++j) y[j] = std::max(0.f, y[j]);
  }
}

void pointwise(const float* x, const float* w, const float* bias, float* y,
               int width, int out, const float* residual) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  if (out % 2 == 0 && width % 16 == 0) return mix<4>(x, w, bias, y, width, out, residual);
  if (out % 2 == 0 && width == 8) return mix<2>(x, w, bias, y, width, out, residual);
#endif
  for (int c = 0; c < out; ++c) {
    for (int j = 0; j < width; ++j) {
      float sum = bias[c];
      for (int k = 0; k < 16; ++k) sum += x[k * width + j] * w[c * 16 + k];
      const auto pos = c * width + j;
      y[pos] = std::max(0.f, sum) + (residual ? residual[pos] : 0.f);
    }
  }
}

void depthwise(const float* x, const float* w, float* y, int width, int stride, bool transpose) {
  const int out = transpose ? width * stride : (width + stride - 1) / stride;
  for (int c = 0; c < 16; ++c, x += width, w += 3, y += out) {
    if (stride == 1) {
      if (transpose) {
        const float reversed[] = {w[2], w[1], w[0]};
        convolve<1>(x, reversed, y, width, 0, false);
      } else convolve<1>(x, w, y, width, 0, false);
      continue;
    }
    if (transpose) {
      // With stride=2 only odd columns receive two contributions.
      int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
      for (; i + 4 <= width; i += 4) {
        auto curr = vld1q_f32(x + i);
        auto next = i + 4 < width ? vld1q_f32(x + i + 1) : vextq_f32(curr, vdupq_n_f32(0), 1);
        float32x4x2_t pair{{vmulq_n_f32(curr, w[1]), vfmaq_n_f32(vmulq_n_f32(curr, w[2]), next, w[0])}};
        vst2q_f32(y + i * 2, pair);
      }
#endif
      for (; i < width; ++i) {
        y[i * 2] = w[1] * x[i];
        y[i * 2 + 1] = w[2] * x[i] + (i + 1 < width ? w[0] * x[i + 1] : 0.f);
      }
    } else {
      int j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
      auto prev = vdupq_n_f32(0);
      for (; j * 2 + 8 <= width; j += 4) {
        auto pair = vld2q_f32(x + 2 * j);
        auto left = vextq_f32(prev, pair.val[1], 3);
        auto sum = vfmaq_n_f32(vmulq_n_f32(left, w[0]), pair.val[0], w[1]);
        vst1q_f32(y + j, vfmaq_n_f32(sum, pair.val[1], w[2]));
        prev = pair.val[1];
      }
#endif
      for (; j < out; ++j) {
        const int i = j * 2;
        y[j] = (i ? x[i - 1] * w[0] : 0.f) + x[i] * w[1] +
               (i + 1 < width ? x[i + 1] * w[2] : 0.f);
      }
    }
  }
}

void causal(const float* x, const float* w, const float* bias, float* y, int channels, int width) {
  for (int c = 0; c < 16; ++c)
    convolve<3>(x + (c * channels / 16) * width * 3, w + 9 * c, y + c * width,
                width, bias ? bias[c] : 0.f, bias != nullptr);
}

void mask(const float* x, const float* w, float bias, float* y) {
  convolve<16>(x, w, y, 32, bias, false);
  for (int j = 0; j < 32; ++j) y[j] = 1.f / (1.f + std::exp(-y[j]));
}
}  // namespace runtime::hush_ops
