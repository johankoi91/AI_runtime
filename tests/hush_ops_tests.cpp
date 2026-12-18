#include "runtime/detail/hush_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ops = runtime::hush_ops;
using Values = std::vector<float>;
double worst = 0;
std::size_t checked = 0;

Values data(int n) {
  static std::uint32_t seed = 7349;
  Values values(n);
  for (auto& v : values) {
    seed = seed * 1664525u + 1013904223u;
    v = (static_cast<int>(seed >> 16) - 32768) / 65536.f;
  }
  return values;
}

void verify(const Values& y, const Values& ref, const char* name) {
  for (std::size_t j = 0; j < y.size(); ++j) {
    const double error = std::abs(double(ref[j]) - y[j]);
    if (!std::isfinite(error) || error > 1e-5)
      throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(j));
    worst = std::max(worst, error);
    ++checked;
  }
}

void projection(int groups, int in, int out) {
  const auto x = data(groups * in), w = data(groups * in * out);
  auto y = data(groups * out);
  Values reference(y.size());
  for (bool relu : {false, true}) {
    for (int g = 0; g < groups; ++g) {
      for (int j = 0; j < out; ++j) {
        double sum = 0;
        for (int i = 0; i < in; ++i) sum += double(x[g * in + i]) * w[(g * in + i) * out + j];
        reference[g * out + j] = relu ? std::max(0., sum) : sum;
      }
    }
    ops::project(x.data(), w.data(), y.data(), groups, in, out, relu);
    verify(y, reference, "grouped projection");
  }
}

void pointwise(int width, int out) {
  const auto x = data(16 * width), w = data(out * 16), bias = data(out), residual = data(width * out);
  Values y(residual.size()), reference(y.size());
  for (int c = 0; c < out; ++c)
    for (int j = 0; j < width; ++j) {
      double sum = bias[c];
      for (int k = 0; k < 16; ++k) sum += double(w[c * 16 + k]) * x[k * width + j];
      reference[c * width + j] = std::max(0., sum);
    }
  ops::pointwise(x.data(), w.data(), bias.data(), y.data(), width, out);
  verify(y, reference, "pointwise");
  for (std::size_t i = 0; i < y.size(); ++i) reference[i] += residual[i];
  ops::pointwise(x.data(), w.data(), bias.data(), y.data(), width, out, residual.data());
  verify(y, reference, "ReLU before residual");
  y = residual;
  ops::pointwise(x.data(), w.data(), bias.data(), y.data(), width, out, y.data());
  verify(y, reference, "in-place residual");
}

void depthwise(int width, int stride, bool transpose) {
  const int out = transpose ? width * stride : (width + stride - 1) / stride;
  const auto x = data(16 * width), w = data(16 * 3);
  Values y(16 * out), reference(y.size());
  for (int c = 0; c < 16; ++c)
    for (int j = 0; j < (transpose ? width : out); ++j)
      for (int k = 0; k < 3; ++k) {
        const int pos = j * stride + k - 1;
        if (pos < 0 || pos >= (transpose ? out : width)) continue;
        reference[c * out + (transpose ? pos : j)] += w[c * 3 + k] * x[c * width + (transpose ? j : pos)];
      }
  ops::depthwise(x.data(), w.data(), y.data(), width, stride, transpose);
  verify(y, reference, transpose ? "transposed convolution" : "depthwise convolution");
}

double taps(const float* x, const float* w, int rows, int width, int j) {
  double sum = 0;
  for (int i = 0; i < rows; ++i)
    for (int k = 0; k < 3; ++k)
      if (j + k >= 1 && j + k <= width)
        sum += double(x[i * width + j + k - 1]) * w[i * 3 + k];
  return sum;
}

void causal(int channels, int width) {
  const auto x = data(channels * 3 * width), w = data(16 * 9), bias = data(16);
  Values y(16 * width), reference(y.size());
  for (bool relu : {false, true}) {
    for (int c = 0; c < 16; ++c)
      for (int j = 0; j < width; ++j) {
        const int group = c / (16 / channels);
        double sum = taps(x.data() + group * 3 * width, w.data() + c * 9, 3, width, j);
        reference[c * width + j] = relu ? std::max(0., sum + bias[c]) : sum;
      }
    ops::causal(x.data(), w.data(), relu ? bias.data() : nullptr, y.data(), channels, width);
    verify(y, reference, "causal convolution");
  }
}

void mask() {
  const auto x = data(16 * 32), w = data(16 * 3);
  Values y(32), reference(32);
  for (int j = 0; j < 32; ++j)
    reference[j] = 1. / (1. + std::exp(-(.125 + taps(x.data(), w.data(), 16, 32, j))));
  ops::mask(x.data(), w.data(), .125f, y.data());
  verify(y, reference, "mask sigmoid");
}
}  // namespace

int main() {
  try {
    projection(16, 32, 8);
    projection(8, 16, 32);
    projection(1, 128, 256);
    projection(1, 256, 128);
    projection(1, 256, 640);
    projection(3, 7, 11);
    for (int width : {1, 7, 8, 15, 16, 32, 64}) {
      for (int out : {10, 16}) pointwise(width, out);
      for (int stride : {1, 2})
        for (bool transpose : {false, true}) depthwise(width, stride, transpose);
    }
    causal(1, 32);
    causal(2, 64);
    causal(2, 7);
    mask();
    std::cout << "Hush operators: " << checked << " values, max absolute error " << worst << '\n';
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
