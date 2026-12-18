#include "runtime/hush_gru.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <cmath>

namespace runtime {

void accelerated_gru_step(const float* input, const float* hidden, const float* W,
                          const float* R, const float* B, float* output) {
  // ONNX stores the update, reset and candidate projections as contiguous
  // row-major blocks. Each matrix is shared read-only across sessions.
  constexpr int n = 256;
  alignas(64) float x[3 * n], h[3 * n];
  cblas_sgemv(CblasRowMajor, CblasNoTrans, 3 * n, n, 1.f, W, n, input, 1, 0.f, x, 1);
  cblas_sgemv(CblasRowMajor, CblasNoTrans, 3 * n, n, 1.f, R, n, hidden, 1, 0.f, h, 1);
  for (int j = 0; j < n; ++j) {
    const float z = B[j] + B[3 * n + j] + x[j] + h[j];
    const float r = B[n + j] + B[4 * n + j] + x[n + j] + h[n + j];
    const float update = 1.f / (1.f + std::exp(-z));
    const float reset = 1.f / (1.f + std::exp(-r));
    // linear_before_reset=1 places the recurrent candidate bias inside the gate.
    const float candidate = std::tanh(B[2 * n + j] + x[2 * n + j] +
                                      reset * (h[2 * n + j] + B[5 * n + j]));
    output[j] = update * hidden[j] + (1.f - update) * candidate;
  }
}

}  // namespace runtime
