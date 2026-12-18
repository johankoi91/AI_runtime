#pragma once

#include <string_view>
#include "runtime/cpu_backend.h"

namespace runtime {

// Optional ONNX linear-before-reset kernel, one 256-unit time step.
// W and R each contain three 256x256 row-major matrices in z,r,h order.
// Biases have the ONNX layout [Wbz,Wbr,Wbh,Rbz,Rbr,Rbh]. The caller owns
// recurrent state, so every implementation must return the full next state.
class GruKernel {
 public:
  virtual ~GruKernel() = default;
  virtual bool supports(std::string_view) const { return true; }
  virtual void step(std::string_view node, const float* input, const float* hidden,
                    const float* W, const float* R, const float* B, float* output) const = 0;
};

#ifdef __APPLE__
void accelerated_gru_step(const float* input, const float* hidden, const float* W,
                          const float* R, const float* B, float* output);

class AcceleratedCPU : public CPUBackend, public GruKernel {
 public:
  std::string_view name() const override { return "cpu-accelerate"; }
  void step(std::string_view, const float* input, const float* hidden, const float* W,
            const float* R, const float* B, float* output) const override {
    accelerated_gru_step(input, hidden, W, R, B, output);
  }
};
#endif
}  // namespace runtime
