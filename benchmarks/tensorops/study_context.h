#pragma once
#include "tensor_kernels.h"

// This control is defined only by the external test executable. Each
// comparison uses exactly one context and one serial submitting thread.
namespace vf_tensor {
struct Study {
  Kernels* kernel=nullptr;
  unsigned mask=0; // bits 0..4 = encoder/ERB/DF GRUs, bit 5 = final projection
  uint64_t recurrent=0, projections=0;
  bool layer(unsigned i) const { return (mask & (1u<<i))!=0; }
};
inline thread_local Study study;
}
