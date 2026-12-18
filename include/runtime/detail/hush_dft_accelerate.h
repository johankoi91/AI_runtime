#pragma once

#include "runtime/detail/hush_dft_simd.h"

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace runtime::detail {

#if defined(__APPLE__)
namespace hush_dft_accelerate {

// vDSP's real, mixed-radix DFT supports 320 = 5 * 2^6. Both setups are
// created before publication. Every execution supplies its own scratch arrays.
struct Plans {
  const vDSP_DFT_Setup forward =
      vDSP_DFT_zrop_CreateSetup(nullptr, 320, vDSP_DFT_FORWARD);
  const vDSP_DFT_Setup inverse =
      vDSP_DFT_zrop_CreateSetup(nullptr, 320, vDSP_DFT_INVERSE);
  alignas(64) float window[320];

  Plans() {
    for (int j = 0; j < 320; ++j) window[j] = vorbis_window(j, 320);
  }
  Plans(const Plans&) = delete;
  Plans& operator=(const Plans&) = delete;
  ~Plans() {
    if (inverse) vDSP_DFT_DestroySetup(inverse);
    if (forward) vDSP_DFT_DestroySetup(forward);
  }
};

inline const Plans& plans() {
  static const Plans value;
  return value;
}

struct alignas(64) Split {
  float real[160];
  float imag[160];
};

}  // namespace hush_dft_accelerate
#endif

inline bool hush_dft_accelerate_available() {
#if defined(__APPLE__)
  const auto& p = hush_dft_accelerate::plans();
  return p.forward && p.inverse;
#else
  return false;
#endif
}

inline void prepare_hush_dft_accelerate() {
  if (!hush_dft_accelerate_available()) prepare_hush_dft_simd();
}

// 320 raw samples -> Hush's 161 explicit interleaved complex bins.
inline void hush_analysis_320_fast(const float* window, float* spectrum) {
#if defined(__APPLE__)
  if (hush_dft_accelerate_available()) {
    const auto& p = hush_dft_accelerate::plans();
    hush_dft_accelerate::Split x, y;
    for (int i = 0; i < 160; ++i) {
      x.real[i] = window[2*i] * p.window[2*i];
      x.imag[i] = window[2*i+1] * p.window[2*i+1];
    }
    vDSP_DFT_Execute(p.forward, x.real, x.imag, y.real, y.imag);

    // Real forward vDSP transforms have gain 2. Hush divides by N.
    constexpr float scale = 1.0f / (2.0f * 320.0f);
    spectrum[0] = y.real[0] * scale;
    spectrum[1] = 0.0f;
    for (int k = 1; k < 160; ++k) {
      spectrum[2*k] = y.real[k] * scale;
      spectrum[2*k+1] = y.imag[k] * scale;
    }
    spectrum[320] = y.imag[0] * scale;  // packed Nyquist bin
    spectrum[321] = 0.0f;
    return;
  }
#endif
  hush_analysis_320(window, spectrum);
}

// The inverse DFT is unnormalized. The caller owns overlap-add history.
inline void hush_synthesis_320_fast(const float* spectrum, float* time) {
#if defined(__APPLE__)
  if (hush_dft_accelerate_available()) {
    const auto& p = hush_dft_accelerate::plans();
    hush_dft_accelerate::Split x, y;
    x.real[0] = spectrum[0];
    x.imag[0] = spectrum[320];
    for (int k = 1; k < 160; ++k) {
      x.real[k] = spectrum[2*k];
      x.imag[k] = spectrum[2*k+1];
    }
    vDSP_DFT_Execute(p.inverse, x.real, x.imag, y.real, y.imag);
    for (int j = 0; j < 160; ++j) {
      time[2*j] = y.real[j] * p.window[2*j];
      time[2*j+1] = y.imag[j] * p.window[2*j+1];
    }
    return;
  }
#endif
  hush_synthesis_320(spectrum, time);
}

}  // namespace runtime::detail
