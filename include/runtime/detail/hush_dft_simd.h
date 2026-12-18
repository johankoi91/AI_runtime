#pragma once

#include "runtime/detail/hush_dft.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace runtime::detail {

#if defined(__aarch64__) && defined(__ARM_NEON)
// Transpose blocks of 16 independent outputs into contiguous cache lines.
// Every lane sums the input in the scalar order, without a horizontal
// reduction. Use the two original tables to retain their distinct rounding.
struct HushDFTTiles {
  struct alignas(64) Row {
    float cosine[16], sine[16];
  };
  Row analysis[10][320], synthesis[20][320];

  HushDFTTiles() {
    const auto& table = *hush_dft(320);
    auto transpose = [](auto& blocks, const auto& source) {
      std::size_t base = 0;
      for (auto& block : blocks) {
        for (int k = 0; k < 320; ++k) {
          for (int j = 0; j < 16; ++j) {
            const auto t = source[base + j][k];
            block[k].cosine[j] = t.cosine;
            block[k].sine[j] = t.sine;
          }
        }
        base += 16;
      }
    };
    transpose(analysis, table.analysis);
    transpose(synthesis, table.synthesis);
  }
};

inline const HushDFTTiles& hush_dft_tiles() {
  static const HushDFTTiles tiles;
  return tiles;
}
inline constexpr std::size_t hush_dft_simd_bytes = sizeof(HushDFTTiles);
#else
inline constexpr std::size_t hush_dft_simd_bytes = 0;
#endif

// Prewarm once outside audio processing. All sessions share the same table.
inline void prepare_hush_dft_simd() {
#if defined(__aarch64__) && defined(__ARM_NEON)
  (void)hush_dft_tiles();
#else
  (void)hush_dft(320);
#endif
}

// Raw 320-sample analysis window -> 161 interleaved complex bins.
inline void hush_analysis_320(const float* window, float* spectrum) {
  const auto& table = *hush_dft(320);
  constexpr float scale = 1.0f / 320.0f;
  alignas(64) float samples[320];
  for (int k = 0; k < 320; ++k) samples[k] = window[k] * table.window[k];
  int bin = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  for (const auto& block : hush_dft_tiles().analysis) {
    float32x4_t real[4]{}, imag[4]{};
    for (int k = 0; k < 320; ++k) {
      for (int i = 0; i < 4; ++i) {
        real[i] = vfmaq_n_f32(real[i], vld1q_f32(block[k].cosine + 4*i), samples[k]);
        imag[i] = vfmsq_n_f32(imag[i], vld1q_f32(block[k].sine + 4*i), samples[k]);
      }
    }
    for (int i = 0; i < 4; ++i) {
      const float32x4x2_t pair{{vmulq_n_f32(real[i], scale), vmulq_n_f32(imag[i], scale)}};
      vst2q_f32(spectrum + 2*bin + 8*i, pair);
    }
    bin += 16;
  }
#endif
  // The Nyquist bin is the sole remainder on ARM64.
  for (; bin < 161; ++bin) {
    float re = 0, im = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (int k = 0; k < 320; ++k) {
      re += samples[k] * table.analysis[bin][k].cosine;
      im -= samples[k] * table.analysis[bin][k].sine;
    }
    spectrum[2*bin] = re * scale;
    spectrum[2*bin+1] = im * scale;
  }
}

// 161 interleaved complex bins -> 320 windowed samples before overlap-add.
inline void hush_synthesis_320(const float* spectrum, float* time) {
  const auto& table = *hush_dft(320);
  // Expand the conjugate half once, outside the output loops.
  alignas(64) float re[320], im[320];
  for (int k = 0; k < 320; ++k) {
    const int bin = k <= 160 ? k : 320-k;
    re[k] = spectrum[2*bin];
    im[k] = k <= 160 ? spectrum[2*bin+1] : -spectrum[2*bin+1];
  }
#if defined(__aarch64__) && defined(__ARM_NEON)
  int sample = 0;
  for (const auto& block : hush_dft_tiles().synthesis) {
    float32x4_t inverse[4]{};
    for (int k = 0; k < 320; ++k) {
      for (int i = 0; i < 4; ++i) {
        const auto c = vld1q_f32(block[k].cosine + 4*i);
        const auto s = vld1q_f32(block[k].sine + 4*i);
        inverse[i] += c * re[k] - s * im[k];
      }
    }
    for (int i = 0; i < 4; ++i) {
      const auto window = vld1q_f32(table.window.data() + sample + 4*i);
      vst1q_f32(time + sample + 4*i, vmulq_f32(inverse[i], window));
    }
    sample += 16;
  }
#else
  for (int j = 0; j < 320; ++j) {
    float value = 0;
    for (int k = 0; k < 320; ++k) {
      const auto& t = table.synthesis[j][k];
      value += re[k] * t.cosine - im[k] * t.sine;
    }
    time[j] = value * table.window[j];
  }
#endif
}
}  // namespace runtime::detail
