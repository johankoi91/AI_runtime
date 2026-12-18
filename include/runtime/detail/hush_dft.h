#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace runtime::detail {
inline constexpr float hush_pi = 3.14159265358979323846f;

inline float vorbis_window(std::size_t sample, std::size_t size) {
  const float phase = 0.5f * hush_pi * (sample + 0.5f) / (size / 2.0f);
  const float sine = std::sin(phase);
  return std::sin(0.5f * hush_pi * sine * sine);
}

struct Twiddle {
  float cosine, sine;
};

// Preserve each transform's original float rounding. Analysis multiplies
// integer indices first, whereas synthesis rounds after multiplying by bin.
inline Twiddle analysis_twiddle(std::size_t bin, std::size_t sample, std::size_t size) {
  const float angle = 2.0f * hush_pi * static_cast<float>(bin * sample) / size;
  return {std::cos(angle), std::sin(angle)};
}
inline Twiddle synthesis_twiddle(std::size_t bin, std::size_t sample, std::size_t size) {
  const float angle = 2.0f * hush_pi * bin * sample / size;
  return {std::cos(angle), std::sin(angle)};
}

struct HushDFT {
  static constexpr std::size_t size = 320;
  std::array<float, size> window;
  std::array<std::array<Twiddle, size>, size / 2 + 1> analysis;
  std::array<std::array<Twiddle, size>, size> synthesis;

  HushDFT() {
    for (std::size_t sample = 0; sample < size; ++sample) {
      window[sample] = vorbis_window(sample, size);
      for (std::size_t bin = 0; bin < size; ++bin)
        synthesis[sample][bin] = synthesis_twiddle(bin, sample, size);
    }
    for (std::size_t bin = 0; bin < analysis.size(); ++bin)
      for (std::size_t sample = 0; sample < size; ++sample)
        analysis[bin][sample] = analysis_twiddle(bin, sample, size);
  }
};

// One immutable instance across sessions and translation units. Other FFT
// sizes retain the direct calculation without allocating additional tables.
inline const HushDFT* hush_dft(std::size_t size) {
  if (size != HushDFT::size) return nullptr;
  static const HushDFT table;
  return &table;
}
}  // namespace runtime::detail
