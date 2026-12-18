#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace runtime {
struct HushModel;

enum class ProjectionPath { Metal, TensorOps, CoreML };

// Per-stream buffer. A CPU GRU writes directly to the 256 floats which
// the Metal kernels and Core ML feature provider consume on this hop.
class SharedProjectionInput {
 public:
  SharedProjectionInput();
  ~SharedProjectionInput();
  float* data() const;
 private:
  friend class HushDeviceProjection;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct ProjectionStats {
  // Explicit host copies only, not driver traffic or on-device layout changes.
  std::size_t input_bytes = 0;
  std::size_t output_bytes = 0;
  double gpu_us = 0;  // Metal command timestamps; unavailable for Core ML
  bool activated = false;
};

// One owner per in-flight stream. Calls and access to the shared buffers must
// be serialized. Model weights are copied once during construction. A caller
// must qualify each candidate against its own accuracy and deadline limits.
class HushDeviceProjection {
 public:
  HushDeviceProjection(const HushModel& model, ProjectionPath path);
  ~HushDeviceProjection();
  HushDeviceProjection(const HushDeviceProjection&) = delete;
  HushDeviceProjection& operator=(const HushDeviceProjection&) = delete;

  bool available() const;
  std::string reason() const;
  std::string preferred_device() const;  // a plan preference, not hardware proof

  // Writable 256-float input, readable 640-float result. Both remain owned by
  // this object. Output is valid after a successful run until the next run.
  float* input_data() const;
  const float* output_data() const;
  // x can be input_data() to avoid staging. Pass nullptr for y to consume the
  // result via output_data(). The optional tanh is evaluated on the selected
  // path. On false ignore the result and recompute only this stateless step.
  bool run(const float* x, float* y, ProjectionStats& stats, bool activate = false,
           const SharedProjectionInput* shared = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace runtime
