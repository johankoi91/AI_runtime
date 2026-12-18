#pragma once

#include <memory>
#include <span>
#include "runtime/hush_gru.h"
#include "runtime/hush_model.h"
#include "runtime/hush_df_metal.h"

namespace runtime {
#ifdef __APPLE__
struct OnnxStreamState;
class ProjectionRouter;
class HushDFMetal;

// Opt in for the audio path. Unsupported graphs use AcceleratedCPU's generic
// executor. No model or session state is stored on this shared backend.
class PlannedCPU final : public AcceleratedCPU {
 public:
  enum class Transform { Scalar, Neon, FastInverse, Fast };
  PlannedCPU() = default;
  explicit PlannedCPU(std::shared_ptr<ProjectionRouter> router, bool vector_dft=true)
      : PlannedCPU(std::move(router),vector_dft?Transform::Neon:Transform::Scalar) {}
  PlannedCPU(std::shared_ptr<ProjectionRouter> router, Transform transform)
      : router_(std::move(router)), transform_(transform) {}
  bool vector_dft() const { return transform_!=Transform::Scalar; }
  bool fast_analysis() const { return transform_==Transform::Fast; }
  bool fast_synthesis() const { return fast_analysis() || transform_==Transform::FastInverse; }
  ProjectionRouter* router() const noexcept { return router_.get(); }
  std::string_view name() const override { return "cpu-planned"; }
 private:
  std::shared_ptr<ProjectionRouter> router_;
  Transform transform_=Transform::Neon;
};

// A prepared, single-stream realization of the Hush graph, borrowing immutable
// weights from model. Keep model alive and unchanged until the plan is destroyed.
class HushPlan {
 public:
  static std::unique_ptr<HushPlan> compile(const HushModel& model);
  ~HushPlan();
  void reset();
  bool prepare_shared_input();
  // Exactly one hop. Disjoint contiguous Float32 vectors of 32/128/32/640.
  void run(const float* erb, const float* spec, float* mask, float* coefs,
           ProjectionRouter* router = nullptr);
  struct Lane {
    HushPlan* plan;
    const float *erb, *spec;
    float *mask, *coefs;
    // Optional audio-only buffers; a decoder can emit the filtered spectrum directly.
    const float* spectrum=nullptr;
    float* filtered=nullptr;
    std::vector<float>* history=nullptr;
  };
  // One hop from each independent plan, all compiled from the same model.
  // The caller retains ownership. False indicates an in-place CPU recovery.
  static bool run_synchronized(std::span<const Lane> lanes, HushDFMetal& metal, bool full=false,
                               HushGPUPlan plan=HushGPUPlan::Shader);
  std::size_t workspace_bytes() const;
  // Advance only the causal windows and recurrent cells of an expired hop.
  void advance_state(const float* erb, const float* spec);
  // Transfer model state between completed hops. The audio frontend, DF
  // spectrum history and overlap-add tail remain owned by the session.
  void export_state(OnnxStreamState& encoder, OnnxStreamState& erb, OnnxStreamState& df) const;
  // Requires the complete state of the same model. Invalid state is rejected
  // before modifying the plan. Use reset() for a fresh stream.
  void import_state(const OnnxStreamState& encoder, const OnnxStreamState& erb,
                    const OnnxStreamState& df);
 private:
  friend class HushStreamSession;
  const HushModel& model() const;
  void sync_filter(std::vector<float>&);
  static bool run_resident(std::span<const Lane>, HushDFMetal&, HushGPUPlan);
  std::unique_ptr<HushPlan> fresh() const;
  struct Impl;
  explicit HushPlan(std::unique_ptr<Impl>);
  explicit HushPlan(const HushModel& model);
  std::unique_ptr<Impl> impl_;
};
#endif
}  // namespace runtime
