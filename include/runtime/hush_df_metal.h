#pragma once

#include <cstddef>
#include <memory>

namespace runtime {
struct HushModel;
struct HushHistory;
namespace voiceflow { class HushRuntime; }

// Internal command plan. All variants share the existing FP32 inputs,
// outputs, weights, queue and state layout.
enum class HushGPUPlan { Shader, TensorGRU, TensorFull };

// One batch is one hop from N independent streams. Construct once per
// in-flight batch, qualify the output, then reuse the shared storage.
// The caller keeps model alive, owns stream history and commits next()
// only after wait().
class HushDFMetal {
 public:
  explicit HushDFMetal(const HushModel& model, std::size_t capacity = 128);
  ~HushDFMetal();
  HushDFMetal(const HushDFMetal&) = delete;
  HushDFMetal& operator=(const HushDFMetal&) = delete;

  // Four disjoint row-major FP32 buffers. Pointers are stable for the
  // object's lifetime. Do not access them between submit() and wait().
  float* inputs();                 // [N,256] projected DF input
  float* previous();               // [N,3,256] recurrent states before hop
  const float* next() const;       // [N,3,256] recurrent states after hop
  const float* projection() const; // [N,640] after tanh, before residual

  // Single caller. Invalid sizes, overlapping submissions and GPU errors
  // throw. On failure the caller can replay this hop using the old state.
  void submit(std::size_t n);
  void wait();
  void run(std::size_t n);

  // Opt in once before timing. The original three-layer submission still
  // works after setup. The full command computes its own inputs() from
  // encoded(), reads both previous buffers and writes both next buffers,
  // projection() and erb_projection(). Follow submit_full() with wait().
  void enable_full();
  // Internal FP32 experiments: 0 legacy, 1 GRUs, 2 adds encoder,
  // 3 adds decoder/filter to 1, 4 complete graph. Prepare before first use.
  void enable_residency(unsigned level, std::size_t streams=0);
  unsigned residency() const;
  bool full_enabled() const;
  float* encoded();                    // [N,128] before encoder input projection
  float* extra_previous();             // [N,2,256] encoder, ERB
  const float* extra_next() const;      // [N,2,256] encoder, ERB
  const float* erb_projection() const;  // [N,128] after ERB output ReLU
  // Prepare TensorOps only on a control thread, after enable_full().
  // Preparation may fail without disabling the fused Shader path.
  bool tensor_supported() const noexcept;
  void enable_tensor();
  bool tensor_enabled() const;
  void quarantine_tensor();
  void submit_full(std::size_t n, HushGPUPlan plan=HushGPUPlan::Shader);
  // Retained through wait(), including a rejected completion.
  HushGPUPlan last_plan() const;

  std::size_t capacity() const { return capacity_; }
  const HushModel& model() const { return *model_; }
  // Single-caller state, not a lock. Busy lasts through wait(), even after
  // the GPU has finished. Quarantine blocks future commands, not draining.
  bool busy() const;
  bool healthy() const { return healthy_; }
  bool recommended(std::size_t n, double remaining_us) const;
  void quarantine() { healthy_=false; }
  double gpu_us() const;               // last completed command's GPU time
  std::size_t weight_bytes() const;    // immutable weights and biases
  std::size_t workspace_bytes() const; // all enabled tensors at capacity
  std::size_t allocated_bytes() const; // MTLResource allocatedSize total

 private:
  friend class voiceflow::HushRuntime;
  friend class HushPlan;
  void inherit_history(HushDFMetal&);
  bool owns(const HushHistory&) const;
  std::shared_ptr<HushHistory> acquire();
  float* stage(std::size_t row, const HushHistory&, unsigned current);
  void submit_resident(std::size_t n,HushGPUPlan plan);
  bool valid_resident(std::size_t n) const;
  bool fail_completion_=false;
  bool fail_tensor_completion_=false;
  bool tensor_quarantined_=false;
  bool healthy_=true;
  const HushModel* model_;
  std::size_t capacity_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace runtime
