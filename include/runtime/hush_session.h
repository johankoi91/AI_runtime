#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/hush_model.h"
#include "runtime/hush_df_metal.h"
#include "runtime/onnx_executor.h"
#include "runtime/audio.h"
#include "runtime/hush_frontend.h"

namespace runtime {

class HushPlan;
class PlannedCPU;
class HushDFMetal;
namespace voiceflow { class Hush; struct ComparisonGraph; }

struct StateBinding {
  std::string input_name;
  std::string output_name;
};

struct HushDecoderOutputs {
  std::unordered_map<std::string, Tensor> erb;
  std::unordered_map<std::string, Tensor> df;
};

class HushStreamSession {
 public:
  HushStreamSession(
      const HushModel& model,
      const Backend& backend,
      std::vector<StateBinding> encoder_state = {});
#ifdef __APPLE__
  // The checkpoint and backend must outlive the session.
  HushStreamSession(const HushPlan& prepared, const PlannedCPU& cpu);
#endif
  ~HushStreamSession();

  // A compatible audio session can resume its plan after generic execution
  // or tracing. Only switch at a completed invocation boundary.
  bool uses_static_plan() const;

  // Consume 1..32 complete, contiguous hops whose outputs have expired.
  // The optional fast path prunes only stateless outputs and fully computes
  // the last hop to restore overlap-add for subsequent normal processing.
  void advance_expired(const std::vector<AudioFrame>& frames, MemoryPool& pool, bool fast = false);

  // Switch between completed calls. The selected backend must remain alive until
  // replaced or the session is destroyed. Audio calls retain their legacy backend
  // argument for compatibility. Only this method changes where operators run.
  void set_backend(const Backend& backend);
#ifdef __APPLE__
  // Explicit synchronized multi-session execution, one hop per stream.
  // Storage belongs to the caller. Empty or duplicate lanes are rejected.
  struct Lane {
    HushStreamSession* session;
    const AudioFrame* input;
    MemoryPool* pool;
  };
  enum class BatchPolicy { Automatic, Metal, MetalAllGRU };
  // A false result means CPU completed this batch. Keep each lane's pool
  // alive through the call, then reset it before the following hop.
  static bool process_synchronized(std::span<const Lane> lanes,
                                   HushDFMetal& device, std::vector<AudioFrame>& output,
                                   BatchPolicy policy=BatchPolicy::Automatic,
                                   HushGPUPlan plan=HushGPUPlan::Shader);
#endif

  std::unordered_map<std::string, Tensor> process_encoder(
      const std::unordered_map<std::string, Tensor>& inputs,
      MemoryPool& pool,
      OnnxStreamState* stream_state = nullptr);
  std::unordered_map<std::string, Tensor> process_frame(
      const AudioFrame& frame,
      const std::unordered_map<std::string, Tensor>& feature_inputs,
      MemoryPool& pool);
  std::unordered_map<std::string, Tensor> process_audio_frame(
      const AudioFrame& frame,
      const std::string& feature_input_name,
      MemoryPool& pool);
  HushDecoderOutputs process_decoders(
      const std::unordered_map<std::string, Tensor>& encoder_outputs,
      const std::unordered_map<std::string, Tensor>& erb_inputs,
      const std::unordered_map<std::string, Tensor>& df_inputs,
      MemoryPool& pool,
      OnnxStreamState* erb_state = nullptr,
      OnnxStreamState* df_state = nullptr) const;
  std::unordered_map<std::string, Tensor> process_audio_frame(
      const AudioFrame& frame,
      const std::string& erb_input_name,
      const std::string& df_input_name,
      MemoryPool& pool);
  AudioFrame process_audio(
      const AudioFrame& frame,
      const std::string& erb_input_name,
      const std::string& df_input_name,
      const std::string& mask_output_name,
      const Backend& backend,
      MemoryPool& pool);
  std::vector<AudioFrame> process_audio_batch(
      const std::vector<AudioFrame>& frames,
      const std::string& erb_input_name,
      const std::string& df_input_name,
      const std::string& mask_output_name,
      const Backend& backend,
      MemoryPool& pool);
  void reset();
  void set_trace_sink(TraceSink* sink);

  std::size_t frame_index() const { return frame_index_; }
  bool has_state(const std::string& input_name) const;
  void validate_frame(const AudioFrame& frame) const;

 private:
  friend class voiceflow::Hush;
  friend struct voiceflow::ComparisonGraph;
#ifdef __APPLE__
  AudioFrame synthesize_planned(const Tensor&);
  AudioFrame render_planned(const HushFeatures&, const Tensor&, const Tensor&, MemoryPool&);
  void advance_history(const AudioFrame& frame);
  std::unique_ptr<HushPlan> plan_;
  std::unique_ptr<HushPlan> parked_plan_;
  bool generic_prepared_ = true;
  bool plan_attempted_ = false;
  void enter_plan();
  void leave_plan();
  std::vector<AudioFrame> run_planned(const std::vector<AudioFrame>& frames, MemoryPool& pool);
#endif
  HushFeatures process_features(const AudioFrame& frame);
  const HushModel& model_;
  OnnxExecutor executor_;
  std::vector<StateBinding> encoder_state_bindings_;
  std::unordered_map<std::string, Tensor> state_;
  HushFrontend frontend_;
  std::vector<float> df_history_;
  std::vector<float> synthesis_history_;
  OnnxStreamState encoder_stream_state_;
  OnnxStreamState erb_stream_state_;
  OnnxStreamState df_stream_state_;
  std::size_t frame_index_ = 0;
  TraceSink* trace_ = nullptr;
  std::size_t audio_frames_ = 0;
  bool trace_batch_enabled_ = true;
  TraceSink* active_trace() const { return trace_batch_enabled_ ? trace_ : nullptr; }
};

}  // namespace runtime
