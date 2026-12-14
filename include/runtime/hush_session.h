#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/hush_model.h"
#include "runtime/onnx_executor.h"
#include "runtime/audio.h"
#include "runtime/hush_frontend.h"

namespace runtime {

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
  ~HushStreamSession();

  // Switch between completed calls. The selected backend must remain alive until
  // replaced or the session is destroyed. Audio calls retain their legacy backend
  // argument for compatibility. Only this method changes where operators run.
  void set_backend(const Backend& backend);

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
