#include "runtime/hush_session.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "runtime/detail/hush_dft.h"
#include "runtime/kernels.h"
#include "runtime/hush_plan.h"
#include "runtime/hush_df_metal.h"
#include "runtime/device_scheduler.h"
#include "runtime/detail/hush_dft_accelerate.h"

namespace runtime {

namespace {

#ifdef __APPLE__
void prepare_transforms(const PlannedCPU& cpu) {
  if (cpu.fast_synthesis()) detail::prepare_hush_dft_accelerate();
  if (cpu.vector_dft() && !cpu.fast_analysis()) detail::prepare_hush_dft_simd();
}
#endif

Tensor owned_copy(const Tensor& input) {
  Tensor output = Tensor::empty(input.shape(), input.dtype());
  std::copy_n(input.data<float>(), input.numel(), output.data<float>());
  return output;
}

Tensor apply_deep_filter(const Tensor& spectrum, const Tensor& coefs, std::size_t df_bins,
                         std::size_t df_order, std::vector<float>& history, MemoryPool& pool,
                         TraceSink* sink) {
  TraceSpan trace(sink, "hush.deep_filter", "device=cpu df_bins=" + std::to_string(df_bins));
  if (spectrum.rank() != 3 || spectrum.shape()[2] != 2 || coefs.rank() != 4 ||
      coefs.shape()[0] != 1 || coefs.shape()[2] != df_bins || coefs.shape()[3] != df_order * 2) {
    return Tensor();
  }
  if (history.size() != (df_order - 1) * df_bins * 2) history.assign((df_order - 1) * df_bins * 2, 0.0f);
  Tensor output = pool.allocate_tensor(spectrum.shape());
  std::copy_n(spectrum.data<float>(), spectrum.numel(), output.data<float>());
  const std::size_t frames = spectrum.shape()[0], bins = spectrum.shape()[1];
  const std::size_t coefficient_frames = coefs.shape()[1];
  for (std::size_t frame = 0; frame < frames; ++frame) {
    const std::size_t coefficient_frame = std::min(frame, coefficient_frames - 1);
    for (std::size_t bin = 0; bin < df_bins; ++bin) {
      float real = 0.0f, imag = 0.0f;
      for (std::size_t tap = 0; tap < df_order; ++tap) {
        const bool current = tap + 1 == df_order;
        const float source_real = current ? spectrum.data<float>()[(frame * bins + bin) * 2]
            : history[(tap * df_bins + bin) * 2];
        const float source_imag = current ? spectrum.data<float>()[(frame * bins + bin) * 2 + 1]
            : history[(tap * df_bins + bin) * 2 + 1];
        const std::size_t coefficient_tap = tap;
        const std::size_t offset = ((coefficient_frame * df_bins + bin) * df_order + coefficient_tap) * 2;
        const float coefficient_real = coefs.data<float>()[offset];
        const float coefficient_imag = coefs.data<float>()[offset + 1];
        real += source_real * coefficient_real - source_imag * coefficient_imag;
        imag += source_imag * coefficient_real + source_real * coefficient_imag;
      }
      output.data<float>()[(frame * bins + bin) * 2] = real;
      output.data<float>()[(frame * bins + bin) * 2 + 1] = imag;
    }
    if (df_order > 1) std::copy(history.begin() + df_bins * 2, history.end(), history.begin());
    if (df_order > 1) std::copy_n(spectrum.data<float>() + frame * bins * 2, df_bins * 2,
                                  history.data() + (df_order - 2) * df_bins * 2);
  }
  trace.output(output.nbytes(), "shape=[1,161,2]");
  return output;
}

std::vector<float> synthesize_hush(const Tensor& spectrum, std::size_t fft_size, std::size_t hop_size,
                                   std::vector<float>& history, TraceSink* sink) {
  TraceSpan trace(sink, "hush.synthesis", "device=cpu vorbis_overlap_add");
  const auto* table = detail::hush_dft(fft_size);
  if (history.size() != fft_size - hop_size) history.assign(fft_size - hop_size, 0.0f);
  const std::size_t bins = spectrum.shape()[1];
  std::vector<float> output;
  output.reserve(spectrum.shape()[0] * hop_size);
  for (std::size_t frame = 0; frame < spectrum.shape()[0]; ++frame) {
    std::vector<float> time(fft_size, 0.0f);
    const auto* coefficients = spectrum.data<float>() + frame * bins * 2;
    for (std::size_t sample = 0; sample < fft_size; ++sample) {
      float inverse = 0.0f;
      for (std::size_t bin = 0; bin < fft_size; ++bin) {
        float real = 0.0f, imag = 0.0f;
        if (bin < bins) {
          real = coefficients[bin * 2];
          imag = coefficients[bin * 2 + 1];
        } else {
          const std::size_t mirror = fft_size - bin;
          if (mirror == 0 || mirror >= bins - 1) continue;
          real = coefficients[mirror * 2];
          imag = -coefficients[mirror * 2 + 1];
        }
        const auto t = table ? table->synthesis[sample][bin] : detail::synthesis_twiddle(bin, sample, fft_size);
        inverse += real * t.cosine - imag * t.sine;
      }
      time[sample] = inverse * (table ? table->window[sample] : detail::vorbis_window(sample, fft_size));
    }
    for (std::size_t sample = 0; sample < hop_size; ++sample) output.push_back(time[sample] + history[sample]);
    std::copy(time.begin() + hop_size, time.end(), history.begin());
  }
  trace.output(output.size() * sizeof(float), "samples=" + std::to_string(output.size()));
  return output;
}

Tensor apply_mask(const Tensor& spectrum, const Tensor& mask, const Tensor& projection,
                  MemoryPool& pool, TraceSink* sink) {
  TraceSpan trace(sink, "hush.mask", "device=cpu erb_mask");
  auto output = cpu::apply_erb_mask(spectrum, mask, projection, &pool);
  trace.output(output.nbytes());
  return output;
}

}  // namespace

HushStreamSession::HushStreamSession(
    const HushModel& model,
    const Backend& backend,
    std::vector<StateBinding> encoder_state)
    : model_(model), executor_(backend), encoder_state_bindings_(std::move(encoder_state)),
      frontend_(model.config) {
  model_.config.validate();
#ifdef __APPLE__
  if (encoder_state_bindings_.empty() && dynamic_cast<const PlannedCPU*>(&backend)) {
    plan_attempted_ = true;
    plan_ = HushPlan::compile(model_);
    if (plan_) {
      prepare_transforms(static_cast<const PlannedCPU&>(backend));
      if(static_cast<const PlannedCPU&>(backend).router())plan_->prepare_shared_input();
      generic_prepared_ = false;
      return;  // No per-stream materialization of model weights.
    }
  }
#endif
  executor_.prepare(model_.encoder);
  executor_.prepare(model_.erb_decoder);
  executor_.prepare(model_.df_decoder);
  if (model_.encoder.nodes.empty()) {
    throw std::invalid_argument("Hush encoder graph must contain at least one node");
  }
  for (const StateBinding& binding : encoder_state_bindings_) {
    bool output_found = false;
    for (const OnnxNode& node : model_.encoder.nodes) {
      for (const std::string& output : node.outputs) {
        output_found = output_found || output == binding.output_name;
      }
    }
    if (!output_found) {
      throw std::invalid_argument(
          "Hush encoder state output is not produced by graph: " + binding.output_name);
    }
  }
}

#ifdef __APPLE__
HushStreamSession::HushStreamSession(const HushPlan& prepared, const PlannedCPU& cpu)
    : plan_(prepared.fresh()), generic_prepared_(false), plan_attempted_(true),
      model_(prepared.model()), executor_(cpu), frontend_(model_.config) {
  prepare_transforms(cpu);
  if(cpu.router()) plan_->prepare_shared_input();
}
#endif

HushStreamSession::~HushStreamSession() {
  if (trace_) executor_.backend().set_trace_sink(nullptr);
}

bool HushStreamSession::uses_static_plan() const {
#ifdef __APPLE__
  return plan_ != nullptr;
#else
  return false;
#endif
}

#ifdef __APPLE__
void HushStreamSession::enter_plan() {
  if (plan_ || trace_ || !encoder_state_bindings_.empty() ||
      !dynamic_cast<const PlannedCPU*>(&executor_.backend())) return;
  // Direct encoder-only calls may advance frame_index_ with external state.
  // They cannot establish the full internal history of an audio session.
  if (frame_index_ && encoder_stream_state_.padding.empty()) return;
  if (!plan_attempted_) {
    parked_plan_ = HushPlan::compile(model_);
    plan_attempted_ = true;
  }
  if (!parked_plan_) return;
  prepare_transforms(static_cast<const PlannedCPU&>(executor_.backend()));
  if(static_cast<const PlannedCPU&>(executor_.backend()).router())parked_plan_->prepare_shared_input();
  if (frame_index_)
    parked_plan_->import_state(encoder_stream_state_, erb_stream_state_, df_stream_state_);
  else
    parked_plan_->reset();
  plan_ = std::move(parked_plan_);
}

void HushStreamSession::leave_plan() {
  if (!plan_) return;
  if (!generic_prepared_) {
    executor_.prepare(model_.encoder);
    executor_.prepare(model_.erb_decoder);
    executor_.prepare(model_.df_decoder);
    generic_prepared_ = true;
  }
  plan_->sync_filter(df_history_);
  if (frame_index_) plan_->export_state(encoder_stream_state_,erb_stream_state_,df_stream_state_);
  parked_plan_ = std::move(plan_);
}

std::vector<AudioFrame> HushStreamSession::run_planned(const std::vector<AudioFrame>& frames,
                                                       MemoryPool& pool) {
  for (const auto& frame : frames) validate_frame(frame);
  // The same two graph outputs are consumed before the next hop overwrites
  // them. No batched feature transpose, or temporary output maps, are needed.
  Tensor mask = pool.allocate_tensor({1,32});
  Tensor coefs = pool.allocate_tensor({1,1,64,10});
  std::vector<AudioFrame> result;
  result.reserve(frames.size());
  for (const auto& frame : frames) {
    const auto& host = static_cast<const PlannedCPU&>(executor_.backend());
    const auto f = frontend_.process_planned(frame,host.vector_dft(),host.fast_analysis());
    ++audio_frames_;
    plan_->sync_filter(df_history_);
    plan_->run(f.erb.data<float>(),f.df.data<float>(),mask.data<float>(),coefs.data<float>(),host.router());
    result.push_back(render_planned(f,mask,coefs,pool));
  }
  ++frame_index_;
  return result;
}
#endif

#ifdef __APPLE__
AudioFrame HushStreamSession::render_planned(const HushFeatures& f,const Tensor& mask,
                                               const Tensor& coefs,MemoryPool& pool) {
  auto filtered=apply_deep_filter(f.spectrum,coefs,64,5,df_history_,pool,nullptr);
  const auto masked=apply_mask(f.spectrum,mask,frontend_.erb_projection(),pool,nullptr);
  std::copy(masked.data<float>()+128,masked.data<float>()+masked.numel(),filtered.data<float>()+128);
  return synthesize_planned(filtered);
}
AudioFrame HushStreamSession::synthesize_planned(const Tensor& filtered) {
  if (!static_cast<const PlannedCPU&>(executor_.backend()).vector_dft())
    return AudioFrame::mono_16k(synthesize_hush(filtered,320,160,synthesis_history_,nullptr));
  if (synthesis_history_.size()!=160) synthesis_history_.assign(160,0.f);
  float time[320];
  if (static_cast<const PlannedCPU&>(executor_.backend()).fast_synthesis())
    detail::hush_synthesis_320_fast(filtered.data<float>(),time);
  else detail::hush_synthesis_320(filtered.data<float>(),time);
  for (int j=0;j<160;++j) time[j]+=synthesis_history_[j];
  std::copy_n(time+160,160,synthesis_history_.begin());
  return AudioFrame::mono_16k({time,time+160});
}

bool HushStreamSession::process_synchronized(std::span<const Lane> lanes,HushDFMetal& device,
                                              std::vector<AudioFrame>& output,BatchPolicy policy,HushGPUPlan plan) {
  // The frontend owns stream history too. A rejected batch must be retryable.
  if (device.busy()) throw std::logic_error("Hush DF command in flight");
  if (lanes.empty() || lanes.size()>device.capacity()) throw std::invalid_argument("invalid lane count");
  for(std::size_t i=0;i<lanes.size();++i) {
    const auto& l=lanes[i];
    if (!l.session || !l.session->plan_ || &l.session->model_!=&device.model() || !l.pool || !l.input)
      throw std::invalid_argument("synchronized execution requires matched planned sessions");
    l.session->validate_frame(*l.input);
    for(std::size_t j=0;j<i;++j)
      if (lanes[j].session==l.session) throw std::invalid_argument("duplicate audio session");
  }
  if (policy==BatchPolicy::Automatic && device.healthy() &&
      !device.recommended(lanes.size(),DeviceDeadline::remaining_us())) {
    std::vector<AudioFrame> cpu;
    cpu.reserve(lanes.size());
    for (const auto& l:lanes) {
      auto& s=*l.session;
      cpu.push_back(s.process_audio(*l.input,"feat_erb","feat_spec","m",s.executor_.backend(),*l.pool));
    }
    output.swap(cpu);
    return false;
  }
  const bool all_gru=policy==BatchPolicy::MetalAllGRU;
  if (all_gru && !device.full_enabled())
    throw std::invalid_argument("enable the full GRU path before submitting input");
  struct Buffers { HushFeatures features; Tensor mask,coefs; };
  std::vector<Buffers> data(lanes.size());
  std::vector<HushPlan::Lane> batch(lanes.size());
  std::vector<AudioFrame> result;
  result.reserve(lanes.size());
  for(std::size_t i=0;i<lanes.size();++i) {
    const auto& l=lanes[i];
    auto& s=*l.session;
    auto& b=data[i];
    b.mask=l.pool->allocate_tensor({1,32});
    b.coefs=l.pool->allocate_tensor({1,1,64,10});
    const auto& host=static_cast<const PlannedCPU&>(s.executor_.backend());
    b.features=s.frontend_.process_planned(*l.input,host.vector_dft(),host.fast_analysis());
    batch[i]={s.plan_.get(),b.features.erb.data<float>(),b.features.df.data<float>(),
              b.mask.data<float>(),b.coefs.data<float>(),b.features.spectrum.data<float>(),
              b.features.spectrum.data<float>(),&s.df_history_};
  }
  const bool used=HushPlan::run_synchronized(batch,device,all_gru,plan);
  for(std::size_t i=0;i<lanes.size();++i) {
    auto& s=*lanes[i].session;
    const auto& b=data[i];
    if(used && all_gru && device.residency()>=3)
      result.push_back(s.synthesize_planned(b.features.spectrum));
    else result.push_back(s.render_planned(b.features,b.mask,b.coefs,*lanes[i].pool));
    ++s.frame_index_;
    ++s.audio_frames_;
  }
  output.swap(result);
  return used;
}

void HushStreamSession::advance_history(const AudioFrame& frame) {
  const auto& host=static_cast<const PlannedCPU&>(executor_.backend());
  const auto f = frontend_.process_planned(frame,host.vector_dft(),host.fast_analysis());
  plan_->sync_filter(df_history_);
  plan_->advance_state(f.erb.data<float>(), f.df.data<float>());
  // The DF coefficients are stateless. Its four most recent *input*
  // spectra, including this one, are required by the next full synthesis.
  constexpr std::size_t row = 2 * 64;
  df_history_.resize(4 * row, 0.f);
  std::copy(df_history_.begin() + row, df_history_.end(), df_history_.begin());
  std::copy_n(f.spectrum.data<float>(), row, df_history_.end() - row);
  ++audio_frames_;
}
#endif

void HushStreamSession::advance_expired(const std::vector<AudioFrame>& frames, MemoryPool& pool,
                                        bool fast) {
  if (frames.empty() || frames.size() > 32)
    throw std::invalid_argument("expected 1..32 expired Hush frames");
  for (const auto& frame : frames) validate_frame(frame);
#ifdef __APPLE__
  if (fast && plan_ && frames.size() > 1) {
    for (std::size_t i = 0; i + 1 < frames.size(); ++i) advance_history(frames[i]);
    // A 320/160 synthesis retains exactly the second half of one window.
    // Its first half is already expired, so the old overlap is never exposed.
    run_planned({frames.back()}, pool);
    return;
  }
#else
  (void)fast;
#endif
  process_audio_batch(frames, "feat_erb", "feat_spec", "m", executor_.backend(), pool);
}

void HushStreamSession::set_backend(const Backend& backend) {
  if (&executor_.backend() == &backend) return;
#ifdef __APPLE__
  if (plan_) {
    if (auto* target=dynamic_cast<const PlannedCPU*>(&backend)) {
      // Both planned executors share the same state representation. A policy
      // switch must not instantiate a second generic graph on the audio worker.
      prepare_transforms(*target);
      if(target->router()) plan_->prepare_shared_input();
      executor_.set_backend(backend);
      return;
    }
  }
  leave_plan();
#endif
  if (trace_) executor_.backend().set_trace_sink(nullptr);
  executor_.set_backend(backend);
#ifdef __APPLE__
  enter_plan();
#endif
  if (trace_) backend.set_trace_sink(active_trace());
}

void HushStreamSession::set_trace_sink(TraceSink* sink) {
#ifdef __APPLE__
  if (sink) leave_plan();
#endif
  trace_ = sink;
#ifdef __APPLE__
  if (!sink) enter_plan();
#endif
  executor_.set_trace_sink(sink);
  executor_.backend().set_trace_sink(sink);
  if (trace_) trace_->emit("hush.session", "session_ready",
      "model=hush sr=" + std::to_string(model_.config.sample_rate) +
      " hop=" + std::to_string(model_.config.hop_size) +
      " frontend=cpu synthesis=cpu node_detail_limit=1024");
}

HushFeatures HushStreamSession::process_features(const AudioFrame& frame) {
  TraceSpan trace(active_trace(), "hush.frontend", "device=cpu frame=" + std::to_string(audio_frames_) +
                  " samples=" + std::to_string(frame.sample_count()));
  auto features = frontend_.process(frame);
  trace.output(features.spectrum.nbytes() + features.erb.nbytes() + features.df.nbytes(),
               "spectrum=[1,161,2] erb=[1,32] df=[2,1,64]");
  ++audio_frames_;
  return features;
}

void HushStreamSession::validate_frame(const AudioFrame& frame) const {
  if (frame.format().sample_rate != model_.config.sample_rate ||
      frame.format().channels != 1 || frame.sample_count() != model_.config.hop_size) {
    throw std::invalid_argument("Hush frame does not match model audio configuration");
  }
}

std::unordered_map<std::string, Tensor> HushStreamSession::process_encoder(
    const std::unordered_map<std::string, Tensor>& inputs,
    MemoryPool& pool,
    OnnxStreamState* stream_state) {
#ifdef __APPLE__
  leave_plan();
#endif
  TraceSpan trace(active_trace(), "hush.encoder", "enc.onnx batch=" + std::to_string(frame_index_));
  std::unordered_map<std::string, Tensor> frame_inputs = inputs;
  for (const std::string& input_name : model_.encoder.inputs) {
    bool is_initializer = false;
    for (const WeightTensor& initializer : model_.encoder.initializers) {
      is_initializer = is_initializer || initializer.name == input_name;
    }
    const bool is_state = std::any_of(
        encoder_state_bindings_.begin(), encoder_state_bindings_.end(),
        [&](const StateBinding& binding) { return binding.input_name == input_name; });
    if (!is_initializer && !is_state && frame_inputs.find(input_name) == frame_inputs.end()) {
      throw std::runtime_error("Hush encoder input is missing: " + input_name);
    }
  }
  for (const StateBinding& binding : encoder_state_bindings_) {
    if (frame_inputs.find(binding.input_name) == frame_inputs.end()) {
      const auto state = state_.find(binding.input_name);
      if (state == state_.end()) {
        throw std::runtime_error(
            "Hush encoder state is missing on first frame: " + binding.input_name);
      }
      frame_inputs.emplace(binding.input_name, state->second);
    }
  }

  auto outputs = executor_.run(model_.encoder, frame_inputs, pool, stream_state, "hush.encoder");
  trace.output(pool.used_bytes(), "pool_used_bytes=" + std::to_string(pool.used_bytes()));
  for (const StateBinding& binding : encoder_state_bindings_) {
    const auto output = outputs.find(binding.output_name);
    if (output == outputs.end()) {
      throw std::runtime_error(
          "Hush encoder state output is missing: " + binding.output_name);
    }
    state_[binding.input_name] = owned_copy(output->second);
  }
  ++frame_index_;
  return outputs;
}

std::unordered_map<std::string, Tensor> HushStreamSession::process_frame(
    const AudioFrame& frame,
    const std::unordered_map<std::string, Tensor>& feature_inputs,
    MemoryPool& pool) {
  validate_frame(frame);
  return process_encoder(feature_inputs, pool);
}

std::unordered_map<std::string, Tensor> HushStreamSession::process_audio_frame(
    const AudioFrame& frame,
    const std::string& feature_input_name,
    MemoryPool& pool) {
  validate_frame(frame);
  const HushFeatures features = process_features(frame);
  return process_encoder({{feature_input_name, features.erb}}, pool);
}

HushDecoderOutputs HushStreamSession::process_decoders(
    const std::unordered_map<std::string, Tensor>& encoder_outputs,
    const std::unordered_map<std::string, Tensor>& erb_inputs,
    const std::unordered_map<std::string, Tensor>& df_inputs,
    MemoryPool& pool,
    OnnxStreamState* erb_state,
    OnnxStreamState* df_state) const {
  auto bind_encoder_outputs = [&](const std::unordered_map<std::string, Tensor>& explicit_inputs) {
    std::unordered_map<std::string, Tensor> inputs = encoder_outputs;
    for (const auto& item : explicit_inputs) inputs[item.first] = item.second;
    for (const std::string& input_name : model_.erb_decoder.inputs) {
      if (inputs.find(input_name) == inputs.end()) {
        const auto output = encoder_outputs.find(input_name);
        if (output != encoder_outputs.end()) inputs.emplace(input_name, output->second);
      }
    }
    return inputs;
  };
  HushDecoderOutputs outputs;
  {
    TraceSpan trace(active_trace(), "hush.erb_decoder", "erb_dec.onnx batch=" + std::to_string(frame_index_));
    outputs.erb = executor_.run(model_.erb_decoder, bind_encoder_outputs(erb_inputs), pool, erb_state,
                                "hush.erb_decoder");
    const auto mask = outputs.erb.find("m");
    if (mask != outputs.erb.end()) trace.output(mask->second.nbytes());
  }
  {
    TraceSpan trace(active_trace(), "hush.df_decoder", "df_dec.onnx batch=" + std::to_string(frame_index_));
    outputs.df = executor_.run(model_.df_decoder, bind_encoder_outputs(df_inputs), pool, df_state,
                               "hush.df_decoder");
    const auto coefs = outputs.df.find("coefs");
    if (coefs != outputs.df.end()) trace.output(coefs->second.nbytes());
  }
  return outputs;
}

std::unordered_map<std::string, Tensor> HushStreamSession::process_audio_frame(
    const AudioFrame& frame,
    const std::string& erb_input_name,
    const std::string& df_input_name,
    MemoryPool& pool) {
  validate_frame(frame);
  const HushFeatures features = process_features(frame);
  Tensor erb = features.erb;
  Tensor df = features.df;
  bool spatial_encoder = false;
  for (const OnnxNode& node : model_.encoder.nodes) spatial_encoder = spatial_encoder || node.op_type == "Conv";
  if (spatial_encoder && erb.rank() == 2) erb = cpu::reshape(erb, {1, 1, erb.shape()[0], erb.shape()[1]});
  if (spatial_encoder && df.rank() == 3) df = cpu::reshape(df, {1, df.shape()[0], df.shape()[1], df.shape()[2]});
  return process_encoder({{erb_input_name, erb}, {df_input_name, df}}, pool);
}

AudioFrame HushStreamSession::process_audio(
    const AudioFrame& frame,
    const std::string& erb_input_name,
    const std::string& df_input_name,
    const std::string& mask_output_name,
    const Backend& backend,
    MemoryPool& pool) {
  validate_frame(frame);
  for (const OnnxNode& node : model_.encoder.nodes) {
    if (node.op_type == "Conv") {
      return process_audio_batch({frame}, erb_input_name, df_input_name, mask_output_name, backend, pool).front();
    }
  }
  trace_batch_enabled_ = frame_index_ < 3 || frame_index_ % 100 == 0;
  if (trace_) executor_.backend().set_trace_sink(active_trace());
  TraceSpan trace(active_trace(), "hush.batch", "backend=" + std::string(executor_.backend().name()) +
                  " frames=1 frame_start=" + std::to_string(audio_frames_));
  const HushFeatures features = process_features(frame);
  Tensor erb = features.erb;
  Tensor df = features.df;
  if (erb.rank() == 2) erb = cpu::reshape(erb, {1, 1, erb.shape()[0], erb.shape()[1]});
  if (df.rank() == 3) df = cpu::reshape(df, {1, df.shape()[0], df.shape()[1], df.shape()[2]});
  const auto encoder_outputs = process_encoder(
      {{erb_input_name, erb}, {df_input_name, df}}, pool);
  const auto lsnr_iterator = encoder_outputs.find("lsnr");
  const float lsnr = lsnr_iterator != encoder_outputs.end() && lsnr_iterator->second.numel() > 0
      ? lsnr_iterator->second.data<float>()[0] : 0.0f;
  if (lsnr > 35.0f) {
    const auto audio = synthesize_hush(features.spectrum, model_.config.fft_size,
                                       model_.config.hop_size, synthesis_history_, active_trace());
    return AudioFrame(AudioFormat{model_.config.sample_rate, 1}, audio);
  }
  const auto decoder_outputs = process_decoders(encoder_outputs, {}, {}, pool);
  const auto mask_iterator = decoder_outputs.erb.find(mask_output_name);
  if (mask_iterator == decoder_outputs.erb.end()) {
    throw std::runtime_error("Hush ERB decoder mask output is missing: " + mask_output_name);
  }
  Tensor mask = mask_iterator->second;
  if (lsnr < -15.0f) mask.fill(0.0f);
  if (mask.rank() == 4) {
    const std::size_t bands = mask.shape()[3];
    const std::size_t time = mask.shape()[2] - 1;
    std::vector<float> values(bands);
    std::copy_n(mask.data<float>() + time * bands, bands, values.data());
    mask = Tensor::from_vector({1, bands}, values);
  }
  const Tensor masked = apply_mask(features.spectrum, mask, frontend_.erb_projection(), pool, active_trace());
  Tensor enhanced_spectrum = masked;
  const auto coefficient_iterator = decoder_outputs.df.find("coefs");
  if (coefficient_iterator != decoder_outputs.df.end()) {
    Tensor coefficients = coefficient_iterator->second;
    if (coefficients.rank() == 4 && coefficients.shape()[1] > 1) {
      const std::size_t time = coefficients.shape()[1] - 1;
      const std::size_t size = coefficients.shape()[2] * coefficients.shape()[3];
      std::vector<float> last(size);
      std::copy_n(coefficients.data<float>() + time * size, size, last.data());
      coefficients = Tensor::from_vector({1, 1, coefficients.shape()[2], coefficients.shape()[3]}, last);
    }
    const Tensor deep_filtered = apply_deep_filter(features.spectrum, coefficients,
                                                    model_.config.df_bins, model_.config.df_order,
                                                    df_history_, pool, active_trace());
    if (deep_filtered.numel() != 0) {
      enhanced_spectrum = deep_filtered;
      const std::size_t low_bins = std::min(model_.config.df_bins, masked.shape()[1]);
      for (std::size_t index = low_bins; index < masked.shape()[1]; ++index) {
        std::copy_n(masked.data<float>() + index * 2, 2,
                    enhanced_spectrum.data<float>() + index * 2);
      }
    }
  }
  const std::vector<float> audio = synthesize_hush(enhanced_spectrum, model_.config.fft_size,
                                                   model_.config.hop_size, synthesis_history_, active_trace());
  trace.output(audio.size() * sizeof(float));
  return AudioFrame(AudioFormat{model_.config.sample_rate, 1},
                    audio);
}

std::vector<AudioFrame> HushStreamSession::process_audio_batch(
    const std::vector<AudioFrame>& frames,
    const std::string& erb_input_name,
    const std::string& df_input_name,
    const std::string& mask_output_name,
    const Backend& /*backend*/,
    MemoryPool& pool) {
#ifdef __APPLE__
  if (plan_) {
    if (frames.empty() || frames.size()>32)
      throw std::invalid_argument("Hush batch must contain 1..32 frames");
    if (erb_input_name=="feat_erb" && df_input_name=="feat_spec" && mask_output_name=="m")
      return run_planned(frames,pool);
    leave_plan();
  }
#endif
  trace_batch_enabled_ = frame_index_ < 3 || frame_index_ % (frames.size() > 1 ? 4 : 100) == 0;
  if (trace_) executor_.backend().set_trace_sink(active_trace());
  TraceSpan trace(active_trace(), "hush.batch", "backend=" + std::string(executor_.backend().name()) +
                  " frames=" + std::to_string(frames.size()) +
                  " frame_start=" + std::to_string(audio_frames_));
  if (frames.empty() || frames.size() > 32) throw std::invalid_argument("Hush batch must contain 1..32 frames");
  const std::size_t time_steps = frames.size();
  const std::size_t erb_bands = model_.config.erb_bands;
  const std::size_t df_bins = model_.config.df_bins;
  std::vector<float> erb_values(time_steps * erb_bands, 0.0f);
  std::vector<float> df_values(2 * time_steps * df_bins, 0.0f);
  std::vector<Tensor> spectra;
  spectra.reserve(time_steps);
  for (std::size_t time = 0; time < frames.size(); ++time) {
    validate_frame(frames[time]);
    const HushFeatures features = process_features(frames[time]);
    spectra.push_back(features.spectrum);
    std::copy_n(features.erb.data<float>(), erb_bands, erb_values.data() + time * erb_bands);
    for (std::size_t bin = 0; bin < df_bins; ++bin) {
      df_values[(time * df_bins) + bin] = features.df.data<float>()[bin];
      df_values[time * df_bins + time_steps * df_bins + bin] = features.df.data<float>()[df_bins + bin];
    }
  }
  Tensor erb = Tensor::from_vector({1, 1, time_steps, erb_bands}, erb_values);
  Tensor df = Tensor::from_vector({1, 2, time_steps, df_bins}, df_values);
  const auto encoder_outputs = process_encoder({{erb_input_name, erb}, {df_input_name, df}}, pool, &encoder_stream_state_);
  const auto decoder_outputs = process_decoders(encoder_outputs, {}, {}, pool, &erb_stream_state_, &df_stream_state_);
  auto mask_iterator = decoder_outputs.erb.find(mask_output_name);
  if (mask_iterator == decoder_outputs.erb.end()) throw std::runtime_error("Hush ERB decoder mask output is missing: " + mask_output_name);
  const Tensor& mask_sequence = mask_iterator->second;
  const auto coefficient_iterator = decoder_outputs.df.find("coefs");
  std::vector<AudioFrame> outputs;
  outputs.reserve(frames.size());
  for (std::size_t time = 0; time < frames.size(); ++time) {
    const std::size_t bands = mask_sequence.shape().back();
    std::vector<float> mask_values(bands);
    const std::size_t mask_time = mask_sequence.rank() == 4 ? std::min(time, mask_sequence.shape()[2] - 1) : 0;
    std::copy_n(mask_sequence.data<float>() + mask_time * bands, bands, mask_values.data());
    const Tensor mask = Tensor::from_vector({1, bands}, mask_values);
    const Tensor masked = apply_mask(spectra[time], mask, frontend_.erb_projection(), pool, active_trace());
    Tensor enhanced_spectrum = masked;
    if (coefficient_iterator != decoder_outputs.df.end()) {
      const Tensor& sequence = coefficient_iterator->second;
      const std::size_t coefficient_size = sequence.shape()[2] * sequence.shape()[3];
      std::vector<float> coefficient_values(coefficient_size);
      std::copy_n(sequence.data<float>() + time * coefficient_size, coefficient_size, coefficient_values.data());
      const Tensor coefficients = Tensor::from_vector({1, 1, sequence.shape()[2], sequence.shape()[3]}, coefficient_values);
      const Tensor deep_filtered = apply_deep_filter(spectra[time], coefficients, model_.config.df_bins,
                                                      model_.config.df_order, df_history_, pool, active_trace());
      if (deep_filtered.numel() != 0) {
        enhanced_spectrum = deep_filtered;
        const std::size_t low_bins = std::min(model_.config.df_bins, masked.shape()[1]);
        for (std::size_t bin = low_bins; bin < masked.shape()[1]; ++bin) {
          std::copy_n(masked.data<float>() + bin * 2, 2, enhanced_spectrum.data<float>() + bin * 2);
        }
      }
    }
    outputs.emplace_back(AudioFormat{model_.config.sample_rate, 1},
                         synthesize_hush(enhanced_spectrum, model_.config.fft_size,
                                         model_.config.hop_size, synthesis_history_, active_trace()));
  }
  if (active_trace()) active_trace()->emit("hush.state", "state_retained",
      "frames=" + std::to_string(audio_frames_) +
      " recurrent=" + std::to_string(encoder_stream_state_.recurrent.size() +
                                    erb_stream_state_.recurrent.size() + df_stream_state_.recurrent.size()) +
      " padding=" + std::to_string(encoder_stream_state_.padding.size() +
                                  erb_stream_state_.padding.size() + df_stream_state_.padding.size()) +
      " pool_used_bytes=" + std::to_string(pool.used_bytes()),
      (df_history_.size() + synthesis_history_.size()) * sizeof(float));
  trace.output(outputs.size() * model_.config.hop_size * sizeof(float));
  return outputs;
}

void HushStreamSession::reset() {
#ifdef __APPLE__
  if (plan_) plan_->reset();
#endif
  state_.clear();
  frontend_.reset();
  df_history_.clear();
  synthesis_history_.clear();
  encoder_stream_state_ = {};
  erb_stream_state_ = {};
  df_stream_state_ = {};
  frame_index_ = 0;
  audio_frames_ = 0;
  trace_batch_enabled_ = true;
#ifdef __APPLE__
  enter_plan();
#endif
  if (trace_) trace_->emit("hush.session", "session_reset", "new_stream");
}

bool HushStreamSession::has_state(const std::string& input_name) const {
  return state_.find(input_name) != state_.end();
}

}  // namespace runtime
