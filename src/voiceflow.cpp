#include "runtime/voiceflow.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace runtime::voiceflow {

Gain::Gain(float value) : multiplier_(value) {
  if (!std::isfinite(value)) throw std::invalid_argument("non-finite gain");
}

void Gain::process(PCM& samples, const Backend&, MemoryPool&) {
  for (float& v : samples) v *= multiplier_;
}

void SpeechGuard::apply(const PCM& dry, PCM& wet) {
  double power = 0, residual = 0;
  for (std::size_t i = 0; i < hop; ++i) {
    power += double(dry[i]) * dry[i];
    const double diff = double(wet[i]) - dry[i];
    residual += diff * diff;
  }
  // A slowly decaying speech level sets the scale for quieter intervals.
  // Bound the RMS change made to strong speech. Quiet gaps allow a larger
  // suppression. No clean reference or future frame is used by the limiter.
  const float rms = std::sqrt(power / hop);
  peak_ = std::max(peak_ * .995f, rms);
  const float ratio = rms / std::max(peak_, 1e-6f);
  const float quiet = std::clamp((.16f - ratio)/.10f, 0.f, 1.f);
  const float limit = .035f + .80f * quiet;
  const float change = std::sqrt(residual / (power + 1e-14));
  const float target = std::min(.90f, limit / std::max(change, 1e-6f));
  // Cap the change immediately on speech onset, then release gradually.
  const float end = target < mix_ ? target : mix_ + .45f * (target - mix_);
  const float start = std::min(mix_, target);
  for (std::size_t i = 0; i < hop; ++i) {
    const float blend = start + (end - start) * (i + 1) / hop;
    wet[i] = dry[i] + blend * (wet[i] - dry[i]);
  }
  mix_ = end;
}

Hush::Hush(const HushModel& model, const Backend& initial, bool protect,
           std::function<void(const PCM&)> observe_model)
    : session_(model, initial), protect_(protect), observe_model_(std::move(observe_model)) {
  if (model.config.hop_size != hop || model.config.fft_size != 2 * hop ||
      model.config.sample_rate != 16000)
    throw std::invalid_argument("VoiceFlow requires 16kHz 320/160 Hush");
}

void Hush::process(PCM& samples, const Backend& backend, MemoryPool& pool) {
  const PCM current = samples;
  session_.set_backend(backend);
  const auto result = session_.process_audio(
      AudioFrame::mono_16k({samples.begin(), samples.end()}), "feat_erb", "feat_spec",
      "m", backend, pool);
  if (result.sample_count() != hop) throw std::runtime_error("invalid Hush output size");
  std::copy_n(result.samples().begin(), hop, samples.begin());
  if (pending_ && observe_model_) observe_model_(samples);
  if (pending_ && protect_) guard_.apply(previous_, samples);
  previous_ = current;
  pending_ = true;
}

bool Hush::finish(PCM& samples, const Backend& backend, MemoryPool& pool) {
  if (!pending_) return false;
  samples.fill(0);
  process(samples, backend, pool);
  pending_ = false;
  return true;
}

void Hush::reset() {
  session_.reset();
  guard_.reset();
  previous_.fill(0);
  pending_ = false;
}

Chain hush_chain(const HushModel& model, const Backend& initial, std::optional<float> gain) {
  Chain nodes;
  nodes.emplace_back(std::make_unique<Hush>(model, initial));
  if (gain) nodes.emplace_back(std::make_unique<Gain>(*gain));
  return nodes;
}

namespace {
template <class T>
struct Ring {
  explicit Ring(std::size_t size) : slots(size) {}
  std::vector<T> slots;
  std::size_t head = 0, count = 0;
  void push(const T& item) {
    slots[(head + count) % slots.size()] = item;
    ++count;
  }
  T pop() {
    auto result = slots[head];
    head = (head + 1) % slots.size();
    --count;
    return result;
  }
  void clear() { head = count = 0; }
};

struct Input {
  Key key{};
  Time enqueued{};
  std::size_t valid = 0, depth = 0;
  PCM samples{};
  bool finish = false;
};

std::size_t checked_size(std::size_t n) {
  if (n < 2 || n > 4096) throw std::invalid_argument("invalid audio queue capacity");
  return n;
}
}  // namespace

struct StreamSession::Impl {
  const std::uint64_t id;
  Chain nodes;
  ComputeScheduler& scheduler;
  const Backend& cpu;
  const Backend& metal;
  const std::string signature;
  mutable std::mutex mutex;
  std::condition_variable changed;
  Ring<Input> input;
  Ring<Result> output;
  Statistics counters;
  std::uint64_t epoch = 1, next = 0;
  Input partial;
  bool stopping = false, closed = false;
  std::exception_ptr failure;
  MemoryPool pool;
  std::thread worker;

  Impl(std::uint64_t stream, Chain processors, ComputeScheduler& jobs, const Backend& host,
       const Backend& gpu, std::string key, std::size_t capacity)
      : id(stream), nodes(std::move(processors)), scheduler(jobs), cpu(host), metal(gpu),
        signature(std::move(key)), input(checked_size(capacity)), output(capacity) {
    if (nodes.empty()) throw std::invalid_argument("empty audio pipeline");
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      if (!nodes[i]) throw std::invalid_argument("null processor");
      const auto spec = nodes[i]->spec();
      if (spec.format.channels != 1 || spec.format.sample_rate != 16000 || spec.step != hop ||
          spec.delay_steps > (i == 0 ? 1u : 0u))
        throw std::invalid_argument("unsupported audio processor format or delay");
      nodes[i]->prepare();
    }
    worker = std::thread([this] { run(); });
  }

  ~Impl() {
    {
      std::lock_guard lock(mutex);
      stopping = true;
      input.clear();
    }
    changed.notify_all();
    worker.join();
  }

  void enqueue(Input& block) {
    block.enqueued = Clock::now();
    block.depth = input.count + 1;
    input.push(block);
    counters.high_water = std::max(counters.high_water, input.count);
    block = {};
  }

  // Only this worker changes epochs in the model. An old operation can finish,
  // but its state is discarded before processing the next epoch's first block.
  void run() {
    std::uint64_t working_epoch = 0;
    std::optional<Input> delayed;
    const bool delay = nodes.front()->spec().delay_steps == 1;
    for (;;) {
      std::unique_lock lock(mutex);
      changed.wait(lock, [&] { return stopping || (!failure && input.count); });
      if (stopping) return;
      auto block = input.pop();
      counters.active = true;
      lock.unlock();
      Result result;
      bool produced = false;
      std::exception_ptr error;
      try {
        if (working_epoch != block.key.epoch) {
          for (auto& n : nodes) n->reset();
          delayed.reset();
          working_epoch = block.key.epoch;
        }
        const Input* source = delay ? (delayed ? &*delayed : nullptr) :
                                      (block.finish ? nullptr : &block);
        if (source) {
          result.key = source->key;
          result.valid = source->valid;
          result.enqueued = source->enqueued;
          result.depth = source->depth;
          produced = true;
        }
        if (!block.finish || produced) {
          result.samples = block.samples;
          result.route = scheduler.submit(id, signature, [&](ComputePath path) {
#ifdef __OBJC__
            @autoreleasepool {
#endif
              result.started = Clock::now();
              const Backend& backend = path == ComputePath::CPU ? cpu : metal;
              pool.reset();
              if (block.finish) {
                if (!nodes.front()->finish(result.samples, backend, pool))
                  throw std::runtime_error("missing delayed tail");
              } else {
                nodes.front()->process(result.samples, backend, pool);
              }
              if (produced) {
                for (std::size_t i = 1; i < nodes.size(); ++i)
                  nodes[i]->process(result.samples, backend, pool);
                for (float sample : result.samples)
                  if (!std::isfinite(sample)) throw std::runtime_error("non-finite output");
                std::fill(result.samples.begin() + result.valid, result.samples.end(), 0);
              }
              result.pool_bytes = pool.used_bytes();
#ifdef __OBJC__
            }
#endif
          }).get();
        }
        if (delay && !block.finish) delayed = block;
        else delayed.reset();
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      counters.active = false;
      counters.workspace_peak = std::max(counters.workspace_peak, pool.peak_bytes());
      if (block.key.epoch != epoch) {
        ++counters.stale;
      } else if (error) {
        failure = error;
        input.clear();
      } else if (produced) {
        if (output.count == output.slots.size()) {
          output.pop();
          ++counters.output_full;
        }
        result.ready = Clock::now();
        output.push(result);
      }
      lock.unlock();
      changed.notify_all();
    }
  }
};

StreamSession::StreamSession(std::uint64_t id, Chain nodes, ComputeScheduler& jobs,
                             const Backend& cpu, const Backend& metal, std::string key,
                             std::size_t capacity)
    : impl_(std::make_unique<Impl>(id, std::move(nodes), jobs, cpu, metal,
                                   std::move(key), capacity)) {}
StreamSession::~StreamSession() = default;

Push StreamSession::submit(AudioBlock block) {
  auto& s = *impl_;
  if (block.format.channels != 1 || block.format.sample_rate != 16000)
    throw std::invalid_argument("expected 16kHz mono float PCM");
  std::unique_lock lock(s.mutex, std::try_to_lock);
  if (!lock) return Push::Busy;
  if (s.closed || s.failure) return Push::Closed;
  if (block.start_sample != s.next ||
      block.samples.size() > std::numeric_limits<std::uint64_t>::max() - s.next)
    return Push::OutOfOrder;
  const auto available = (s.input.slots.size() - s.input.count) * hop + hop - 1 - s.partial.valid;
  if (block.samples.size() > available) {
    ++s.counters.input_full;
    return Push::Full;
  }
  while (!block.samples.empty()) {
    if (!s.partial.valid) s.partial.key = {s.id, s.epoch, s.next};
    const auto count = std::min(hop - s.partial.valid, block.samples.size());
    std::copy_n(block.samples.begin(), count, s.partial.samples.begin() + s.partial.valid);
    s.partial.valid += count;
    s.next += count;
    block.samples = block.samples.subspan(count);
    if (s.partial.valid == hop) s.enqueue(s.partial);
  }
  lock.unlock();
  s.changed.notify_one();
  return Push::Accepted;
}

Push StreamSession::flush() {
  auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  if (s.closed || s.failure) return Push::Closed;
  if (s.input.count + (s.partial.valid ? 2 : 1) > s.input.slots.size()) return Push::Full;
  if (s.partial.valid) s.enqueue(s.partial);
  Input last;
  last.key = {s.id, s.epoch, s.next};
  last.finish = true;
  s.enqueue(last);
  s.closed = true;
  s.changed.notify_all();
  return Push::Accepted;
}

bool StreamSession::poll(Result& result) {
  std::unique_lock lock(impl_->mutex, std::try_to_lock);
  if (!lock || !impl_->output.count) return false;
  result = impl_->output.pop();
  return true;
}

std::uint64_t StreamSession::reset(std::uint64_t next_sample) {
  auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  ++s.epoch;
  s.next = next_sample;
  s.partial = {};
  s.input.clear();
  s.output.clear();
  s.closed = false;
  s.failure = nullptr;
  s.changed.notify_all();
  return s.epoch;
}

bool StreamSession::wait(std::chrono::milliseconds timeout) {
  auto& s = *impl_;
  std::unique_lock lock(s.mutex);
  const bool done = s.changed.wait_for(lock, timeout, [&] {
    return s.failure || (!s.counters.active && !s.input.count);
  });
  if (s.failure) std::rethrow_exception(s.failure);
  return done;
}

Statistics StreamSession::stats() const {
  std::lock_guard lock(impl_->mutex);
  Statistics snapshot = impl_->counters;
  snapshot.queued = impl_->input.count;
  return snapshot;
}

Delivery deliver(Key expected, Time deadline, const Result* output, const PCM* raw) {
  if (output && output->key == expected && output->ready <= deadline)
    return {Outcome::Enhanced, output->samples};
  if (raw) return {Outcome::Fallback, *raw};
  return {};
}
}  // namespace runtime::voiceflow
