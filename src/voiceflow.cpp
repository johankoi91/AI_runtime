#include "runtime/voiceflow_stream.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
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

// Only these fields travel with a delayed output. PCM history belongs to the
// processor. A valid count of zero denotes an empty slot, never a real step.
struct Source {
  Key key{};
  Time enqueued{};
  std::size_t valid = 0, depth = 0;
};

struct Input : Source {
  PCM samples{};
  bool finish = false;
};

using Delays = std::array<bool, max_pipeline_nodes>;

PipelinePlan inspect_chain(const Chain& nodes, Delays* delays) {
  if (nodes.empty() || nodes.size() > max_pipeline_nodes)
    throw std::invalid_argument("invalid audio pipeline length");
  PipelinePlan plan{0, nodes.size()};
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (!nodes[i]) throw std::invalid_argument("null processor");
    const auto spec = nodes[i]->spec();
    if (spec.format.channels != 1 || spec.format.sample_rate != 16000 ||
        spec.step != hop || spec.delay_steps > 1)
      throw std::invalid_argument("unsupported audio processor format or delay");
    plan.delay_steps += spec.delay_steps;
    if (delays) (*delays)[i] = spec.delay_steps == 1;
  }
  return plan;
}

std::size_t checked_size(std::size_t n) {
  if (n < 2 || n > 4096) throw std::invalid_argument("invalid audio queue capacity");
  return n;
}
}  // namespace

PipelinePlan compile_plan(const Chain& nodes) {
  return inspect_chain(nodes, nullptr);
}

struct StreamSession::Impl {
  const std::uint64_t id;
  Chain nodes;
  Delays delayed{};
  std::array<Source, max_pipeline_nodes> pending{};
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
       const Backend& gpu, std::string key, std::size_t capacity, std::uint64_t first_sample)
      : id(stream), nodes(std::move(processors)), scheduler(jobs), cpu(host), metal(gpu),
        signature(std::move(key)), input(checked_size(capacity)), output(capacity) {
    next = first_sample;
    inspect_chain(nodes, &delayed);
    for (auto& node : nodes) node->prepare();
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

  // A normal step starts at node 0. A drain starts at the next processor
  // holding real input and feeds its final output through the suffix only.
  Result advance(const Input& block, std::size_t first) {
    Result result;
    result.samples = block.samples;
    result.route = scheduler.submit(id, signature, [&](ComputePath path) {
#ifdef __OBJC__
      @autoreleasepool {
#endif
        result.started = Clock::now();
        const Backend& backend = path == ComputePath::CPU ? cpu : metal;
        pool.reset();
        Source source = block;
        std::size_t i = first;
        if (block.finish) {
          if (!nodes[i]->finish(result.samples, backend, pool))
            throw std::runtime_error("missing delayed tail");
          source = std::exchange(pending[i], Source{});
          ++i;
        }
        for (; i < nodes.size() && source.valid; ++i) {
          nodes[i]->process(result.samples, backend, pool);
          if (delayed[i]) std::swap(source, pending[i]);
        }
        if (source.valid) {
          result.key = source.key;
          result.valid = source.valid;
          result.enqueued = source.enqueued;
          result.depth = source.depth;
          for (float sample : result.samples)
            if (!std::isfinite(sample)) throw std::runtime_error("non-finite output");
          std::fill(result.samples.begin() + result.valid, result.samples.end(), 0);
        }
        result.pool_bytes = pool.used_bytes();
#ifdef __OBJC__
      }
#endif
    }).get();
    return result;
  }

  // Only this worker changes epochs in the model. An old operation can finish,
  // but its state is discarded before processing the next epoch's first block.
  void run() {
    std::uint64_t working_epoch = 0;
    for (;;) {
      std::unique_lock lock(mutex);
      changed.wait(lock, [&] { return stopping || (!failure && input.count); });
      if (stopping) return;
      auto block = input.pop();
      counters.active = true;
      lock.unlock();
      std::exception_ptr error;
      try {
        if (working_epoch != block.key.epoch) {
          for (auto& n : nodes) n->reset();
          pending.fill({});
          working_epoch = block.key.epoch;
        }
        // One flush marker drains a finite chain in upstream-to-downstream
        // order. A short stream may fill a later node only during this loop.
        for (std::size_t first = 0; first < nodes.size(); ++first) {
          if (block.finish && !pending[first].valid) continue;
          auto result = advance(block, first);
          lock.lock();
          if (stopping || block.key.epoch != epoch) break;
          if (result.valid) {
            if (output.count == output.slots.size()) {
              output.pop();
              ++counters.output_full;
            }
            result.ready = Clock::now();
            output.push(result);
          }
          if (!block.finish) break;
          lock.unlock();
        }
      } catch (...) {
        error = std::current_exception();
      }
      if (!lock.owns_lock()) lock.lock();
      counters.active = false;
      counters.workspace_peak = std::max(counters.workspace_peak, pool.peak_bytes());
      if (block.key.epoch != epoch) {
        ++counters.stale;
      } else if (error) {
        failure = error;
        input.clear();
      }
      lock.unlock();
      changed.notify_all();
    }
  }
};

StreamSession::StreamSession(std::uint64_t id, Chain nodes, ComputeScheduler& jobs,
                             const Backend& cpu, const Backend& metal, std::string key,
                             std::size_t capacity, std::uint64_t first_sample)
    : impl_(std::make_unique<Impl>(id, std::move(nodes), jobs, cpu, metal,
                                   std::move(key), capacity, first_sample)) {}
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
