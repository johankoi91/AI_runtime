// Usage: voiceflow_tests MODEL WAV_A WAV_B
// Fixed CPU path. The direct Hush reference bypasses the VoiceFlow queues,
// alignment, tail handling and processor chain, but shares the model kernels.
#include "runtime/voiceflow.h"
#include "runtime/cpu_backend.h"

#include <mach/mach.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
using Audio = std::vector<float>;
using Samples = std::span<const float>;
constexpr double tolerance = 5e-5;
constexpr std::size_t clip_length = 96 * hop + 73;
constexpr std::size_t slots = 104;
constexpr char signature[] = "hush-f32-160";

void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}

template <typename... Args>
std::string text(const Args&... values) {
  std::ostringstream stream;
  stream << std::setprecision(6);
  (stream << ... << values);
  return stream.str();
}

std::string quote(const std::string& s) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') out << '\\' << c;
    else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
    else out << c;
  }
  out << '"';
  return out.str();
}

// Pick a contiguous section containing speech, avoiding silent lead-in.
Audio clip(const char* path) {
  auto x = read_wav_mono16(path);
  require(x.size() >= clip_length, text("音频太短，至少需要 ", clip_length, " 个样本，实际 ", x.size()));
  const auto peak = std::max_element(x.begin(), x.end(), [](float a, float b) {
    return std::abs(a) < std::abs(b);
  });
  require(std::abs(*peak) > 1e-4, "测试音频接近静音");
  const auto pos = static_cast<std::size_t>(peak - x.begin());
  const auto start = std::min(pos > clip_length / 2 ? pos - clip_length / 2 : 0, x.size() - clip_length);
  return {x.begin() + start, x.begin() + start + clip_length};
}

double compare(Samples out, Samples ref, float gain = 1) {
  require(out.size() == ref.size(), text("有效样本数为 ", out.size(), "，预期 ", ref.size()));
  double max_error = 0;
  std::size_t at = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double error = std::abs(double(out[i]) - double(ref[i]) * gain);
    require(std::isfinite(error), "输出或参考包含非有限值");
    if (error > max_error) { max_error = error; at = i; }
  }
  require(max_error <= tolerance, text("样本 ", at, " 最大绝对误差 ", max_error, "，超过 ", tolerance));
  return max_error;
}

struct Fixture {
  const HushModel& model;
  CPUBackend cpu;
  ComputeScheduler scheduler{{{signature, {1, 1}}}, RoutingPolicy::CPUOnly};

  explicit Fixture(const HushModel& m) : model(m) {}

  StreamSession session(std::uint64_t id, Chain nodes, std::size_t capacity = slots) {
    return StreamSession(id, std::move(nodes), scheduler, cpu, cpu, signature, capacity);
  }

  Chain chain(std::optional<float> gain = std::nullopt) { return hush_chain(model, cpu, gain); }

  Audio reference(Samples input) {
    HushStreamSession hush(model, cpu);
    MemoryPool pool;
    Audio out;
    const auto count = (input.size() + hop - 1) / hop;
    for (std::size_t i = 0; i <= count; ++i) {
      Audio x(hop, 0);
      if (i < count) std::copy_n(input.begin() + i * hop, std::min(hop, input.size() - i * hop), x.begin());
      auto y = hush.process_audio(AudioFrame::mono_16k(std::move(x)), "feat_erb", "feat_spec", "m", cpu, pool);
      require(y.sample_count() == hop, "逐帧参考输出长度错误");
      if (i) out.insert(out.end(), y.samples().begin(), y.samples().end());
      pool.reset();
    }
    out.resize(input.size());
    return out;
  }
};

Push offer(StreamSession& s, std::uint64_t pos, Samples samples) {
  const auto deadline = Clock::now() + 2s;
  do {
    const auto status = s.submit({pos, samples});
    if (status != Push::Busy) return status;
    std::this_thread::yield();
  } while (Clock::now() < deadline);
  throw std::runtime_error("提交锁竞争持续超过 2 秒");
}

void send(StreamSession& s, std::uint64_t pos, Samples samples) {
  const auto status = offer(s, pos, samples);
  require(status == Push::Accepted, text("样本 ", pos, " 提交失败，状态 ", int(status)));
}

void wait_idle(StreamSession& s) {
  require(s.wait(10s), "10 秒内未排空输入");
  const auto stats = s.stats();
  require(!stats.active && !stats.queued, "排空后仍有在途任务");
}

// poll() uses try_lock: even an idle worker may briefly own the mutex as it
// goes back to sleep. Retry expected results, without treating Busy as empty.
bool take(StreamSession& s, Result& r) {
  const auto deadline = Clock::now() + 250ms;
  do {
    if (s.poll(r)) return true;
    std::this_thread::yield();
  } while (Clock::now() < deadline);
  return false;
}

Audio drain(StreamSession& s, Key first, std::size_t length) {
  wait_idle(s);
  Audio output;
  output.reserve(length);
  Result r;
  while (output.size() < length && take(s, r)) {
    const Key expected{first.stream, first.epoch, first.sample + output.size()};
    require(r.key == expected, text("输出位置错误，收到 ", r.key.stream, "/", r.key.epoch, "/", r.key.sample,
                                    "，预期 ", expected.stream, "/", expected.epoch, "/", expected.sample));
    require(r.valid == std::min(hop, length - output.size()), text("尾帧有效长度异常 ", r.valid));
    require(r.enqueued <= r.started && r.started <= r.ready, "输出时间顺序异常");
    require(r.route.path == ComputePath::CPU, "固定 CPU 测试出现其他路径");
    require(std::all_of(r.samples.begin() + r.valid, r.samples.end(), [](float x) { return x == 0; }),
            "尾帧补零区残留非零数据");
    output.insert(output.end(), r.samples.begin(), r.samples.begin() + r.valid);
  }
  require(output.size() == length, text("排空得到 ", output.size(), " 个样本，预期 ", length));
  require(!s.poll(r), "收到额外输出帧");
  return output;
}

Audio finish(StreamSession& s, Key first, std::size_t count) {
  require(s.flush() == Push::Accepted, "尾部标记未被接受");
  require(s.flush() == Push::Closed, "重复 flush 未被拒绝");
  auto out = drain(s, first, count);
  const auto stats = s.stats();
  require(!stats.input_full && !stats.output_full, "正常处理期间队列意外溢出");
  return out;
}

Audio single(Fixture& f, Samples x, std::optional<float> gain = std::nullopt) {
  auto s = f.session(1, f.chain(gain));
  for (std::size_t i = 0; i < x.size(); i += hop)
    send(s, i, x.subspan(i, std::min(hop, x.size() - i)));
  return finish(s, {1, 1, 0}, x.size());
}

std::string variable_blocks(Fixture& f, Samples a) {
  const Audio direct = f.reference(a);
  const Audio fixed = single(f, a);
  const auto fixed_error = compare(fixed, direct);
  auto s = f.session(2, f.chain());
  constexpr std::array<std::size_t, 4> pattern{80, 240, 127, 320};
  std::size_t blocks = 0;
  for (std::size_t i = 0; i < a.size();) {
    const auto n = std::min(pattern[blocks++ % pattern.size()], a.size() - i);
    Audio temp(a.begin() + i, a.begin() + i + n);
    send(s, i, temp);
    std::fill(temp.begin(), temp.end(), 0);  // Caller can immediately reuse its buffer.
    i += n;
  }
  const auto variable = finish(s, {2, 1, 0}, a.size());
  require(offer(s, a.size(), a.first(1)) == Push::Closed, "flush 后仍接收输入");
  const auto error = compare(variable, fixed);
  const auto direct_error = compare(variable, direct);
  const auto epoch = s.reset();
  require(finish(s, {2, epoch, 0}, 0).empty(), "空流产生了尾帧");
  return text("固定 160 与循环 80/240/127/320，共 ", blocks, " 个变长块，均输出 ", variable.size(),
              " 样本，尾帧 ", a.size() % hop, " 样本。块长对照最大误差 ", error,
              "，两者对直接逐帧参考最大误差 ", std::max(fixed_error, direct_error), "。");
}

std::string gain_chain(Fixture& f, Samples a) {
  const auto ref = single(f, a);
  const auto unit = single(f, a, 1.f);
  const auto half = single(f, a, 0.5f);
  double peak = 0;
  for (float v : ref) peak = std::max(peak, std::abs(double(v)));
  require(peak > 4 * tolerance, text("输出峰值过低，无法验证衰减，实测 ", peak));
  return text("连续 ", ref.size(), " 样本，旁路峰值 ", peak, "。单位增益最大误差 ", compare(unit, ref),
              "，0.5 倍增益最大误差 ", compare(half, ref, 0.5f), "。");
}

std::string isolated(Fixture& f, Samples a, Samples b) {
  const auto ra = single(f, a), rb = single(f, b);
  require(!std::equal(ra.begin(), ra.end(), rb.begin()), "两段单独输出完全相同，无法检验串流");
  auto sa = f.session(11, f.chain()), sb = f.session(22, f.chain());
  for (std::size_t i = 0; i < a.size(); i += hop) {
    const auto n = std::min(hop, a.size() - i);
    send(sa, i, a.subspan(i, n));
    send(sb, i, b.subspan(i, n));
  }
  const auto ya = finish(sa, {11, 1, 0}, a.size()), yb = finish(sb, {22, 1, 0}, b.size());
  require(sa.stats().stale == 0 && sb.stats().stale == 0, "连续双流出现过期任务");
  return text("A、B 各 ", a.size(), " 个样本，交错送入与单跑最大误差分别为 ",
              compare(ya, ra), " 和 ", compare(yb, rb), "，两路序号连续。");
}

// Install after Hush, so the worker holds an already-computed old-epoch result.
struct Barrier {
  std::promise<void> entered, resume;
  std::atomic<bool> timed_out{false};
  void await() {
    require(entered.get_future().wait_for(5s) == std::future_status::ready, "未到达在途栅栏");
  }
};

class PauseOnce final : public Processor {
 public:
  explicit PauseOnce(Barrier& b) : gate(b) {}
  StreamSpec spec() const override { return {}; }
  void reset() override {}  // The one-shot test barrier spans stream epochs.
  void process(PCM&, const Backend&, MemoryPool&) override {
    if (!armed) return;
    armed = false;
    gate.entered.set_value();
    if (gate.resume.get_future().wait_for(10s) != std::future_status::ready) {
      gate.timed_out = true;
      throw std::runtime_error("在途栅栏等待超时");
    }
  }
 private:
  Barrier& gate;
  bool armed = true;
};

std::string reset_during_flight(Fixture& f, Samples a, Samples b) {
  const auto ref_a = f.reference(a), ref_b = f.reference(b);
  Barrier gate;
  auto chain = f.chain();
  chain.push_back(std::make_unique<PauseOnce>(gate));
  auto sa = f.session(31, std::move(chain)), sb = f.session(32, f.chain());
  constexpr std::size_t cut = 21 * hop + 41;
  send(sb, 0, b.first(cut));
  wait_idle(sb);
  send(sa, 0, b.first(4 * hop + 17));
  gate.await();
  const auto old = sa.stats();
  require(old.active && old.queued == 2, "重置前未同时覆盖在途、排队和残留输入");
  constexpr std::uint64_t start = 17321;
  const auto epoch = sa.reset(start);
  require(epoch == 2 && sa.stats().queued == 0, "重置未清除旧输入或代次错误");
  require(offer(sa, start + hop, a.first(hop)) == Push::OutOfOrder, "错误接受不连续输入");
  send(sa, start, a);
  send(sb, cut, b.subspan(cut));
  gate.resume.set_value();
  const auto ya = finish(sa, {31, epoch, start}, a.size());
  const auto yb = finish(sb, {32, 1, 0}, b.size());
  const auto stale = sa.stats().stale;
  require(!gate.timed_out && stale == 1 && sb.stats().stale == 0, text("旧任务丢弃数异常 ", stale));
  const auto ea = compare(ya, ref_a), eb = compare(yb, ref_b);
  // A separate, explicit discontinuity after an orderly close.
  const std::uint64_t restart = start + a.size() + 11 * hop;
  const auto next = sa.reset(restart);
  require(next == epoch + 1, "断流重启代次未递增");
  send(sa, restart, b);
  const auto restarted = finish(sa, {31, next, restart}, b.size());
  return text("A 在途丢弃 ", stale, " 帧，清除排队 ", old.queued, " 帧，旧代次输出 0 帧。新 A 与连续 B 各 ",
              a.size(), " 样本，最大误差 ", ea, " / ", eb, "。断流跳过 11 帧后重启最大误差 ",
              compare(restarted, ref_b), "。");
}

std::string bounded(Fixture& f, Samples a) {
  const auto ref = f.reference(a.first(5 * hop));
  Barrier gate;
  auto chain = f.chain();
  chain.push_back(std::make_unique<PauseOnce>(gate));
  auto s = f.session(41, std::move(chain), 2);
  send(s, 0, a.first(2 * hop));
  gate.await();
  send(s, 2 * hop, a.subspan(2 * hop, 2 * hop));
  const auto fifth = a.subspan(4 * hop, hop);
  require(offer(s, 4 * hop, fifth) == Push::Full, "输入队列已满却接收整帧");
  require(s.flush() == Push::Full, "输入队列满时意外关闭");
  gate.resume.set_value();
  wait_idle(s);
  send(s, 4 * hop, fifth);  // The rejected call must not advance the sample cursor.
  require(s.flush() == Push::Accepted, "满队列恢复后不能排尾");
  wait_idle(s);
  const auto stats = s.stats();
  require(!gate.timed_out && stats.high_water == 2 && stats.input_full == 1 && stats.output_full == 3,
          text("水位/输入满/输出淘汰异常 ", stats.high_water, "/", stats.input_full, "/", stats.output_full));
  Result r;
  double error = 0;
  for (std::size_t i = 3; i <= 4; ++i) {
    const Key key{41, 1, i * hop};
    require(take(s, r) && r.key == key && r.valid == hop, "输出未按顺序保留最新两帧");
    error = std::max(error, compare(r.samples, Samples(ref).subspan(i * hop, hop)));
    const auto late = r.ready - Clock::duration{1};
    const auto missing = deliver(key, late, &r, nullptr);
    require(missing.outcome == Outcome::Missing && missing.samples == PCM{}, "禁用原声时迟到帧没有静音");
    require(deliver(key, r.ready, &r, nullptr).outcome == Outcome::Enhanced, "准点边界误判");
    const auto expired = deliver({41, 2, key.sample}, r.ready, &r, nullptr);
    require(expired.outcome == Outcome::Missing && expired.samples == PCM{}, "旧代次音频被复用");
    PCM raw;
    raw.fill(0.25f);
    const auto fallback = deliver(key, late, &r, &raw);
    require(fallback.outcome == Outcome::Fallback && fallback.samples == raw, "对齐原声回退不匹配");
  }
  require(!s.poll(r), "溢出后输出超过容量");
  return text("容量 2，峰值 ", stats.high_water, "，输入拒绝 ", stats.input_full, " 次，重试成功。输出淘汰 ",
              stats.output_full, " 帧，保留最后 2 帧，最大误差 ", error, "。禁用原声后迟到与旧代次均静音。");
}

std::uint64_t footprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  require(task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info),
                    &count) == KERN_SUCCESS && count >= TASK_VM_INFO_REV1_COUNT,
          "无法读取进程物理内存");
  return info.phys_footprint;
}

std::string stability(Fixture& f, Samples a) {
  constexpr std::size_t capacity = 8, warm = 12, repeats = 96, n = 5 * hop + 47;
  constexpr std::uint64_t mib = 1024 * 1024, allowance = 32 * mib;
  auto s = f.session(51, f.chain(), capacity);
  const auto reference = f.reference(a.first(n));
  double error = 0;
  std::uint64_t initial = 0, peak = 0, steady = 0, overload = 0, end = 0;
  std::size_t pool = 0;
  const auto begin = Clock::now();
  for (std::size_t i = 0; i < warm + repeats; ++i) {
    const std::uint64_t offset = i * n;
    const auto epoch = s.reset(offset);
    require(epoch == i + 2, "连续重置丢失代次");
    if (i == warm + repeats / 2) {
      // The oversized block must be rejected atomically, with no cursor advance.
      for (int j = 0; j < 32; ++j)
        require(offer(s, offset, a.first((capacity + 1) * hop)) == Push::Full, "超容量块未被拒绝");
      overload = footprint();
      peak = std::max(peak, overload);
    }
    send(s, offset, a.first(n));
    require(s.flush() == Push::Accepted, "资源测试尾部标记失败");
    error = std::max(error, compare(drain(s, {51, epoch, offset}, n), reference));
    const auto stats = s.stats();
    require(stats.high_water <= capacity && !stats.stale && !stats.output_full, "重置后队列异常");
    if (i + 1 == warm) {
      initial = peak = footprint();
      pool = stats.workspace_peak;
      require(pool > 0, "工作区统计为空");
    } else if (i >= warm) {
      end = footprint();
      peak = std::max(peak, end);
      if (i + 1 == warm + repeats / 2) steady = end;
      require(stats.workspace_peak == pool, text("相同输入工作区峰值从 ", pool, " 增至 ", stats.workspace_peak));
    }
  }
  const auto stats = s.stats();
  require(stats.input_full == 32, text("超容量拒绝次数异常 ", stats.input_full));
  require(peak <= initial + allowance, text("预热后进程占用增长 ", double(peak - initial) / mib, " MiB，超过 32 MiB"));
  return text("预热 ", warm, " 轮后再重置 ", repeats, " 轮，逐轮核对 ", n, " 样本，最大误差 ", error,
              "。进程内存（预热/稳态/超容量拒绝/恢复/观测峰值）", double(initial) / mib, "/",
              double(steady) / mib, "/", double(overload) / mib, "/", double(end) / mib, "/", double(peak) / mib,
              " MiB，工作区峰值 ", pool, " B，双向队列 PCM 槽位共 ", 2 * capacity * sizeof(PCM),
              " B，耗时 ", std::chrono::duration<double>(Clock::now() - begin).count(), " 秒。");
}

struct Report {
  std::vector<std::string> rows;
  bool all_passed = true;

  template <class F>
  void add(const char* id, const char* name, F test) {
    bool ok = false;
    std::string detail;
    try {
      detail = test();
      ok = true;
    } catch (const std::exception& e) {
      detail = text("验收失败，", e.what());
    } catch (...) {
      detail = "验收失败，未知异常";
    }
    all_passed &= ok;
    rows.push_back(text("{\"id\":", quote(id), ",\"name\":", quote(name), ",\"ok\":",
                        ok ? "true" : "false", ",\"detail\":", quote(detail), "}"));
  }

  int print() const {
    std::cout << '[';
    for (std::size_t i = 0; i < rows.size(); ++i) std::cout << (i ? "," : "") << rows[i];
    std::cout << "]\n";
    return all_passed ? 0 : 1;
  }
};
}  // namespace

int main(int argc, char** argv) {
  Report report;
  try {
    require(argc == 4, "用法 voiceflow_tests MODEL WAV_A WAV_B");
    const auto model = HushModel::load(argv[1]);
    const auto a = clip(argv[2]), b = clip(argv[3]);
    Fixture f(model);
    report.add("T01", "变块长与尾部排空", [&] { return variable_blocks(f, a); });
    report.add("T02", "Hush 与增益节点组合", [&] { return gain_chain(f, a); });
    report.add("T03", "双会话隔离", [&] { return isolated(f, a, b); });
    report.add("T04", "在途重置与断流重启", [&] { return reset_during_flight(f, a, b); });
    report.add("T06b", "有界队列与禁用原声回退", [&] { return bounded(f, a); });
    report.add("T08", "重复重置与内存稳定性", [&] { return stability(f, a); });
  } catch (const std::exception& e) {
    report.add("setup", "准备模型和音频", [&]() -> std::string { throw std::runtime_error(e.what()); });
  }
  return report.print();
}
