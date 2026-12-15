#include "runtime/voiceflow_rtc.h"
#include "runtime/cpu_backend.h"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace runtime::voiceflow::rtc;
using namespace std::chrono_literals;
void require(bool condition, const char* what) {
  if (!condition) throw std::runtime_error(what);
}
Block filled(std::int16_t x) {
  Block b{};
  b.fill(x);
  return b;
}
Chain gain() {
  Chain chain;
  chain.push_back(std::make_unique<Gain>(.5f));
  return chain;
}
struct Fixture {
  CPUBackend cpu;
  ComputeScheduler scheduler{{{"block",{1,1}}},RoutingPolicy::CPUOnly};
  StreamSession stream;
  CaptureBridge bridge;
  explicit Fixture(Chain nodes, OnLate policy=OnLate::Silence, int size=16)
      :stream(42,std::move(nodes),scheduler,cpu,cpu,"block",size),bridge(stream,42,3,policy) {}
  void closeInput() {
    const auto limit = Clock::now()+1s;
    Push result;
    do {
      result=bridge.finish();
      if (result==Push::Accepted) break;
      require(result==Push::Full || result==Push::Busy,"flush refused");
      std::this_thread::sleep_for(1ms);
    } while (Clock::now()<limit);
    require(result==Push::Accepted && stream.wait(2s),"flush or worker timeout");
  }
};
void alignment() {
  Fixture f(gain());
  auto& b=f.bridge;
  auto block=filled(100);
  require(b.capture(block,Clock::now()).sent==Sent::Stopped && block==Block{},"not started");
  const auto epoch=b.start();
  require(b.delay_samples()==480,"wrong nominal latency");
  const auto release=Clock::now()+2s; // isolate sample order from host jitter
  for (int i=0;i<35;i++) {
    block=filled(static_cast<std::int16_t>(200+i*2));
    const auto r=b.capture(block,release+i*10ms);
    require(!r.needs_reset,"unexpected input discontinuity");
    if (i<3) require(r.sent==Sent::Priming && block==Block{},"priming leaked input");
    else require(r.sent==Sent::Enhanced && block==filled(100+i-3) &&
                 r.source==Key{42,epoch,static_cast<std::uint64_t>(i-3)*hop},"bad output alignment");
    require(f.stream.wait(1s),"gain worker stalled");
  }
  f.closeInput();
  for (int j=32;j<35;j++)
    require(b.drain(block).sent==Sent::Enhanced && block==filled(100+j),"tail misalignment");
  require(b.drain(block).sent==Sent::End && block==Block{},"tail duplication");
  require(b.counters().captured==35 && b.counters().enhanced==35,"wrong output count");
  b.stop();
  block=filled(120);
  require(b.capture(block,Clock::now()).sent==Sent::Stopped && block==Block{},"stop leaked data");
  b.start();
  std::array<std::int16_t,80> wrong{};
  wrong.fill(23);
  auto bad=b.capture(wrong,Clock::now());
  require(bad.sent==Sent::Invalid && bad.needs_reset &&
          std::all_of(wrong.begin(),wrong.end(),[](auto v){return !v;}),"invalid format not rejected");
}

void late(OnLate policy) {
  Fixture f(gain(),policy);
  f.bridge.start();
  Block block=filled(-16001);
  f.bridge.capture(block,Clock::now()-1s);
  f.closeInput(); // output exists but is too late
  for(int i=0;i<2;i++) require(f.bridge.drain(block).sent==Sent::Priming && block==Block{},"short priming");
  auto r=f.bridge.drain(block);
  if(policy==OnLate::Silence) require(r.sent==Sent::Muted && block==Block{},"default privacy fallback");
  else require(r.sent==Sent::Fallback && block==filled(-16001),"wrong aligned raw fallback");
  require(f.bridge.counters().stale==1 && f.bridge.drain(block).sent==Sent::End,"late data replayed");
}

struct Gate final : Processor {
  std::atomic<bool> entered{},released{};
  StreamSpec spec() const override {return {};}
  void process(PCM&,const Backend&,MemoryPool&) override {
    entered.store(true);
    auto limit=Clock::now()+2s;
    while (!released.load() && Clock::now()<limit) std::this_thread::sleep_for(1ms);
  }
  void reset() override {}
};

void resetWhileBusy() {
  auto nodes=gain();
  auto gate=std::make_unique<Gate>();
  Gate* state=gate.get();
  nodes.push_back(std::move(gate));
  Fixture f(std::move(nodes),OnLate::Silence,2);
  const auto epoch=f.bridge.start();
  Block block{};
  for(int i=0;i<6 && !state->entered;i++) {
    block=filled(1200);
    f.bridge.capture(block,Clock::now());
    std::this_thread::sleep_for(5ms);
  }
  require(state->entered,"controlled in-flight operation did not start");
  Receipt r;
  for(int i=0;i<32;i++) {
    block=filled(1200);
    r=f.bridge.capture(block,Clock::now());
  }
  require(r.needs_reset && r.sent==Sent::Muted && block==Block{},"bounded backlog failed");
  const auto next=f.bridge.start();
  require(next>epoch,"epoch was not advanced");
  block=filled(3200);
  auto initial=f.bridge.capture(block,Clock::now()+2s);
  state->released=true;
  require(initial.sent==Sent::Priming && block==Block{},"old state during restart");
  f.closeInput();
  for(int i=0;i<2;i++) require(f.bridge.drain(block).sent==Sent::Priming,"priming count");
  r=f.bridge.drain(block);
  require(r.sent==Sent::Enhanced && r.source==Key{42,next,0} && block==filled(1600),
          "old operation contaminated the next stream");
  require(f.stream.stats().stale>0 && f.bridge.drain(block).sent==Sent::End,"old operation not discarded");
}
} // namespace

int main() {
  try {
    alignment();
    late(OnLate::Silence);
    late(OnLate::AlignedInput);
    resetWhileBusy();
    std::cout<<"{\"ok\":true,\"alignment_and_tail\":true,\"late_mute\":true,\"late_raw\":true,"
                "\"inflight_reset_and_overflow\":true}\n";
    return 0;
  } catch(const std::exception& e) {
    std::cerr<<"voiceflow_rtc_tests: "<<e.what()<<'\n';
    return 1;
  }
}
