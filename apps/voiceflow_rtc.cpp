// A paced local RTP/L16 integration fixture. Never binds a non-loopback address.
#include "runtime/voiceflow_rtc.h"
#include "runtime/cpu_backend.h"
#if defined(VOICEFLOW_AGORA_OBSERVER)
#include "runtime/voiceflow_rtc_agora.h"
#endif

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace runtime::voiceflow::rtc;
using namespace std::chrono_literals;
constexpr int frames = 320, delay = 3, ticks = frames + delay, stall_at = 105;
constexpr auto period = 10ms;
constexpr auto buffer = 60ms;
constexpr std::uint16_t seq0 = 65520;
constexpr std::uint32_t time0 = 0xfffff000u, ssrc = 0x56464c57u;
constexpr std::uint8_t pt = 96;
using Packet = std::array<std::uint8_t, 12 + hop * 2>;
using Blocks = std::vector<Block>;

void check(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
double elapsed(Time a, Time b) {
  return std::chrono::duration<double, std::milli>(b-a).count();
}
std::int16_t encode(float x) {
  return static_cast<std::int16_t>(std::lround(std::clamp(x,-1.f,32767.f/32768.f)*32768.f));
}
struct Endpoint {
  int fd;
  sockaddr_in address{};
  Endpoint() : fd(::socket(AF_INET, SOCK_DGRAM, 0)) {
    check(fd>=0,"UDP socket creation failed");
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(address);
    if (::bind(fd,reinterpret_cast<sockaddr*>(&address),length) ||
        ::getsockname(fd,reinterpret_cast<sockaddr*>(&address),&length) ||
        address.sin_addr.s_addr != htonl(INADDR_LOOPBACK)) {
      ::close(fd);
      throw std::runtime_error("bind 127.0.0.1 failed");
    }
  }
  Endpoint(const Endpoint&) = delete;
  ~Endpoint() { ::close(fd); }
  void pairWith(const Endpoint& other) const {
    check(!::connect(fd,reinterpret_cast<const sockaddr*>(&other.address),sizeof(other.address)),
          "UDP peer setup failed");
  }
};

void word(Packet& p, std::size_t at, std::uint16_t v) {
  p[at] = static_cast<std::uint8_t>(v >> 8);
  p[at+1] = static_cast<std::uint8_t>(v);
}
std::uint16_t word(const Packet& p, std::size_t at) {
  return static_cast<std::uint16_t>((std::uint16_t(p[at]) << 8) | p[at+1]);
}
void dword(Packet& p, std::size_t at, std::uint32_t v) {
  word(p,at,v>>16);
  word(p,at+2,v&0xffffu);
}
std::uint32_t dword(const Packet& p, std::size_t at) {
  return (std::uint32_t(word(p,at))<<16) | word(p,at+2);
}
Packet packet(int tick, const Block& input) {
  Packet p{};
  p[0] = 0x80;
  p[1] = pt | (tick==0 ? 0x80 : 0);
  word(p,2,static_cast<std::uint16_t>(seq0+tick));
  dword(p,4,time0 + static_cast<std::uint32_t>(tick*hop));
  dword(p,8,ssrc);
  for (std::size_t i=0;i<hop;i++) word(p,12+2*i,static_cast<std::uint16_t>(input[i]));
  return p;
}
struct Rx {
  Blocks pcm = Blocks(ticks);
  std::vector<Time> arrival = std::vector<Time>(ticks);
  std::vector<Time> consumed = std::vector<Time>(ticks);
  int received = 0, gaps = 0;
};

// A separate wall-clock consumer. It discovers loss from the wire, without
// being told the injected omissions. Lost samples are zero-filled in place.
Rx receive(int fd, Time base) {
  Rx out;
  int previous = -1;
  for (int play=0; play<ticks; ++play) {
    const auto deadline=base+play*period+buffer;
    for (;;) {
      auto now=Clock::now();
      if (now>=deadline) break;
      pollfd pfd{fd,POLLIN,0};
      const int remaining = static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(deadline-now).count());
      const int ready=::poll(&pfd,1,remaining);
      if (ready<0 && errno==EINTR) continue;
      check(ready>=0,"RTP receive poll failed");
      if (!ready) continue;
      check((pfd.revents & POLLIN)!=0,"RTP socket error");
      Packet p{};
      const auto n=::recv(fd,p.data(),p.size(),MSG_DONTWAIT);
      if (n<0 && (errno==EWOULDBLOCK || errno==EINTR)) continue;
      auto arrived=Clock::now();
      check(n==static_cast<ssize_t>(p.size()) && p[0]==0x80 && (p[1]&127)==pt &&
            dword(p,8)==ssrc,"bad RTP header, SSRC, payload type or packet length");
      const int offset = static_cast<std::uint16_t>(word(p,2)-seq0);
      check(offset>=play && offset>previous && offset<ticks,"duplicate, late or reordered RTP packet");
      check((p[1]>>7)==(offset==0) && dword(p,4)==time0+static_cast<std::uint32_t>(offset*hop),
            "RTP marker or timestamp mismatch");
      check(arrived<=base+offset*period+buffer,"packet missed the receive playout deadline");
      out.gaps+=offset-previous-1;
      previous=offset;
      out.arrival[offset]=arrived;
      for (std::size_t j=0;j<hop;j++) out.pcm[offset][j]=std::bit_cast<std::int16_t>(word(p,12+2*j));
      ++out.received;
    }
    out.consumed[play]=Clock::now();
  }
  out.gaps+=ticks-previous-1;
  return out;
}

struct Stall : Processor {
  int output=0;
  StreamSpec spec() const override { return {}; }
  void process(PCM&, const Backend&, MemoryPool&) override {
    if (output++==stall_at) std::this_thread::sleep_for(80ms);
  }
  void reset() override { output=0; }
};
bool drop(int i) { return i==48 || i==240; }
Blocks reference(const HushModel& model, const CPUBackend& cpu, const Blocks& input) {
  HushStreamSession session(model,cpu);
  MemoryPool pool;
  Blocks result(input.size());
  SpeechGuard guard;
  for (std::size_t i=0;i<=input.size();i++) {
    std::vector<float> block(hop,0.f);
    if (i<input.size()) for (std::size_t j=0;j<hop;j++) block[j]=input[i][j]/32768.f;
    pool.reset();
    const auto out=session.process_audio(AudioFrame::mono_16k(std::move(block)),"feat_erb","feat_spec","m",cpu,pool);
    check(out.sample_count()==hop,"bad independent Hush output");
    if(i) {
      PCM raw{}, wet{};
      for(std::size_t j=0;j<hop;j++) raw[j]=input[i-1][j]/32768.f;
      std::copy_n(out.samples().begin(),hop,wet.begin());
      guard.apply(raw,wet);
      std::transform(wet.begin(),wet.end(),result[i-1].begin(),encode);
    }
  }
  return result;
}
void save(const std::filesystem::path& path, const Blocks& blocks, int begin) {
  std::vector<float> values;
  for (std::size_t i=begin;i<blocks.size();i++)
    for (auto x:blocks[i]) values.push_back(x/32768.f);
  write_wav_mono16(path.string(),values);
}
struct Tx {
  Time sent;
  double callback_ms;
  Receipt receipt;
};
const char* label(Sent s) {
  switch (s) {
    case Sent::Priming: return "priming";
    case Sent::Enhanced: return "enhanced";
    case Sent::Fallback: return "fallback";
    default: return "invalid";
  }
}

int run(const char* bundle,const char* a,const char* b,const char* directory) {
  char device[128]{};
  std::size_t len=sizeof(device);
  check(!sysctlbyname("machdep.cpu.brand_string",device,&len,nullptr,0) &&
        std::string(device)=="Apple M5 Pro","run the RTC fixture on the designated M5 Pro");
  const auto speech=read_wav_mono16(a), background=read_wav_mono16(b);
  check(speech.size()>=frames*hop && background.size()>=frames*hop,"need two 3.2 s synthetic clips");
  Blocks input(frames);
  for (int i=0;i<frames;i++) for (std::size_t j=0;j<hop;j++) {
    const auto k=i*hop+j;
    input[i][j]=encode(.80f*speech[k]+.12f*background[k]);
  }
  auto model=HushModel::load(bundle);
  CPUBackend cpu;
  const auto expected=reference(model,cpu,input);
  ComputeScheduler scheduler({{"rtc/1",{1,1}}},RoutingPolicy::CPUOnly);
  Chain chain;
  chain.emplace_back(std::make_unique<Hush>(model,cpu,true));
  chain.emplace_back(std::make_unique<Gain>(1.f));
  chain.emplace_back(std::make_unique<Stall>());
  StreamSession stream(1,std::move(chain),scheduler,cpu,cpu,"rtc/1",16);
  CaptureBridge bridge(stream,1,delay,OnLate::AlignedInput);
  const auto epoch=bridge.start();
#if defined(VOICEFLOW_AGORA_OBSERVER)
  AgoraCaptureObserver observer(bridge,"loopback");
  agora::media::IAudioFrameObserver& sdk=observer;
  const auto params=sdk.getRecordAudioParams();
  check(params.sample_rate==16000 && params.channels==1 && params.samples_per_call==160 &&
        params.mode==agora::rtc::RAW_AUDIO_FRAME_OP_MODE_READ_WRITE,"wrong recording format");
  constexpr const char* capture="agora_observer_fixture";
#else
  constexpr const char* capture="pcm_bridge";
#endif
  Endpoint tx,rx;
  tx.pairWith(rx);
  rx.pairWith(tx);
  Blocks delivered(ticks);
  std::vector<Tx> trace(ticks);
  const auto base=Clock::now()+100ms;
  auto receiver=std::async(std::launch::async,receive,rx.fd,base);
  for (int t=0;t<ticks;t++) {
    const auto release=base+t*period;
    std::this_thread::sleep_until(release);
    auto& pcm=delivered[t];
    if(t<frames) pcm=input[t];
    const auto started=Clock::now();
    Receipt receipt;
    if (t>=frames) receipt=bridge.drain(pcm);
    else {
#if defined(VOICEFLOW_AGORA_OBSERVER)
      agora::media::IAudioFrameObserver::AudioFrame frame;
      frame.samplesPerChannel=params.samples_per_call;
      frame.channels=params.channels;
      frame.samplesPerSec=params.sample_rate;
      frame.buffer=pcm.data();
      frame.renderTimeMs=t*10;
      frame.rtpTimestamp=static_cast<std::uint32_t>(t*hop);
      check(sdk.onRecordAudioFrame("loopback",frame),"Agora recording observer rejected input");
      receipt=observer.last();
#else
      receipt=bridge.capture(pcm,release);
#endif
    }
    const auto ended=Clock::now();
    check(!receipt.needs_reset,"RTC input discontinuity");
    if(t<delay) check(receipt.sent==Sent::Priming && pcm==Block{},"non-silent priming");
    else {
      check(receipt.output() && receipt.source==Key{1,epoch,static_cast<std::uint64_t>(t-delay)*hop},
            "duplicated, stale or misaligned source block");
      const auto& ref=receipt.sent==Sent::Enhanced ? expected[t-delay] : input[t-delay];
      check(pcm==ref,"outgoing PCM differs from aligned Hush or raw input");
    }
    // Socket I/O belongs to the local RTP host, outside CaptureBridge::capture.
    const auto wire=packet(t,pcm);
    trace[t]={Clock::now(),elapsed(started,ended),receipt};
    if (!drop(t)) check(::send(tx.fd,wire.data(),wire.size(),0)==static_cast<ssize_t>(wire.size()),
                        "RTP send failed");
    if (t==frames-1) {
      Push status=Push::Busy;
      do { status=bridge.finish(); }
      while((status==Push::Busy || status==Push::Full) && Clock::now()<release+5ms);
      check(status==Push::Accepted,"model tail flush failed");
    }
  }
  auto remote=receiver.get();
  Block tail{};
  check(bridge.drain(tail).sent==Sent::End,"extra tail after drain");
  const auto stats=bridge.counters();
  check(stream.wait(2s),"model worker did not drain");
  bridge.stop();
  check(remote.gaps==2 && remote.received==ticks-2,"unexpected RTP packet loss count");
  check(stats.enhanced && stats.fallback && stats.enhanced+stats.fallback==frames &&
        !stats.muted && !stats.skipped,"bad delivery accounting");
  check(trace[stall_at+delay].receipt.sent==Sent::Fallback && trace.back().receipt.sent==Sent::Enhanced,
        "stall did not trigger fallback or stream did not recover");
  std::ostringstream log;
  log<<"tick,sequence,timestamp,source_frame,status,callback_ms,planned_ms,sent_ms,received_ms,consumed_ms,lost\n";
  std::vector<double> callback;
  double max_network=0, max_late=0;
  for (int t=0;t<ticks;t++) {
    const auto& row=trace[t];
    const bool lost=remote.arrival[t]==Time{};
    check(lost==drop(t),"wrong RTP gap position");
    check(remote.pcm[t]==(lost?Block{}:delivered[t]),"receiver PCM mismatch or loss concealed at wrong time");
    check(remote.consumed[t]>=base+t*period+buffer,"receiver consumed early");
    if(!lost) {
      check(remote.arrival[t]>=row.sent,"invalid arrival clock");
      max_network=std::max(max_network,elapsed(row.sent,remote.arrival[t]));
    }
    max_late=std::max(max_late,elapsed(base+t*period+buffer,remote.consumed[t]));
    callback.push_back(row.callback_ms);
    log<<t<<','<<static_cast<std::uint16_t>(seq0+t)<<','<<time0+static_cast<std::uint32_t>(t*hop)
       <<','<<t-delay<<','<<label(row.receipt.sent)<<','<<row.callback_ms<<','<<t*10<<','
       <<elapsed(base,row.sent)<<','<<(lost?-1:elapsed(base,remote.arrival[t]))<<','
       <<elapsed(base,remote.consumed[t])<<','<<lost<<'\n';
  }
  std::sort(callback.begin(),callback.end());
  const double span=elapsed(trace.front().sent,trace.back().sent);
  check(std::abs(span-(ticks-1)*10)<60,"sender was not wall-clock paced");
  std::ostringstream result;
  result<<"{\"ok\":true,\"device\":\"Apple M5 Pro\",\"transport\":\"RTP/L16/16000/1\","
    <<"\"capture\":\""<<capture<<"\",\"sdk_engine_started\":false,\"speech_guard\":true,"
    <<"\"address\":\"127.0.0.1\",\"source_port\":"<<ntohs(tx.address.sin_port)
    <<",\"receiver_port\":"<<ntohs(rx.address.sin_port)<<",\"source_frames\":"<<frames
    <<",\"priming_packets\":"<<delay<<",\"delay_samples\":"<<bridge.delay_samples()
    <<",\"jitter_buffer_ms\":"<<buffer.count()<<",\"injected_stall_ms\":80,\"injected_at_frame\":"<<stall_at
    <<",\"enhanced\":"<<stats.enhanced<<",\"fallback\":"<<stats.fallback<<",\"stale_discarded\":"<<stats.stale
    <<",\"sent_packets\":"<<ticks-2<<",\"received_packets\":"<<remote.received
    <<",\"injected_loss_ticks\":[48,240],\"detected_gaps\":"<<remote.gaps
    <<",\"callback_p99_ms\":"<<callback[static_cast<std::size_t>(std::ceil(.99*ticks))-1]
    <<",\"callback_max_ms\":"<<callback.back()<<",\"sender_span_ms\":"<<span
    <<",\"max_socket_ms\":"<<max_network<<",\"max_playout_lateness_ms\":"<<max_late<<"}";
  if(directory) {
    const std::filesystem::path root(directory);
    std::filesystem::create_directories(root);
    save(root/"rtc-source.wav",input,0);
    save(root/"rtc-sent.wav",delivered,delay);
    save(root/"rtc-received.wav",remote.pcm,delay);
    std::ofstream csv(root/"rtc-frames.csv"), summary(root/"rtc-summary.json");
    csv<<log.str(); summary<<result.str()<<'\n';
    check(csv.good() && summary.good(),"failed writing RTC evidence");
  }
  std::cout<<result.str()<<'\n';
  return 0;
}
} // namespace

int main(int argc,char** argv) {
  try {
    if(argc<4 || argc>5) throw std::invalid_argument("usage: voiceflow_rtc BUNDLE WAV_A WAV_B [OUT_DIR]");
    return run(argv[1],argv[2],argv[3],argc==5?argv[4]:nullptr);
  } catch (const std::exception& e) {
    std::cerr<<"voiceflow_rtc: "<<e.what()<<'\n';
    return 1;
  }
}
