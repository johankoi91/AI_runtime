#include "voiceflow_monitor.h"
#include "voiceflow_monitor_output.h"
#include "runtime/hush_runtime.h"
#include "runtime/voiceflow_hush.h"
#include "runtime/audio.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <sys/sysctl.h>

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using namespace std::chrono_literals;
constexpr auto budget=30ms;
constexpr size_t lead=9, prime=6, slots=24;
using Tracks=std::array<PCM,3>;
struct NoOutput : std::runtime_error { using std::runtime_error::runtime_error; };
void require(bool ok,const char* msg){ if(!ok)throw std::runtime_error(msg); }
std::string resource(NSString* name) {
  auto* url=[NSBundle.mainBundle.resourceURL URLByAppendingPathComponent:name];
  require(url && [NSFileManager.defaultManager isReadableFileAtPath:url.path],"缺少随包音频或 Hush 模型。");
  return url.fileSystemRepresentation;
}
struct Source {
  std::vector<float> x;
  double rms=0,peak=0;
  size_t pos=0;
  explicit Source(NSString* name):x(read_wav_mono16(resource(name))) {
    require(x.size()>=16000,"演示音频长度不足。");
    // A short envelope at the independent loop boundaries avoids clicks.
    for(size_t i=0;i<x.size();++i) {
      require(std::isfinite(x[i]),"演示音频含无效采样。");
      x[i]*=std::min({i,x.size()-1-i,size_t(80)})/80.f;
      rms+=double(x[i])*x[i];
      peak=std::max(peak,std::abs(double(x[i])));
    }
    rms=std::sqrt(rms/x.size());
    require(rms>1e-6,"演示音频没有有效信号。");
  }
  float next(){const float v=x[pos];if(++pos==x.size())pos=0;return v;}
};

struct Mixer {
  Source a{@"hush-demo-target.wav"}, b{@"hush-demo-background.wav"};
  // Absolute mix scale is held constant across slider positions. Equal dB
  // means equal source RMS over each clip, not equal perceived loudness.
  const double ratio=a.rms/b.rms;
  const double trim=.92/(a.peak+ratio*b.peak);
  double gain=0;
  unsigned changes=0,mutes=0;
  bool first=true,muted=false;
  PCM take(MonitorSettings s){
    PCM dry{};
    const double end=s.mute?0:ratio*std::pow(10.,s.db/20.);
    if(first)gain=end;
    if(end!=gain)++changes;
    if(!muted && s.mute)++mutes;
    muted=s.mute;
    for(size_t k=0;k<hop;k++) {
      double w=double(k+1)/hop;
      const double g=gain+(end-gain)*w;
      dry[k]=float(trim*(a.next()+g*b.next()));
    }
    gain=end;first=false;
    return dry;
  }
};
struct PeakHistory {
  // 50 absolute peaks per 100 ms. One scale for every track.
  std::array<std::array<float,50>,3> values{};
  void add(const Tracks& t, size_t frame){
    for(size_t j=0;j<3;++j)for(size_t h=0;h<5;++h) {
      float v=0;
      for(size_t i=0;i<32;++i)v=std::max(v,std::abs(t[j][h*32+i]));
      values[j][frame%10*5+h]=v;
    }
  }
  NSArray* json()const{
    NSMutableArray* a=[NSMutableArray arrayWithCapacity:3];
    for(const auto& line:values) {
      NSMutableArray* y=[NSMutableArray arrayWithCapacity:50];
      for(float f:line)[y addObject:@(f)];
      [a addObject:y];
    }
    return a;
  }
};

struct Slot {
  PCM dry{};
  Time release{};
  std::optional<Result> wet;
};
// The monitor mixes dry audio back into the third track only. Preserve the
// unprotected model output in the second track for synchronized listening.
HushOptions monitorOptions(){
  HushOptions opts;
  opts.protect=false;
  opts.max_streams=1;
  opts.max_batch_size=1;
  return opts;
}

struct Session {
  MonitorControls& controls;
  const bool silent;
  Mixer mix;
  HushRuntime engine{resource(@"model.tar.gz"),monitorOptions()};
  std::unique_ptr<HushStream> stream;
  HushMetrics baseline;
  size_t cpuFrames=0,gpuFrames=0;
  bool lastGPU=false;
  MonitorOutput output;
  SpeechGuard guard;
  std::array<Slot,slots> ring{};
  std::array<double,500> recent{};
  PeakHistory waves;
  size_t submitted=0,frames=0,traced=0,enhanced=0,fallback=0,missing=0;
  uint64_t epoch=0;
  int previous=-1;
  unsigned switches=0,trackMask=0;
  double energy[3]{},difference=0,monitorEnergy=0;
  std::array<std::vector<float>,4> capture;
  std::array<int16_t,4*hop> packet{};
  Time origin{},start{};
  bool playing=false;
  MonitorSettings settings;
  NSString* device=@"Mac";

  Session(MonitorControls& c,bool muted):controls(c),silent(muted),output(muted,c.web||!c.render_directory.empty()){
    if(!c.render_directory.empty()){
      require(muted && std::filesystem::create_directory(c.render_directory),"渲染目录必须是新目录。");
      for(auto& v:capture)v.reserve(16000*22);
    }
    char name[120]{};size_t n=sizeof name;
    if(sysctlbyname("machdep.cpu.brand_string",name,&n,nullptr,0)==0)device=@(name);
    StreamOptions o;o.capacity=slots;o.budget=budget;o.late=LateAction::AlignedInput;
    stream=engine.openStream(o);
    std::array<float,6*hop> zeros{};
    auto status=stream->push({0,zeros});
    const auto end=Clock::now()+3s;
    while(status==Push::Busy && Clock::now()<end){
      std::this_thread::sleep_for(100us);
      status=stream->push({0,zeros});
    }
    require(status==Push::Accepted && stream->wait(3s),"增强模型预热超时。");
    baseline=engine.metrics();
    origin=Clock::now()+10ms;
    stream->reset(origin);
    epoch=stream->metrics().epoch;
  }

  void feed(){
    settings=MonitorSettings::decode(controls.settings.load());
    require(settings.db>=-30 && settings.db<=0 && settings.track>=0 && settings.track<3,"监听参数超出范围。");
    require(submitted-frames<slots,"播放缓冲区已满。");
    auto& s=ring[submitted%slots];
    s={mix.take(settings),Clock::now(),std::nullopt};
    AudioBlock input{submitted*hop,s.dry};
    auto result=stream->push(input);
    while(result==Push::Busy && Clock::now()<s.release+3ms){
      std::this_thread::yield();result=stream->push(input);
    }
    if(result!=Push::Accepted){stream->wait(0ms);throw std::runtime_error("实时语音输入积压，请重新开始。");}
    ++submitted;
  }
  void collect(){
    Result r;
    while(stream->poll_trace(r)){
      require(traced<submitted && r.key==Key{stream->id(),epoch,traced*hop} && r.valid==hop,
              "增强帧位置与混合原声不一致。");
      if(traced>=frames){
        auto& s=ring[traced%slots];s.wet=r;
      }
      // Preserve the original availability time of a late result until
      // its statistics have been collected. Never enqueue late audio.
      require(submitted-traced<=slots,"推理进度落后，超出观测窗口。");
      auto ready=std::chrono::duration<double,std::milli>(r.ready-ring[traced%slots].release).count();
      require(std::isfinite(ready)&&ready>=0,"结果就绪时间异常。");
      recent[traced%recent.size()]=ready;
      lastGPU=r.route.path==ComputePath::Metal;
      if(lastGPU)++gpuFrames;else ++cpuFrames;
      ++traced;
    }
  }
  bool play(void (^progress)(NSDictionary*)){
    Slot& s=ring[frames%slots];
    Packet receipt;
    // The stream ledger uses the sample clock. Playback is paced by the
    // output device, so judge readiness against actual per-hop availability.
    const auto nominal=origin+frames*hop_period+budget;
    const auto status=stream->read(nominal,receipt);
    if(status==Read::Pending)return false;  // brief contention during publication
    require(status==Read::Ready && receipt.key==Key{stream->id(),epoch,frames*hop}
            && receipt.valid==hop,"监听输出帧没有对齐。");
    collect();
    auto d=deliver(receipt.key,s.release+budget,s.wet?&*s.wet:nullptr,&s.dry);
    Tracks tracks{s.dry,{},d.samples};
    if(d.outcome==Outcome::Enhanced){
      tracks[1]=d.samples;guard.apply(s.dry,tracks[2]);++enhanced;
    } else if(d.outcome==Outcome::Fallback)++fallback;
    else ++missing;
    int target=MonitorSettings::decode(controls.settings.load()).track;
    require(target>=0 && target<3,"请选择有效音轨。");
    trackMask|=1u<<target;
    if(previous<0)previous=target;
    if(previous!=target)++switches;
    PCM out{};
    for(size_t i=0;i<hop;++i){
      // Raised cosine, complementary gains, no phase restart or dry/wet lag.
      float u=previous==target?1.f:float(.5-.5*std::cos(3.141592653589793*i/(hop-1)));
      out[i]=(1-u)*tracks[previous][i]+u*tracks[target][i];
      if(!frames)out[i]*=float(i)/float(hop-1);
      if(silent){
        for(int k=0;k<3;++k)energy[k]+=double(tracks[k][i])*tracks[k][i];
        monitorEnergy+=double(out[i])*out[i];
        difference+=std::abs(tracks[0][i]-tracks[1][i]);
      }
    }
    if(!controls.render_directory.empty()){
      for(size_t j=0;j<4;++j){
        const auto& samples=j==3?out:tracks[j];
        capture[j].insert(capture[j].end(),samples.begin(),samples.end());
      }
    }
    previous=target;
    waves.add(tracks,frames);
    require(output.push(out),"音频输出队列已满，请重新开始。");
    if(controls.web && progress){
      for(size_t i=0;i<hop;++i)
        packet[(frames%4)*hop+i]=int16_t(std::lrint(std::clamp(out[i],-1.f,1.f)*32767));
      if(frames%4==3){
        auto* samples=[NSData dataWithBytes:packet.data() length:sizeof(packet)];
        progress(@{@"type":@"pcm",@"samples":[samples base64EncodedStringWithOptions:0]});
      }
    }
    ++frames;
    return true;
  }
  NSDictionary* snapshot(bool final){
    const auto stats=engine.metrics();
    auto a=recent;
    size_t n=std::min(traced,a.size());double p99=0;
    if(n){size_t rank=(99*n+99)/100-1;std::nth_element(a.begin(),a.begin()+rank,a.begin()+n);p99=a[rank];}
    const auto played=output.consumed();
    auto* m=[NSMutableDictionary dictionaryWithDictionary:@{
      @"type":final?@"done":@"progress",@"ok":@YES,@"device":device,@"frames":@(frames),
      @"played":@(played),@"enhanced":@(enhanced),@"fallback":@(fallback),@"missing":@(missing),
      @"underruns":@(output.underruns()),@"queued":@(final?0:frames-played),@"p99_ms":@(p99),
      @"seconds":@(played*.01),@"cpu_frames":@(cpuFrames),@"gpu_frames":@(gpuFrames),
      @"gpu_takeovers":@(stats.gpu_takeovers-baseline.gpu_takeovers),
      @"gpu_failures":@(stats.gpu_failures-baseline.gpu_failures),
      @"gpu_recoveries":@(stats.gpu_recoveries-baseline.gpu_recoveries),
      @"gpu_available":@(stats.gpu_available),@"last_device":traced?(lastGPU?@"GPU":@"CPU"):@"—",
      @"db":@(settings.db),@"mute":@(settings.mute),@"track":@(previous<0?settings.track:previous),
      @"output_clock":controls.web?@"web":controls.render_directory.empty()?@"AudioUnit":@"software",
      @"muted_check":@(silent),@"bridge_drops":@(controls.packets_dropped.load()),
      @"waves":waves.json(),@"message":final?@"已停止，音频缓冲已清空。":
        controls.web?@"使用 Web Audio 监听，软件渲染时钟不含扬声器延迟。":@"正在实时混音和增强"
    }];
    if(final){
      m[@"muted_check"]=@(silent);m[@"submitted"]=@(submitted);m[@"observed"]=@(traced);
      m[@"discarded_on_stop"]=@(frames-played);m[@"track_switches"]=@(switches);
      m[@"track_mask"]=@(trackMask);m[@"gain_changes"]=@(mix.changes);
      m[@"background_mutes"]=@(mix.mutes);
      if(silent){
        m[@"pcm_energy"]=@[@(energy[0]),@(energy[1]),@(energy[2])];
        m[@"selected_energy"]=@(monitorEnergy);m[@"model_difference"]=@(difference);
      }
    }
    return m;
  }
  NSDictionary* run(void (^progress)(NSDictionary*)){
    while(!controls.stop.load()){
      @autoreleasepool {
        try{output.check();}
        catch(const std::exception& e){
          if(output.consumed()==0)throw NoOutput(e.what());
          throw;
        }
        const auto played=output.consumed();
        if(!playing){
          if(Clock::now()<origin+submitted*hop_period){std::this_thread::sleep_for(500us);continue;}
          feed();
        }else if(submitted<played+lead){
          feed();
        }
        collect();
        // Only retire an input once its real 30 ms processing budget expires.
        while(frames<submitted && Clock::now()>=ring[frames%slots].release+budget &&
              output.queued()<lead && !controls.stop.load()){
          if(!play(progress))break;
          if(!playing && frames>=prime){
            try {output.start();} catch(const std::exception& e) {throw NoOutput(e.what());}
            playing=true;start=Clock::now();
          }
          if(progress && frames%10==0)progress(snapshot(false));
        }
        if(silent && playing && Clock::now()-start>18s)throw std::runtime_error("监听自检未收到有效控制指令。");
        if(playing)std::this_thread::sleep_for(750us);
      }
    }
    output.stop();
    require(stream->wait(3s),"等待模型停止超时。");
    collect();
    if(!controls.render_directory.empty()){
      const auto& actual=output.rendered_samples();
      require(!actual.empty()&&actual.size()<=capture[3].size(),"软件渲染输出长度不正确。");
      for(size_t i=0;i<actual.size();++i)
        require(actual[i]==std::clamp(capture[3][i],-1.f,1.f),"设备渲染与当前所选音轨不一致。");
      capture[3]=actual;
      const char* names[]={"mix.wav","hush.wav","delivery.wav","monitor.wav"};
      for(int i=0;i<4;++i){
        capture[i].resize(actual.size());
        write_wav_mono16(controls.render_directory+"/"+names[i],capture[i]);
      }
    }
    require(enhanced+fallback+missing==frames && !stream->metrics().trace_dropped,"实时统计不完整。");
    return snapshot(true);
  }
};
} // namespace
NSDictionary* VoiceFlowMonitor(MonitorControls& controls,bool silentCheck,void (^progress)(NSDictionary*)){
  @autoreleasepool {
    try {
      try {
        Session session(controls,silentCheck);
        return session.run(progress);
      } catch(const NoOutput&){
        if(silentCheck || controls.web || controls.stop.load())throw;
        // Only retry before the device has played a frame. A live device
        // disconnect must terminate instead of replaying the beginning.
        controls.web=true;
        if(progress)progress(@{@"type":@"starting",@"message":@"系统输出没有启动，正在切换到 Web Audio…"});
        Session fallback(controls,false);
        return fallback.run(progress);
      }
    } catch (const std::exception& e){
      return @{@"ok":@NO,@"type":@"error",@"message":@(e.what())};
    }
  }
}
