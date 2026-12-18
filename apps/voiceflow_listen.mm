// Controlled, offline Hush listening comparison. The clean reference never
// reaches the model or the speech guard. No capture, network or playback here.
#import <Foundation/Foundation.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include "runtime/hush_plan.h"
#include "runtime/voiceflow_hush.h"

namespace {
using namespace runtime;
using namespace runtime::voiceflow;
using Audio = std::vector<float>;
using Samples = std::span<const float>;
namespace fs = std::filesystem;
constexpr double tolerance = 5e-5;
constexpr int rate = 16000, warm = 48, gap = 8, seam = warm + gap - 1, window = 120;

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

double power(Samples x) {
  double sum = 0;
  for (double v : x) sum += v * v;
  return sum / x.size();
}

double score(Samples ref, Samples y) {
  require(ref.size() == y.size() && !ref.empty(), "SI-SDR length mismatch");
  const double a = std::accumulate(ref.begin(), ref.end(), 0.) / ref.size();
  const double b = std::accumulate(y.begin(), y.end(), 0.) / y.size();
  double xx = 0, xy = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    xx += (ref[i] - a) * (ref[i] - a);
    xy += (ref[i] - a) * (y[i] - b);
  }
  const double scale = xy / std::max(1e-15, xx);
  double residual = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double e = y[i] - b - scale * (ref[i] - a);
    residual += e * e;
  }
  const double db = 10 * std::log10(std::max(1e-15, scale * scale * xx) / std::max(1e-15, residual));
  require(std::isfinite(db), "non-finite SI-SDR");
  return db;
}

double error(Samples a, Samples b) {
  require(a.size() == b.size() && !a.empty(), "unaligned audio");
  double peak = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    double delta = std::abs(double(a[i]) - b[i]);
    require(std::isfinite(delta), "non-finite comparison");
    peak = std::max(peak, delta);
  }
  return peak;
}

Audio mixture(const Audio& clean, const Audio& other, int db, std::size_t offset) {
  Audio mix(clean);
  if (db == 100) return mix;
  const double ratio = std::sqrt(power(clean) / power(other)) * std::pow(10., -db / 20.);
  for (std::size_t i = 0; i < mix.size(); ++i)
    mix[i] += ratio * other[(i + offset) % other.size()];
  return mix;
}

AudioFrame frame(Samples audio, std::size_t i) {
  Audio x(hop);
  if (i * hop < audio.size())
    std::copy_n(audio.data() + i * hop, std::min(hop, audio.size() - i * hop), x.data());
  return AudioFrame::mono_16k(std::move(x));
}

struct Output { Audio model, guard; };

Output render(const HushModel& model, const Backend& backend, Samples mix, bool planned) {
  HushStreamSession session(model, backend);
  require(session.uses_static_plan() == planned, "unexpected model execution path");
  MemoryPool pool;
  SpeechGuard guard;
  Output out;
  out.model.reserve(mix.size());
  out.guard.reserve(mix.size());
  PCM previous{};
  for (std::size_t i = 0; i <= (mix.size() + hop - 1) / hop; ++i) {
    const auto input = frame(mix, i);
    pool.reset();
    const auto result = session.process_audio(input, "feat_erb", "feat_spec", "m", backend, pool);
    require(result.sample_count() == hop, "wrong Hush hop size");
    if (i) {
      // Window i emits interval i-1, including the final zero-padded flush.
      const auto n = std::min(hop, mix.size() - (i - 1) * hop);
      PCM wet{};
      std::copy_n(result.samples().data(), hop, wet.data());
      out.model.insert(out.model.end(), wet.begin(), wet.begin() + n);
      guard.apply(previous, wet);
      out.guard.insert(out.guard.end(), wet.begin(), wet.begin() + n);
    }
    std::copy_n(input.samples().data(), hop, previous.data());
  }
  return out;
}

enum class Recovery { Full, Drop, Repair };

Audio recover(const HushModel& model, const PlannedCPU& cpu, Samples x, Recovery mode) {
  HushStreamSession session(model, cpu);
  require(session.uses_static_plan() && x.size() == window * hop, "invalid recovery workload");
  MemoryPool pool;
  Audio out;
  out.reserve(x.size());
  auto step = [&](int i) {
    pool.reset();
    auto result = session.process_audio(frame(x, i), "feat_erb", "feat_spec", "m", cpu, pool);
    require(result.sample_count() == hop, "invalid recovery output");
    if (i) out.insert(out.end(), result.samples().begin(), result.samples().end());
  };
  for (int i = 0; i < warm; ++i) step(i);
  // The consumer has already played the same aligned mixture on all paths.
  // Only progression of model state differs; no expired output is replayed.
  out.insert(out.end(), x.begin() + (warm - 1) * hop, x.begin() + seam * hop);
  if (mode != Recovery::Drop) {
    std::vector<AudioFrame> batch;
    for (int i = warm; i < warm + gap; ++i) batch.push_back(frame(x, i));
    pool.reset();
    session.advance_expired(batch, pool, mode == Recovery::Repair);
  }
  for (int i = warm + gap; i <= window; ++i) step(i);
  require(out.size() == x.size(), "recovery changed audio duration");
  return out;
}

NSDictionary* seamMetrics(Samples ref, Samples x, Samples clean) {
  auto region = [&](int from, int n) {
    return error(ref.subspan(from * hop, n * hop), x.subspan(from * hop, n * hop));
  };
  return @{@"before_max_abs":@(region(seam - 1, 1)), @"first_max_abs":@(region(seam, 1)),
           @"next_11_max_abs":@(region(seam + 1, 11)), @"max_abs":@(error(ref, x)),
           @"boundary_jump":@(std::abs(double(x[seam * hop]) - x[seam * hop - 1])),
           @"si_sdr_db":@(score(clean, x))};
}

struct Archive {
  fs::path root;
  NSMutableDictionary* tracks = [NSMutableDictionary dictionary];
  NSMutableDictionary* clips = [NSMutableDictionary dictionary];

  NSString* add(NSString* key, const Audio& audio) {
    NSString* name = [key stringByAppendingString:@".wav"];
    if (tracks[name]) return name;
    std::size_t clipped = 0;
    for (float sample : audio) {
      require(std::isfinite(sample), "non-finite WAV sample");
      clipped += sample < -1.f || sample > 32767.f / 32768.f;
    }
    const auto file = root / name.UTF8String;
    write_wav_mono16(file.string(), audio);
    NSData* bytes = [NSData dataWithContentsOfFile:@(file.c_str())];
    require(bytes.length == 44 + 2 * audio.size(), "WAV write failed");
    tracks[name] = [@"data:audio/wav;base64," stringByAppendingString:[bytes base64EncodedStringWithOptions:0]];
    clips[name] = @(clipped);
    return name;
  }
};

void save(const fs::path& file, NSData* bytes) {
  require(bytes && [bytes writeToFile:@(file.c_str()) atomically:YES], "report write failed");
}

NSString* page(NSDictionary* report, NSDictionary* tracks) {
  NSData* bytes = [NSJSONSerialization dataWithJSONObject:@{@"report":report, @"audio":tracks}
                                                  options:NSJSONWritingSortedKeys error:nil];
  require(bytes != nil, "cannot serialize listening report");
  NSString* payload = [[NSString alloc] initWithData:bytes encoding:NSUTF8StringEncoding];
  NSString* html = [NSString stringWithUTF8String:R"html(<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';media-src data: blob:">
<title>声流 · 同位置试听</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#eef5ff;background:#09121e;font:16px/1.65 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1020px,92%);margin:36px auto 68px}h1{font-size:clamp(26px,4vw,38px);line-height:1.26;margin:12px 0}
p{margin:10px 0;color:#b5c7da}small{color:#75e4c5;font-weight:650}button,select{font:inherit;color:inherit;background:#142638;min-height:44px;border:1px solid #48627b;border-radius:9px;padding:6px 15px;cursor:pointer}
button:hover,select:hover{border-color:#78e8c6}button[aria-pressed=true],#play{background:#78e8c6;color:#09121e;border-color:#78e8c6;font-weight:650}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #fec26c;outline-offset:3px}
button:disabled{opacity:.6;cursor:wait}.line{display:flex;gap:9px;align-items:center;flex-wrap:wrap}
section{background:#101e2d;border:1px solid #2e455c;border-radius:16px;padding:clamp(16px,3vw,30px);margin:22px 0}
#plot{width:100%;height:140px;display:block;background:#0a1623;border-radius:8px;margin-top:16px}
input{width:100%;accent-color:#78e8c6;cursor:pointer;margin:6px 0 14px;min-height:26px}
select{max-width:100%}#select{margin-left:auto}#time{font:15px ui-monospace,monospace;color:#c7def6}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;margin:10px 0 16px}
td,th{text-align:right;border-bottom:1px solid #2d4357;padding:10px 12px}th{color:#a4bdd5;font-weight:500}
td:first-child,th:first-child{text-align:left;padding-left:0}tr.chosen td{color:#78e8c6}
#history{border-left:3px solid #f3bb6a;padding-left:14px}#status{color:#f3bb6a}h2{font-size:20px;margin:0 0 8px}
@media(max-width:680px){main{margin-top:22px}#select{width:100%;margin-left:0}.line button{flex:auto}th,td{padding:8px}#plot{height:112px}}
</style></head>
<body><main><small>声流 Runtime　 /　 Apple M5 Pro　 /　 16 kHz 单声道</small>
<h1>听主讲，也听恢复后的第一帧</h1>
<p>两段中文合成语音交替担任主讲。切换轨道保留当前播放位置，所有轨道使用相同的原始电平和波形刻度。</p>
<section><div class="line"><button id="quality">主讲保真</button><button id="seams">过载接缝</button>
<select id="select" aria-label="选择对照样本"></select></div>
<p id="hint"></p><div id="tracks" class="line" role="group" aria-label="选择试听轨道"></div>
<canvas id="plot" width="1600" height="240" aria-label="所选音轨的波形与恢复位置"></canvas>
<input id="seek" type="range" min="0" max="1" value="0" step=".001" aria-label="播放位置">
<div class="line"><button id="play">播放</button><button id="jump">从头听</button>
<span id="time"></span><span id="status" role="status"></span></div></section>
<h2 id="caption"></h2><div class="scroll"><table id="numbers"></table></div><p id="method"></p>
<p id="history"></p><p id="verdict"></p><p id="quant"></p>
<script id="data" type="application/json">__LISTEN_DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('data').textContent),r=data.report;
let seam=false,row,track,ctx,source,offset=0,anchor=0,playing=false,buffers={},generation=0;
const names={clean:'主讲参考',input:'混合输入',model:'原始 Hush',guard:'主讲保护',full:'完整补算',skip:'直接跳过',repair:'裁剪并修窗'};
const db=n=>n==null?'—':n.toFixed(2),exp=n=>n===0?'0':n.toExponential(2);
const current=()=>Math.min(row.samples/r.rate,playing?offset+ctx.currentTime-anchor:offset);
function stop(){if(playing)offset=current();playing=false;if(source){source.onended=null;source.stop();source.disconnect();source=null}$('play').textContent='播放'}
function start(){
  if(!buffers[track])return;
  if(offset>=row.samples/r.rate)offset=0;
  source=ctx.createBufferSource();source.buffer=buffers[track];source.connect(ctx.destination);
  anchor=ctx.currentTime;playing=true;source.start(0,offset);$('play').textContent='暂停';
  source.onended=()=>{playing=false;source=null;offset=0;$('play').textContent='播放';paint()};
}
function relocate(t){const running=playing;stop();offset=t;if(running)start();paint()}
function paint(){
  const c=$('plot'),g=c.getContext('2d'),w=c.width,h=c.height,at=current(),duration=row.samples/r.rate;
  g.clearRect(0,0,w,h);
  if(seam){g.fillStyle='#634926';g.fillRect(w*(r.seam_sample-r.gap_frames*r.hop)/row.samples,0,w*r.gap_frames*r.hop/row.samples,h);
    g.fillStyle='#f4bd6a';g.fillRect(w*r.seam_sample/row.samples,0,3,h)}
  const y=buffers[track]?.getChannelData(0);
  if(y){g.fillStyle='#77dbca';for(let i=0;i<w;i++){
    let lo=0,hi=0;for(let k=Math.floor(i*y.length/w);k<Math.floor((i+1)*y.length/w);k++){lo=Math.min(lo,y[k]);hi=Math.max(hi,y[k])}
    g.fillRect(i,(1-hi)*h/2,1,Math.max(1,(hi-lo)*h/2))}}
  g.fillStyle='#fff';g.fillRect(at/duration*w,0,3,h);
  $('seek').value=at;$('time').textContent=at.toFixed(3)+' / '+duration.toFixed(3)+' 秒';
}
function display(){
  for(const b of $('tracks').children)b.setAttribute('aria-pressed',b.dataset.id===track);
  const fields=seam?['轨道','接缝前一帧','恢复首帧','后 11 帧','边界跳变','SI-SDR / dB']:['轨道','静态路径 / dB','标量路径 / dB','两种实现最大绝对差'];
  const lines=seam?['full','skip','repair'].map(k=>[k,exp(row[k].before_max_abs),exp(row[k].first_max_abs),exp(row[k].next_11_max_abs),exp(row[k].boundary_jump),db(row[k].si_sdr_db)]):
    [['input',db(row.input_db),'—','—'],['model',db(row.model_db),db(row.scalar_model_db),exp(row.model_max_abs)],['guard',db(row.guard_db),db(row.scalar_guard_db),exp(row.guard_max_abs)]];
  $('numbers').innerHTML='<thead><tr>'+fields.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+lines.map(([key,...values])=>
    '<tr class="'+(track===key?'chosen':'')+'"><td>'+(key==='input'&&row.background_db==null?'单人输入':names[key])+'</td>'+values.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody>';
  $('quant').textContent='当前轨道写入 PCM16 时超出范围的样本数为 '+r.pcm16_clipped_samples[row.tracks[track]]+'。表中误差与 SI-SDR 在量化前计算，未逐轨增益补偿。';
  paint();
}
function selectTrack(key){const running=playing;stop();track=key;if(running)start();display()}
async function load(){
  stop();offset=0;buffers={};const token=++generation;
  row=(seam?r.events:r.cases)[Number($('select').value)];
  const keys=Object.keys(row.tracks);track=seam?'full':'model';
  $('tracks').replaceChildren();$('seek').max=row.samples/r.rate;
  for(const key of (seam?['full','skip','repair']:['clean','input','model','guard'])){
    if(key==='input'&&row.background_db==null)continue;
    const b=document.createElement('button');b.type='button';b.textContent=names[key];b.dataset.id=key;b.onclick=()=>selectTrack(key);$('tracks').append(b);
  }
  $('play').disabled=true;$('status').textContent='正在解码';display();
  try{
    ctx??=new AudioContext({sampleRate:r.rate});
    const decoded=await Promise.all(keys.map(async key=>{
      const bytes=Uint8Array.from(atob(data.audio[row.tracks[key]].split(',')[1]),x=>x.charCodeAt(0));
      return [key,await ctx.decodeAudioData(bytes.buffer)];
    }));
    if(token!==generation)return;
    buffers=Object.fromEntries(decoded);$('play').disabled=false;$('status').textContent='';display()
  }catch{if(token===generation)$('status').textContent='音频解码失败，请使用新版 Safari 或 Chrome。'}
}
function mode(value){
  seam=value;$('quality').setAttribute('aria-pressed',!seam);$('seams').setAttribute('aria-pressed',seam);
  $('select').replaceChildren();
  for(const [i,d] of (seam?r.events:r.cases).entries()){
    const label=seam?'片段 '+d.window+' · 起点 '+(d.start_sample/r.rate).toFixed(2)+' 秒':d.background_db==null?'单人':('背景 '+d.background_db+' dB');
    $('select').add(new Option('主讲 '+d.main+' · '+label,i));
  }
  $('select').value=seam?'3':'2';
  $('jump').textContent=seam?'听接缝前后':'从头听';
  $('caption').textContent=seam?'与完整补算逐样本对照':'相对主讲参考的 SI-SDR';
  $('hint').textContent=seam?'橙色区间为已经回退到混合原声的 80 ms。三轨在第 550 ms 恢复增强，前后均保留现场电平。':'先听主讲参考，再听原始模型和保护后的声音。保护会混入对齐原声，可能保留背景谈话。';
  $('method').textContent=seam?'前三列误差均为区域内最大绝对差。边界跳变是接缝两侧相邻样本的绝对差。每个片段独立预热 48 步，模拟 8 个过期输入，不含主讲保护。':'SI-SDR 越高，输出与参考的波形越接近。此项只评价这两段合成语音的保真度，不代表真实通话的分离能力。单人输入与参考相同，省略该分数。';
  $('history').textContent=seam?'比较 550 ms 后的第一帧。三种处理方式使用相同的八帧原声回退，区别在于如何保留模型历史。':'选择背景 0 dB 可对听等音量说话的效果。主讲保护会保留部分混合原声。';
  $('verdict').textContent='全组静态与标量最大差 '+exp(r.max_scalar_error)+'，裁剪修窗与完整补算最大差 '+exp(r.max_repair_error)+'。数值门槛 '+exp(r.tolerance)+'，'+(r.ok?'通过':'未通过')+'。';
  load()
}
$('quality').onclick=()=>mode(false);$('seams').onclick=()=>mode(true);$('select').onchange=load;
$('play').onclick=async()=>{if(playing){stop();paint();return}await ctx.resume();if(!playing)start()};
$('seek').oninput=()=>relocate(Number($('seek').value));$('jump').onclick=()=>relocate(seam ? 0.32 : 0);
window.addEventListener('pagehide',stop);setInterval(()=>{if(playing)paint()},50);mode(false);
</script></main></body></html>)html"];
  return [html stringByReplacingOccurrencesOfString:@"__LISTEN_DATA__" withString:payload];
}
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      require(argc == 5, "usage: voiceflow_listen MODEL MAIN.wav BACKGROUND.wav NEW_OUT_DIR");
      char chip[128]{};
      std::size_t len = sizeof(chip);
      require(!sysctlbyname("machdep.cpu.brand_string", chip, &len, nullptr, 0) &&
              std::string(chip) == "Apple M5 Pro", "use the M5 Pro lab Mac");
      const auto model = HushModel::load(argv[1]);
      const std::array<Audio, 2> sources{read_wav_mono16(argv[2]), read_wav_mono16(argv[3])};
      for (const auto& audio : sources)
        require(audio.size() >= 2 * window * hop && power(audio) > 1e-10, "invalid speech input");
      Archive archive{fs::path(argv[4])};
      require(fs::create_directory(archive.root), "output directory must be new");
      CPUBackend scalar;
      PlannedCPU planned;
      NSMutableArray* cases = [NSMutableArray array], *events = [NSMutableArray array];
      double worst = 0, repaired = 0, dropped = 0;
      for (int role : {0, 1}) {
        const Audio& clean = sources[role];
        const Audio& other = sources[1 - role];
        NSString* who = role ? @"B" : @"A";
        const auto offset = role ? 10073u : 0u;
        auto* dry = archive.add([who stringByAppendingString:@"-clean"], clean);
        for (int db : {100, 24, 18, 12, 3, 0}) {
          @autoreleasepool {
            auto mix = mixture(clean, other, db, offset);
            const auto baseline = render(model, scalar, mix, false);
            const auto fast = render(model, planned, mix, true);
            const auto rawError = error(baseline.model, fast.model);
            const auto guardError = error(baseline.guard, fast.guard);
            worst = std::max({worst, rawError, guardError});
            NSString* idStr = [NSString stringWithFormat:@"%@-%d", who, db];
            auto* input = db == 100 ? dry : archive.add([idStr stringByAppendingString:@"-mix"], mix);
            auto* raw = archive.add([idStr stringByAppendingString:@"-model"], fast.model);
            auto* guard = archive.add([idStr stringByAppendingString:@"-guard"], fast.guard);
            [cases addObject:@{@"main":who, @"samples":@(mix.size()), @"offset":@(offset),
                @"background_db":db == 100 ? (id)NSNull.null : @(-db),
                @"input_db":db == 100 ? (id)NSNull.null : @(score(clean, mix)),
                @"model_db":@(score(clean, fast.model)), @"guard_db":@(score(clean, fast.guard)),
                @"scalar_model_db":@(score(clean, baseline.model)), @"scalar_guard_db":@(score(clean, baseline.guard)),
                @"model_max_abs":@(rawError), @"guard_max_abs":@(guardError),
                @"tracks":@{@"clean":dry, @"input":input, @"model":raw, @"guard":guard}}];
          }
        }
        const auto mix = mixture(clean, other, 18, offset);
        for (int index = 0; index < 8; ++index) {
          const auto start = (mix.size() / hop - window) * index / 7;
          Samples part = Samples(mix).subspan(start * hop, window * hop);
          Samples target = Samples(clean).subspan(start * hop, window * hop);
          auto full = recover(model, planned, part, Recovery::Full);
          auto skip = recover(model, planned, part, Recovery::Drop);
          auto repair = recover(model, planned, part, Recovery::Repair);
          auto* skipStats = seamMetrics(full, skip, target);
          auto* repairStats = seamMetrics(full, repair, target);
          repaired = std::max(repaired, [repairStats[@"max_abs"] doubleValue]);
          dropped = std::max(dropped, [skipStats[@"max_abs"] doubleValue]);
          auto* prefix = [NSString stringWithFormat:@"%@-seam-%d", who, index + 1];
          [events addObject:@{@"main":who, @"start_sample":@(start * hop), @"window":@(index + 1),
              @"samples":@(part.size()), @"full":seamMetrics(full, full, target),
              @"skip":skipStats, @"repair":repairStats,
              @"tracks":@{@"full":archive.add([prefix stringByAppendingString:@"-full"], full),
                         @"skip":archive.add([prefix stringByAppendingString:@"-skip"], skip),
                         @"repair":archive.add([prefix stringByAppendingString:@"-repair"], repair)}}];
        }
      }
      const bool ok = worst <= tolerance && repaired <= tolerance;
      NSDictionary* report = @{@"ok":@(ok), @"device":@(chip), @"rate":@(rate), @"hop":@(hop),
          @"source":@"two synthetic mono recordings, roles exchanged", @"cases":cases,
          @"events":events, @"seam_sample":@(seam * hop), @"gap_frames":@(gap), @"warm_frames":@(warm),
          @"seam_background_db":@(-18), @"tolerance":@(tolerance), @"max_scalar_error":@(worst),
          @"max_repair_error":@(repaired), @"max_drop_error":@(dropped), @"pcm16_clipped_samples":archive.clips};
      save(archive.root / "summary.json", [NSJSONSerialization dataWithJSONObject:report
           options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nil]);
      save(archive.root / "index.html", [page(report, archive.tracks) dataUsingEncoding:NSUTF8StringEncoding]);
      std::cout << "quality=" << cases.count << " seams=" << events.count << " max_scalar_error=" << worst
                << " max_repair_error=" << repaired << " max_drop_error=" << dropped << '\n';
      return ok ? 0 : 2;
    } catch (const std::exception& e) {
      std::cerr << "voiceflow_listen: " << e.what() << '\n';
      return 1;
    }
  }
}
