(() => {
'use strict';
const bundle=__BUNDLE__;
const silent=document.getElementById('monitor-silent'),save=document.getElementById('save');
if(window.AudioContext && 'setSinkId' in AudioContext.prototype)
  document.getElementById('render-mode').hidden=false;
function finishWav(parts){
  const n=parts.length*640,buffer=new ArrayBuffer(44+2*n),view=new DataView(buffer);
  const u16=(i,v)=>view.setUint16(i,v,true),u32=(i,v)=>view.setUint32(i,v,true);
  const tag=(i,s)=>{for(let j=0;j<s.length;j++)view.setUint8(i+j,s.charCodeAt(j))};
  tag(0,'RIFF');u32(4,36+2*n);tag(8,'WAVEfmt ');u32(16,16);u16(20,1);u16(22,1);
  u32(24,16000);u32(28,32000);u16(32,2);u16(34,16);tag(36,'data');u32(40,2*n);
  let i=44;
  for(const p of parts)for(const x of p){view.setInt16(i,Math.round(x*32767),true);i+=2}
  save.href=URL.createObjectURL(new Blob([buffer],{type:'audio/wav'}));save.hidden=false;
}
let run=null;
function decode(str){
  const b=atob(str),p=new Uint8Array(b.length);
  for(let i=0;i<b.length;++i)p[i]=b.charCodeAt(i);
  return p.buffer;
}
function stop(message){
  const r=run;if(!r)return;
  run=null;
  clearInterval(r.timer);clearTimeout(r.startTimer);r.worker?.terminate();
  if(r.url)URL.revokeObjectURL(r.url);
  if(r.gain){r.gain.gain.value=0;r.gain.disconnect()}
  for(const node of r.sources){node.onended=null;try{node.stop()}catch{}node.disconnect()}
  if(r.ctx)r.ctx.close().catch(()=>{});
  if(r.tail.length)finishWav(r.tail);
  window.monitorView(message?{type:'error',message}:{type:'done',message:'本轮已停止，可保存最近 30 秒内的试听音频。'});
}
function feed(r){
  if(run!==r||!r.ready||r.pending)return;
  const now=r.ctx.currentTime;
  if(now>r.last){r.moved=performance.now();r.last=now}
  if(performance.now()-r.moved>3000){stop('声音输出设备没有响应。请选择其他设备，或在 Chrome 中勾选「静音渲染」再开始，停止后可保存 WAV。');return}
  if(r.next-now>.095||r.sources.size>=6)return;
  r.pending=true;r.worker.postMessage(r.config);
}
function enqueue(r,d){
  if(run!==r)return;
  if(d.error){stop(d.error);return}
  if(d.ready){
    clearTimeout(r.startTimer);
    r.ready=true;r.moved=performance.now();
    r.timer=setInterval(()=>feed(r),8);feed(r);return;
  }
  const ctx=r.ctx;
  const buffer=ctx.createBuffer(1,d.pcm.length,16000);
  buffer.copyToChannel(d.pcm,0);
  const node=ctx.createBufferSource();
  node.buffer=buffer;node.connect(r.gain);
  const now=ctx.currentTime;
  if(!r.next||r.next<now+.003){
    if(r.next)r.underruns++;
    r.next=now+.055;
  }
  node.onended=()=>{
    node.disconnect();r.sources.delete(node);
    if(run===r){r.played+=4;r.tail.push(d.pcm);if(r.tail.length>750)r.tail.shift()}
  };
  r.sources.add(node);node.start(r.next);r.next+=buffer.duration;r.pending=false;
  if(d.report){
    window.monitorView({...d.report,type:'progress',played:r.played,seconds:r.played*.01,
      message:r.silent?'按浏览器时钟实时渲染，未通过扬声器播放。停止后可保存试听音频。':'',
      queued:d.frames-r.played,underruns:r.underruns});
  }
  feed(r);
}
window.monitorControl=async cfg=>{
  if(cfg.action==='stop'){stop();return}
  if(cfg.action==='update'){if(run)run.config=cfg;return}
  if(run||cfg.action!=='start')return;
  if(save.href)URL.revokeObjectURL(save.href);
  save.removeAttribute('href');save.hidden=true;
  const r=run={config:cfg,played:0,next:0,underruns:0,sources:new Set(),last:0,tail:[],silent:silent.checked};
  try{
    const options={latencyHint:'interactive'};
    if(r.silent)options.sinkId={type:'none'};
    r.ctx=new (window.AudioContext||window.webkitAudioContext)(options);
    r.startTimer=setTimeout(()=>{if(run===r&&!r.ready)stop('启动超时，请检查声音设备，或在 Chrome 中使用静音渲染。')},12000);
    r.gain=r.ctx.createGain();r.gain.connect(r.ctx.destination);
    if(r.silent)r.gain.gain.value=0;
    const resume=r.ctx.resume();
    r.url=URL.createObjectURL(new Blob([bundle.source],{type:'text/javascript'}));
    r.worker=new Worker(r.url);
    r.worker.onerror=e=>{if(r===run)stop(e.message||'浏览器无法启动推理线程。')};
    r.worker.onmessage=({data})=>{try{enqueue(r,data)}catch(e){if(run===r)stop(e.message)}};
    await resume;
    if(run!==r)return;
    const binary=decode(bundle.weights),a=decode(bundle.a),b=decode(bundle.b);
    r.worker.postMessage({...r.config,init:true,index:bundle.index,binary,a,b},[binary,a,b]);
  }catch(e){if(run===r)stop(e.message||'无法启动实时语音，请使用新版 Chrome 或 Safari。')}
};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&run)stop()});
})();
