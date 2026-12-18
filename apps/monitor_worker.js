// One worker owns one continuous Hush stream. The Web Audio clock grants
// credit for four 10 ms hops at a time. No precomputed wet audio is bundled.
'use strict';
const F=Float32Array, hop=160;
let dsp,guard,main,other,level,scale,gain,lastDry,previous,frames=0,enhanced=0;
let waves, peakIndex=0;
const times=new Float64Array(500);
function source(bytes){
  const input=new Int16Array(bytes),x=new F(input.length);
  let power=0,peak=0,pos=0;
  for(let i=0;i<x.length;i++){
    const taper=Math.min(i,x.length-1-i,80)/80;
    x[i]=taper*input[i]/32768;power+=x[i]*x[i];peak=Math.max(peak,Math.abs(x[i]));
  }
  return {rms:Math.sqrt(power/x.length),peak,next(){const v=x[pos++];if(pos===x.length)pos=0;return v}};
}
function resetWaves(){waves=Array.from({length:3},()=>new F(50));peakIndex=0}
function mix(s){
  const end=s.mute?0:level*Math.pow(10,s.db/20);
  if(gain===undefined)gain=end;
  const dry=new F(hop);
  for(let i=0;i<hop;i++)dry[i]=scale*(main.next()+other.next()*(gain+(end-gain)*(i+1)/hop));
  gain=end;return dry;
}
function init(d){
  const weights={};
  for(const [k,[offset,count]] of Object.entries(d.index))weights[k]=new F(d.binary,offset*4,count);
  dsp=new MonitorDSP(weights);guard=new MonitorGuard();
  main=source(d.a);other=source(d.b);
  level=main.rms/other.rms;scale=.92/(main.peak+level*other.peak);
  if(!Number.isFinite(scale)||!(scale>0))throw Error('合成语音无效。');
  for(let i=0;i<24;i++)dsp.process(new F(hop));
  dsp.reset();guard.reset();
  lastDry=mix(d);dsp.process(lastDry);previous=d.track;resetWaves();
  postMessage({ready:true});
}
function processPacket(s){
  const pcm=new F(4*hop);
  let report;
  for(let k=0;k<4;k++){
    const dry=lastDry;lastDry=mix(s);
    const t=performance.now();
    const model=dsp.process(lastDry);
    const elapsed=performance.now()-t;
    times[frames%times.length]=elapsed;
    // This browser demo accounts separately for playback starvation. A
    // model step beyond its compute allowance must never push time forward.
    const timely=elapsed<=20;
    const wet=timely?model:new F(hop),delivered=timely?wet.slice():dry;
    if(timely){guard.apply(dry,delivered);enhanced++}
    const tracks=[dry,wet,delivered];
    for(let i=0;i<hop;i++){
      const u=previous===s.track?1:.5-.5*Math.cos(Math.PI*i/(hop-1));
      let y=(1-u)*tracks[previous][i]+u*tracks[s.track][i];
      if(!Number.isFinite(y))throw Error('增强结果包含无效采样。');
      pcm[k*hop+i]=Math.max(-1,Math.min(1,y))*(frames?1:i/(hop-1));
      for(let j=0;j<3;j++){
        const index=peakIndex+(i>>5);
        waves[j][index]=Math.max(waves[j][index],Math.abs(tracks[j][i]));
      }
    }
    previous=s.track;frames++;peakIndex+=5;
    if(peakIndex===50){
      const window=times.slice(0,Math.min(frames,times.length)).sort();
      report={frames,enhanced,fallback:frames-enhanced,p99_ms:window[Math.ceil(window.length*.99)-1],waves};
      resetWaves();
    }
  }
  postMessage({pcm,report,frames},[pcm.buffer]);
}
onmessage=({data})=>{
  try{if(data.init)init(data);else processPacket(data)}
  catch(e){postMessage({error:e.message||'模型运行失败。'})}
};
