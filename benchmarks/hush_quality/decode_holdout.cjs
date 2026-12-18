// Public LibriSpeech excerpts from librosa/data. Decode locally at 16 kHz
// without playing them or sending audio to a service.
'use strict';
const fs=require('fs'),path=require('path'),hash=require('crypto');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
(async()=>{
 const dir=process.argv[2],out={};const b=await chromium.launch({channel:'chrome',headless:true,args:['--mute-audio']});
 try{
  const p=await b.newPage({offline:true});
  for (const id of ['5703-47212-0000','3436-172162-0000','198-209-0000']){
    const bytes=fs.readFileSync(path.join(dir,id+'.ogg'));
    const pcm=await p.evaluate(async s=>{
      const buf=Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer;
      const ctx=new OfflineAudioContext(1,16000,16000);
      const decoded=await ctx.decodeAudioData(buf),x=decoded.getChannelData(0);
      const result=new Int16Array(x.length);
      for(let i=0;i<x.length;i++)result[i]=Math.round(Math.max(-1,Math.min(1,x[i]))*32767);
      const u=new Uint8Array(result.buffer);let raw='';
      for(let i=0;i<u.length;i+=8192)raw+=String.fromCharCode(...u.subarray(i,i+8192));
      return btoa(raw);
    },bytes.toString('base64'));
    const data=Buffer.from(pcm,'base64'),head=Buffer.alloc(44);
    head.write('RIFF');head.writeUInt32LE(data.length+36,4);head.write('WAVEfmt ',8);head.writeUInt32LE(16,16);
    head.writeUInt16LE(1,20);head.writeUInt16LE(1,22);head.writeUInt32LE(16000,24);
    head.writeUInt32LE(32000,28);head.writeUInt16LE(2,32);head.writeUInt16LE(16,34);
    head.write('data',36);head.writeUInt32LE(data.length,40);
    const wav=Buffer.concat([head,data]);
    fs.writeFileSync(path.join(dir,id+'.wav'),wav);
    const sha=x=>hash.createHash('sha256').update(x).digest('hex');
    out[id]={source:'https://raw.githubusercontent.com/librosa/data/main/audio/'+id+'.ogg',sha256:sha(bytes),wav_sha256:sha(wav),seconds:data.length/32000};
  }
  console.log(JSON.stringify(out,null,2));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
