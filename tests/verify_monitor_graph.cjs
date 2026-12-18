'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
require('../apps/monitor_graph.js');
require('../apps/monitor_dsp.js');
const dir=process.argv[2],file=n=>fs.readFileSync(path.join(dir,n));
const binary=file('graph.bin'), weights={};
for(const [k,[at,n]] of Object.entries(JSON.parse(file('graph.json'))))
  weights[k]=new Float32Array(binary.buffer,binary.byteOffset+at*4,n);
const dsp=new MonitorDSP(weights),runs=[];
for(let t=0;t<3;t++){
  dsp.reset();
  const bytes=file('test-'+t+'.bin'),xy=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4);
  const times=[];let worst=0,index=0,diff=0,energy=0;
  for(let i=0;i<xy.length;i+=320){
    const start=performance.now(),y=dsp.process(xy.subarray(i,i+160));
    times.push(performance.now()-start);
    assert.equal(y.length,160);
    for(let j=0;j<160;j++){
      const ref=xy[i+160+j],e=Math.abs(y[j]-ref);
      assert(Number.isFinite(e));
      if(e>worst){worst=e;index=i/320*160+j;}
      energy+=ref*ref;diff+=e*e;
    }
  }
  times.sort((a,b)=>a-b);
  runs.push({input:t,frames:times.length,worst,index,snr_db:10*Math.log10(energy/Math.max(diff,1e-30)),
      median_ms:times[Math.floor(.5*times.length)],p99_ms:times[Math.ceil(.99*times.length)-1]});
}
console.log(JSON.stringify(runs));
assert(runs.every(r=>r.worst<=5e-5 && r.frames===1100),'Hush audio mismatch');
