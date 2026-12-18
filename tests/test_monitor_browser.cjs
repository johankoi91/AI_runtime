'use strict';
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const path=require('node:path'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true,args:['--mute-audio']});
 try{
  const p=await b.newPage({viewport:{width:1340,height:870},offline:true,reducedMotion:'reduce'});
  const errors=[];p.setDefaultTimeout(9000);
  p.on('pageerror',e=>errors.push(e.message));
  p.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())});
  p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
  await p.addInitScript(()=>{
    window.blocks=[];
    const start=AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start=function(when,...args){
      const b=this.buffer,x=b.getChannelData(0);let sum=0;
      for(const v of x)sum+=v*v;
      window.blocks.push({energy:sum,when,n:b.length,rate:b.sampleRate});
      return start.call(this,when,...args);
    };
  });
  await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  await p.evaluate(()=>{
    const view=window.monitorView;
    window.monitorView=d=>{window.lastReport=d;if(d.type==='progress')window.current=d;view(d)};
  });
  const wait=async n=>p.waitForFunction(count=>window.current?.frames>=count||window.lastReport?.type==='error',n);
  await p.check('#monitor-silent');
  await p.click('#monitor-start');
  await wait(100);
  assert.notEqual(await p.locator('body').getAttribute('data-monitor-state'),'error',await p.locator('#monitor-status').innerText());
  await p.click('#monitor-track [value="0"]');await p.click('#monitor-presets [value="-6"]');
  await wait(180);await p.click('#monitor-mute');await p.click('#monitor-track [value="2"]');
  await wait(250);await p.click('#monitor-mute');await p.click('#monitor-track [value="1"]');
  await p.click('#monitor-presets [value="-18"]');await wait(400);
  if(process.argv[3])await p.screenshot({path:process.argv[3],fullPage:true});
  await wait(900);await wait(1200);
  const stats=await p.evaluate(()=>{const {waves,...r}=window.current;return {...r,signals:waves.map(row=>Math.max(...row)),packets:window.blocks.length,
      audible:window.blocks.some(x=>x.energy>.05),valid:window.blocks.every((x,i)=>Number.isFinite(x.energy)&&x.n===640&&x.rate===16000&&(!i||x.when+1e-6>=window.blocks[i-1].when+.04))}});
  console.log(JSON.stringify(stats));
  assert(stats.played>1100 && stats.enhanced+stats.fallback===stats.frames);
  assert(stats.valid&&stats.audible&&stats.packets>=300);
  await p.click('#monitor-stop');
  assert.equal(await p.locator('body').getAttribute('data-monitor-state'),'done');
  assert(await p.locator('#save').isVisible());
  const [download]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
  if(process.argv[4])await download.saveAs(process.argv[4]);
  for(const width of [320,390,820,1300]){
    await p.setViewportSize({width,height:860});
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow '+width);
  }
  await p.evaluate(()=>{window.current=null});
  await p.click('#monitor-start');await wait(30);await p.click('#monitor-stop');
  assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
