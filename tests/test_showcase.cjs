// Run with Node, Playwright and Chrome. Optionally set PLAYWRIGHT_MODULE to
// an absolute Playwright module path, or pass a packaged index.html to test.
'use strict';
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
function generatePage() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'voiceflow-showcase-'));
  process.once('exit', () => fs.rmSync(dir, {recursive: true, force: true}));
  const file = path.join(dir, 'index.html');
  execFileSync('python3', ['-B', path.join(__dirname, '../apps/voiceflow_showcase.py'), '--output', file]);
  return file;
}
const file = process.argv[2] || generatePage();

async function checkElasticTotals(page, final) {
  const values=await page.locator('#elastic-stats').evaluate(el=>Object.fromEntries(
    [...el.children].map(row=>[row.querySelector('dt').textContent,row.querySelector('dd').textContent])));
  const count=n=>n.toLocaleString('zh-CN');
  assert.equal(await page.locator('#elastic-stats').getAttribute('data-scope'),'all');
  assert.equal(values['全程就绪 P99'],final.all_p99_ms.toFixed(2)+' ms');
  await checkHealth(page, final, true);
  assert.equal(values['截止前完成的后台批次'],count(final.background_by_last_deadline));
  assert.equal(values['队列深度（末窗采样）'],count(final.timeline.at(-1).queue)+' 帧');
  assert.equal(await page.locator('#elastic-badge').textContent(),'全程汇总');
  assert((await page.locator('#elastic-when').textContent()).includes('排尾完成'));
  assert.equal(values['按时增强 / 交付'],count(final.enhanced)+' / '+count(final.frames));
  assert.equal(values['回退 / 缺失'],count(final.fallback)+' / '+count(final.missing));
  assert.equal(values['后台完成 / 提交 / 应到'],[final.background_completed,final.background_submitted,final.background_due].map(count).join(' / '));
  assert.equal(await page.locator('#elastic-play').textContent(),'重新播放');
}

async function checkHealth(page, sample, final=false) {
  const stats=await page.locator('#elastic-stats,#elastic-health').evaluateAll(lists=>
    Object.fromEntries(lists.flatMap(list=>Array.from(list.children,row=>
      [row.querySelector('dt').textContent,row.querySelector('dd').textContent]))));
  function check(label,value,suffix,n=2){
    assert.equal(stats[label],Number.isFinite(value)?value.toFixed(n)+suffix:undefined,label);
  }
  check(final?'全程软件取帧 P99':'窗口软件取帧 P99',
    final?sample.all_consume_p99_ms:sample.consume_p99_ms,' ms');
  check('最慢一路就绪 P99',sample.max_stream_p99_ms,' ms');
  check('最低单路增强率',sample.min_stream_enhanced_pct,'%',3);
  check('最长连续回退',sample.longest_fallback,' 帧',0);
  check('后台最长无进展',sample.background_longest_no_progress_ms,' ms');
  check('进程内存足迹',Number.isFinite(sample.memory_footprint_bytes)?sample.memory_footprint_bytes/1048576:null,' MiB',1);
  check('复制吞吐（代理）',sample.copy_probe_gb_s,' GB/s');
  check('会话重置',sample.resets,' 次',0);
  assert.equal(stats['访存压力估计'],typeof sample.copy_pressure==='boolean'?
    (sample.copy_pressure?'较高':'正常'):undefined);
}

async function checkDiagnostics(page) {
  await page.setViewportSize({width:1440,height:1100});
  await page.click('#tab-diagnostics');
  assert.equal(await page.locator('#embedded').getAttribute('sandbox'),'allow-scripts');
  const view=page.frameLocator('#embedded');
  await view.locator('#tracks button').first().waitFor();
  const data=await view.locator('#record').evaluate(node=>{
    const {frames,rows}=JSON.parse(node.textContent);
    return {frames,rows};
  });
  assert.equal(await view.locator('#tracks button').count(),6);
  assert.equal(await view.locator('#candidates tr').count(),4);
  await view.locator('#seek').press('Home');
  await view.locator('#next').click();
  assert.equal(await view.locator('#seek').inputValue(),'1');
  await view.locator('#prev').click();
  assert.equal(await view.locator('#seek').inputValue(),'0');
  if(data.rows.some(r=>r.stall_ms>0)){
    await view.locator('#stall').click();
    assert(data.rows[Number(await view.locator('#seek').inputValue())].stall_ms>0);
  }
  if(data.rows.some(r=>r.status==='fallback')){
    await view.locator('#late').click();
    const row=data.rows[Number(await view.locator('#seek').inputValue())];
    assert.equal(row.status,'fallback');
    assert((await view.locator('#verdict').innerText()).includes('回退'));
    assert((await view.locator('#timings').innerText()).includes(row.ready_ms.toFixed(2)));
    assert((await view.locator('#costs').innerText()).includes(row.copy_bytes+' B'));
  }
  for(const button of await view.locator('#tracks button').all()){
    const before=await view.locator('#seek').inputValue();
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'),'true');
    assert.equal(await view.locator('#seek').inputValue(),before);
  }
  for(const path of new Set(data.rows.map(r=>r.executed))){
    await view.locator('#filter').selectOption(String(path));
    await view.locator('#match').click();
    const row=data.rows[Number(await view.locator('#seek').inputValue())];
    assert.equal(row.executed,path);
    assert.equal(await view.locator('#candidates tr.chosen td').last().textContent(),row.elapsed_us.toFixed(2));
  }
  for(const width of [320,390,900,1440]){
    await page.setViewportSize({width,height:850});
    assert(await view.locator('html').evaluate(el=>el.scrollWidth<=innerWidth),'diagnostic overflow '+width);
  }
  await view.locator('#seek').press('End');
  assert.equal(await view.locator('#seek').inputValue(),String(data.frames-1));
  await page.click('#tab-elastic');
  assert.equal(await page.locator('#embedded').count(),0);
}

async function checkRoutes(page) {
  await page.click('#tab-routes');
  assert.equal(await page.locator('#embedded').getAttribute('sandbox'),'allow-scripts');
  const view=page.frameLocator('#embedded');
  const select=view.locator('#policy');
  await select.waitFor();
  assert.equal(await select.inputValue(),'auto');
  const {runs}=JSON.parse(await view.locator('#record').textContent());
  assert.equal(await view.locator('#forecast tbody tr').count(),4);
  await select.selectOption('round_robin');
  const repeat=Number(await view.locator('#round').inputValue());
  const rr=runs.find(r=>r.policy==='round_robin'&&r.round===repeat);
  assert(rr?.trace?.length,'missing forced rotation trace');
  assert((await view.locator('#description').innerText()).includes('固定顺序'));
  const f=rr.trace.find(x=>x.executed!==0)||rr.trace[0];
  await view.locator('#filter').selectOption(String(f.executed));
  await view.locator('#seek').press('Home');
  const filtered=rr.trace.filter(x=>x.executed===f.executed);
  const frameText=i=>'帧号 '+filtered[i].frame.toLocaleString('zh-CN');
  assert.equal(await view.locator('#frame').textContent(),frameText(0));
  if(filtered.length>1){
    await view.locator('#next').click();
    assert.equal(await view.locator('#frame').textContent(),frameText(1));
    await view.locator('#seek').press('End');
    assert.equal(await view.locator('#frame').textContent(),frameText(filtered.length-1));
  }
  const degraded=rr.trace.filter(x=>x.degraded);
  if(degraded.length){
    await view.locator('#jump').click();
    assert((await view.locator('#actual').textContent()).includes('降级'));
    await view.locator('#filter').selectOption('degraded');
    assert.equal(await view.locator('#seek').getAttribute('max'),String(degraded.length-1));
  }else assert(await view.locator('#jump').isDisabled());
  if(runs.some(r=>r.policy==='baseline'&&!r.trace.length)){
    await select.selectOption('baseline');
    assert(await view.locator('#empty').isVisible());
    assert(!await view.locator('#candidates').isVisible());
  }
  await select.selectOption('auto');
  assert(await view.locator('#candidates').isVisible());
  for(const width of [320,375,812,1440]){
    await page.setViewportSize({width,height:850});
    assert(await view.locator('html').evaluate(node=>node.scrollWidth<=innerWidth),'route view overflow '+width);
  }
  await page.click('#tab-elastic');
  assert.equal(await page.locator('#embedded').count(),0);
}

async function checkIndustry(page) {
  await page.click('#tab-industry');
  assert.equal(await page.locator('#embedded').getAttribute('sandbox'),'allow-scripts');
  const view=page.frameLocator('#embedded');
  await view.locator('#flow').waitFor();
  assert.equal(await page.locator('#tab-industry').innerText(),'M5 Pro 实测');
  for(const [id,label,values] of [
    ['flow','计算路径',['一次 Metal 提交','TensorOps','30 ms']],
    ['recovery','过载恢复',['1,520','60','96.1%','120 ms']],
    ['capacity','容量与对照',['1,024','15,510','0.779','4.239','436','修复前']]
  ]){
    const button=view.getByRole('button',{name:label});
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'),'true');
    assert.equal(await view.locator('section:visible').count(),1);
    const text=await view.locator('#'+id).innerText();
    for(const value of values) assert(text.includes(value),value);
  }
  await view.getByRole('button',{name:'容量与对照'}).press('Home');
  assert(await view.locator('#flow').isVisible());
  const frame=page.frames()[1];
  await Promise.all([
    page.waitForEvent('framedetached', candidate=>candidate===frame),
    page.click('#tab-elastic')
  ]);
  assert.equal(page.frames().length,1);
}

async function checkBrowser(page) {
  await page.goto(pathToFileURL(path.resolve(file)).href);
  const {elastic,keys,pages}=await page.evaluate(()=>{
    const data=JSON.parse(document.getElementById('record').textContent);
    return {elastic:data.elastic,keys:Object.keys(data).sort(),pages:Object.keys(data.pages).sort()};
  });
  assert.deepEqual(keys,['elastic','pages']);
  assert.deepEqual(pages,['diagnostics','industry','routes']);
  assert.deepEqual(await page.locator('nav [data-tab]:visible').evaluateAll(nodes=>nodes.map(n=>n.dataset.tab)),
    ['elastic','routes','diagnostics','industry']);
  for(const id of ['monitor','mic','live','monitor-start','live-run','mic-start','elastic-controls','elastic-replay'])
    assert(!await page.locator('#'+id).isVisible(),id+' must stay hidden');
  assert.equal(await page.locator('#tab-elastic').getAttribute('aria-pressed'),'true');
  assert(await page.locator('#elastic').isVisible());
  assert(!await page.locator('#elastic-run').isVisible());
  const pending=elastic.timeline.find(p=>p.requested===48&&p.admitted===32);
  assert(pending && pending.deferred===16);
  assert.equal(await page.locator('#elastic-requested').textContent(),'48');
  assert.equal(await page.locator('#elastic-admitted').textContent(),'32');
  assert.equal(await page.locator('#elastic-rejected').textContent(),'16');
  assert.equal(await page.locator('#elastic-stats').getAttribute('data-scope'),'window');
  assert(await page.locator('#projection-stats').isVisible());
  const projected=await page.locator('#projection-stats dd').allTextContents();
  await checkHealth(page,pending);
  assert.deepEqual(projected.slice(0,4),pending.projection_routes.map(n=>n.toLocaleString('zh-CN')));
  await page.click('#elastic-play');
  await page.waitForFunction(()=>Number(document.querySelector('#elastic-seek').value)>0);
  await page.click('#elastic-play');
  await page.locator('#elastic-seek').press('End');
  assert.equal(await page.locator('#elastic-requested').textContent(),String(elastic.timeline.at(-1).requested));
  await checkElasticTotals(page,elastic);
  await page.locator('#elastic-seek').press('ArrowLeft');
  const beforeEnd=elastic.timeline.at(-2);
  assert.equal(await page.locator('#elastic-stats dt').first().textContent(),'窗口就绪 P99');
  assert.equal(await page.locator('#elastic-stats dd').first().textContent(),beforeEnd.p99_ms.toFixed(2)+' ms');
  await page.click('#elastic-play');
  await page.locator('#elastic-stats[data-scope="all"]').waitFor();
  await checkElasticTotals(page,elastic);
  await page.click('#elastic-play');
  assert.equal(await page.locator('#elastic-stats').getAttribute('data-scope'),'window');
  assert(Number(await page.locator('#elastic-seek').inputValue())<elastic.timeline.length/2);
  await page.click('#elastic-play');
  await page.locator('#elastic-events button').first().click();
  assert.equal(await page.locator('#elastic-seek').inputValue(),'0');
  for(const width of [320,375,812,1440]){
    await page.setViewportSize({width,height:850});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'scheduling overflow '+width);
  }
  await checkRoutes(page);
  await checkDiagnostics(page);
  await checkIndustry(page);
  for(const [width,height] of [[1440,900],[812,375],[375,812],[320,640]]){
    await page.setViewportSize({width,height});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow at '+width);
    assert(await page.locator('nav [data-tab]:visible').evaluateAll(nodes=>nodes.every(b=>b.clientHeight>=42)));
  }
}

async function checkBridge(page) {
  // Contract test only. No benchmark results are synthesized in the delivered page.
  await page.addInitScript(() => {
    window.calls = [];
    window.webkit = {messageHandlers:{voiceflow:{postMessage:d=>window.calls.push(d)}}};
  });
  await page.goto(pathToFileURL(path.resolve(file)).href);
  assert.deepEqual(await page.locator('nav [data-tab]:visible').evaluateAll(nodes=>nodes.map(n=>n.dataset.tab)),
    ['monitor','elastic','routes','diagnostics','industry','mic','live']);
  await checkMonitorBridge(page);
  await checkMonitorWebAudio(page);
  await page.click('#tab-elastic');
  await checkElasticBridge(page);
  await checkDiagnostics(page);
  await page.click('#tab-live');
  await page.click('#live-run');
  assert(await page.locator('#monitor-start').isDisabled());
  assert.deepEqual(await page.evaluate(()=>window.calls), [{action:'run',streams:1}]);
  await page.evaluate(()=>window.voiceflowLive({type:'progress',progress:.5,frames:250,total_frames:500}));
  assert.equal(await page.locator('#live-progress').evaluate(el=>el.style.width), '50%');
  await page.click('#live-cancel');
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)), {action:'cancel'});
  await page.evaluate(()=>window.voiceflowLive({type:'cancelled'}));
  await page.click('#live-loads [value="8"]');
  await page.click('#live-run');
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)), {action:'run',streams:8});
  await page.evaluate(()=>window.voiceflowLive({type:'done',progress:1,frames:4000,total_frames:4000}));
  assert.equal(await page.locator('body').getAttribute('data-live-state'), 'done');
  await page.click('#live-run');
  await page.evaluate(()=>window.voiceflowLive({type:'error',message:'测试错误'}));
  assert.equal(await page.locator('#live-status').innerText(),'测试错误');
  assert(await page.locator('#live-run').isEnabled());
  await page.click('#live-run');
  await page.click('#tab-mic');
  assert(await page.locator('#mic-start').isDisabled());
  await page.evaluate(()=>window.voiceflowLive({type:'done',progress:1}));
  await checkMicrophone(page);
}

async function checkMonitorBridge(page) {
  const calls=()=>page.evaluate(()=>window.calls);
  const state=()=>page.locator('body').getAttribute('data-monitor-state');
  const start=page.locator('#monitor-start'), stop=page.locator('#monitor-stop');
  const track=n=>page.locator('#monitor-track button[value="'+n+'"]');
  const controls={db:-18,mute:false,track:1};
  const update=async change=>{
    Object.assign(controls,change);
    assert.deepEqual((await calls()).at(-1),{action:'monitor_update',...controls});
  };
  const sample={
    frames:1234,played:1230,enhanced:1230,fallback:3,missing:1,underruns:2,queued:4,
    p99_ms:18.25,seconds:12.34,cpu_frames:34,gpu_frames:1200,last_device:'GPU',
    gpu_available:true,gpu_takeovers:0,gpu_recoveries:0,
    waves:[.85,.35,.55].map(amplitude=>Array.from({length:50},(_,i)=>amplitude*Math.abs(Math.sin(i*.25)))),
    device:'测试输出设备'
  };
  const notify=(type,extra={})=>page.evaluate(d=>window.voiceflowMonitor(d),
    {...sample,...controls,type,message:'模拟实时增强',...extra});
  const locked=async()=>{
    for(const selector of ['#live-run','#elastic-run','#mic-start'])
      assert(await page.locator(selector).isDisabled(),selector+' not locked while monitoring');
  };

  assert.equal(await page.locator('#tab-monitor').getAttribute('aria-pressed'),'true');
  assert(await page.locator('#monitor').isVisible());
  assert.deepEqual(await calls(),[],'opening a page must not start playback');
  assert.equal(await page.locator('#monitor-db').inputValue(),'-18');
  assert.equal(await track(1).getAttribute('aria-pressed'),'true');
  assert.equal(await page.locator('#monitor-mute').getAttribute('aria-pressed'),'false');
  assert.equal(await page.locator('#monitor-routing').count(),0);
  assert.equal(await page.locator('#monitor-output').inputValue(),'auto');
  await start.click();
  await page.evaluate(()=>document.querySelector('#monitor-start').click());
  assert.deepEqual(await calls(),[{action:'monitor_start',...controls}]);
  await notify('starting');
  assert.equal(await state(),'starting');
  await locked();
  await notify('progress');
  assert.equal(await state(),'progress');
  assert((await page.locator('#monitor-frames').innerText()).includes('1,234'));
  assert((await page.locator('#monitor-p99').innerText()).includes('18.25'));
  assert((await page.locator('#monitor-fallback').innerText()).includes('3'));
  assert((await page.locator('#monitor-underruns').innerText()).includes('2'));
  assert.deepEqual(await page.locator('#monitor-routes dd').allTextContents(),['34 帧','1,200 帧']);
  assert(await page.locator('#monitor-waves').isVisible());
  assert.equal(await page.locator('#monitor-path').innerText(),'GPU');
  assert.equal(await page.locator('#monitor-gpu-state').innerText(),'GPU 可用');
  await notify('progress',{last_device:'CPU',gpu_available:false,gpu_takeovers:1});
  assert.equal(await page.locator('#monitor-path').innerText(),'CPU');
  assert.equal(await page.locator('#monitor-gpu-state').innerText(),'GPU 不可用');
  assert.equal(await page.locator('#monitor-takeovers').innerText(),'1 帧');
  assert.equal(await page.locator('#monitor-fallback').innerText(),'3 帧');
  await notify('progress',{gpu_takeovers:1,gpu_recoveries:1});
  assert.equal(await page.locator('#monitor-recoveries').innerText(),'1 次');
  assert.equal(await page.locator('#monitor-gpu-state').innerText(),'GPU 可用');

  await page.locator('#monitor-db').press('ArrowRight');
  await update({db:-17});
  await page.click('#monitor-presets button[value="-24"]');
  await update({db:-24});
  assert.equal(await page.locator('#monitor-db').inputValue(),'-24');
  for(const mute of [true,false]){
    await page.click('#monitor-mute');
    await update({mute});
    assert.equal(await page.locator('#monitor-mute').getAttribute('aria-pressed'),String(mute));
  }
  for(const n of [0,2,1]){
    await track(n).click();
    await update({track:n});
    assert.equal(await track(n).getAttribute('aria-pressed'),'true');
    assert.equal(await page.locator('#monitor-track button[aria-pressed=true]').count(),1);
  }
  for(const [width,height] of [[320,640],[375,812],[812,375],[1440,900]]){
    await page.setViewportSize({width,height});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'monitor overflow '+width);
    assert(await page.locator('#monitor-waves').evaluate(el=>el.clientWidth>0&&el.clientHeight>0));
  }
  await stop.click();
  assert.deepEqual((await calls()).at(-1),{action:'monitor_stop'});
  await locked();
  await notify('done',{message:'播放已停止'});
  assert.equal(await state(),'done');
  assert(await start.isEnabled());
  await start.click();
  assert.equal((await calls()).at(-1).action,'monitor_start');
  await notify('error',{message:'测试设备不可用'});
  assert.equal(await state(),'error');
  assert((await page.locator('#monitor').innerText()).includes('测试设备不可用'));
  assert(await start.isEnabled());

  await start.click();
  await notify('progress');
  const before=(await calls()).length;
  await page.click('#tab-mic');
  await locked();
  await page.click('#tab-live');
  assert.deepEqual((await calls()).slice(before),[{action:'monitor_stop'}]);
  await notify('done');
  assert(await page.locator('#live-run').isEnabled());
  assert(await page.locator('#live').isVisible());
  assert(!await page.locator('#monitor').isVisible());
  await page.evaluate(()=>{window.calls=[]});
}

async function checkMonitorWebAudio(page) {
  // Exercise Chrome's actual Web Audio scheduler, with a silent output gain.
  // The host is mocked. No microphone, audio files or remote resources are used.
  await page.click('#tab-monitor');
  const output=page.locator('#monitor-output');
  assert.deepEqual(await output.locator('option').evaluateAll(nodes=>nodes.map(n=>n.value)),['auto','web']);
  await output.selectOption('web');
  const settings=await page.evaluate(()=>({
    db:Number(document.querySelector('#monitor-db').value),
    mute:document.querySelector('#monitor-mute').getAttribute('aria-pressed')==='true',
    track:Number(document.querySelector('#monitor-track button[aria-pressed=true]').value)
  }));
  await page.evaluate(()=>{
    window.scheduledAudio=[];
    const original=AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start=function(when,...args){
      const result=original.call(this,when,...args);
      const b=this.buffer;
      window.scheduledAudio.push({when,channels:b.numberOfChannels,hz:b.sampleRate,samples:b.length});
      return result;
    };
  });
  await page.click('#monitor-start');
  assert.deepEqual(await page.evaluate(()=>window.calls),[{action:'monitor_start',...settings,web:true}]);
  const bytes=Buffer.alloc(640*2);
  for(let i=0;i<640;i++)bytes.writeInt16LE(Math.round(1200*Math.sin(2*Math.PI*400*i/16000)),i*2);
  const pcm=bytes.toString('base64');
  const burst=await page.evaluate(packet=>{
    const send=window.voiceflowMonitorAudio;
    const before=window.scheduledAudio.length;
    const first=send(packet,true);
    const malformed=send('AQI=',true); // Two bytes cannot represent a 40 ms hop.
    const results=[];
    for(let i=0;i<20;++i)results.push(send(packet,true));
    return {first,malformed,results,status:window.voiceflowMonitorAudioStatus(),
            scheduled:window.scheduledAudio.slice(before)};
  },pcm);
  assert(burst.first.ok,burst.first.error);
  assert.equal(burst.first.muted,true);
  assert.equal(burst.first.scheduled_samples,640);
  assert.equal(burst.first.samples,640);
  assert.equal(burst.malformed.ok,false);
  assert(burst.malformed.error);
  assert.equal(burst.malformed.scheduled_samples,640);
  assert.equal(burst.status.max_packets,8);
  let samples=640;
  for(const result of burst.results){
    assert(result.queued_packets>=0&&result.queued_packets<=8,'unbounded Web Audio queue');
    if(result.ok)samples+=640;
    else assert(result.error);
    assert.equal(result.scheduled_samples,samples);
    assert.equal(result.muted,true);
  }
  assert(burst.results.some(r=>!r.ok),'burst must reach queue limit');
  assert(burst.status.dropped>0);
  assert.equal(burst.status.scheduled_samples,samples);
  assert.equal(burst.scheduled.length,samples/640);
  for(const [i,node] of burst.scheduled.entries()){
    assert.deepEqual([node.channels,node.hz,node.samples],[1,16000,640]);
    assert(Number.isFinite(node.when));
    if(i)assert(node.when>=burst.scheduled[i-1].when+.04-1e-6,'overlapping PCM playback');
  }
  await page.click('#monitor-stop');
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),{action:'monitor_stop'});
  const checkLate=async()=>{
    const late=await page.evaluate(packet=>{
      const before=window.voiceflowMonitorAudioStatus(), starts=window.scheduledAudio.length;
      const rejected=window.voiceflowMonitorAudio(packet,true);
      return {before,rejected,starts,newStarts:window.scheduledAudio.length};
    },pcm);
    assert.equal(late.rejected.ok,false);
    assert(late.rejected.error);
    assert.equal(late.rejected.queued_packets,0);
    assert.equal(late.rejected.scheduled_samples,late.before.scheduled_samples);
    assert.equal(late.newStarts,late.starts);
  };
  await checkLate();
  await page.evaluate(()=>window.voiceflowMonitor({type:'done',message:'静音自检结束'}));
  await checkLate();
  await output.selectOption('auto');
  await page.evaluate(()=>{window.calls=[]});
}

async function checkElasticBridge(page) {
  const notify=type=>page.evaluate(type=>{
    const {elastic}=JSON.parse(document.getElementById('record').textContent);
    window.voiceflowElastic({...elastic.timeline[0],type});
  },type);
  await page.click('#elastic-run');
  await notify('starting');
  assert(await page.locator('#monitor-start').isDisabled());
  assert(await page.locator('#elastic-routing').isDisabled());
  await notify('progress');
  assert.equal(await page.locator('#elastic-routing').inputValue(),'0');
  await page.selectOption('#elastic-routing','1');
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),{action:'elastic_routing',mode:1});
  await page.evaluate(()=>{
    const {elastic}=JSON.parse(document.getElementById('record').textContent);
    window.voiceflowElastic({...elastic.timeline[1],type:'progress',projection_routes:[51,16,13,0],
      projection_policy:'round_robin',projection_degraded:15,projection_decision_us:1.625});
  });
  assert.equal(await page.locator('#projection-policy').innerText(),'强制轮转');
  assert.deepEqual(await page.locator('#projection-stats dd').allTextContents(),['51','16','13','0','15','1.63 µs']);
  assert((await page.locator('#projection-note').innerText()).includes('允许 ANE'));
  await page.selectOption('#elastic-routing','0');
  assert(await page.locator('#live-run').isDisabled());
  assert(await page.locator('#mic-start').isDisabled());
  await page.selectOption('#elastic-target','48');
  await page.click('#elastic-pressure');
  await page.click('#elastic-memory');
  await page.click('#elastic-auto');
  await page.click('#tab-mic');
  assert(await page.locator('#mic-start').isDisabled());
  assert.deepEqual(await page.evaluate(()=>window.calls),[
    {action:'elastic_start'},{action:'elastic_routing',mode:1},{action:'elastic_routing',mode:0},
    {action:'elastic_load',streams:48},
    {action:'elastic_pressure'},{action:'elastic_memory'},{action:'elastic_load',streams:0},{action:'elastic_stop'}]);
  await notify('cancelled');
  assert(await page.locator('#mic-start').isEnabled());
  await page.click('#tab-elastic');
  await page.click('#elastic-run');
  await notify('progress');
  assert.equal(await page.locator('#elastic-routing').inputValue(),'0');
  const final=await page.evaluate(()=>{
    const {elastic}=JSON.parse(document.getElementById('record').textContent);
    elastic.projection_routes=[40000,1000,645,0];
    elastic.projection_policy='auto';
    elastic.projection_degraded=51;
    elastic.projection_decision_us=2.25;
    elastic.queue=999; // The last window's sample must come from the timeline.
    window.voiceflowElastic(elastic);
    return elastic;
  });
  assert.equal(await page.locator('body').getAttribute('data-elastic-state'),'done');
  await checkElasticTotals(page,final);
  assert.equal(await page.locator('#projection-policy').innerText(),'自动选路');
  assert.equal(await page.locator('#projection-stats dd').first().innerText(),(40000).toLocaleString('zh-CN'));
  await page.click('#elastic-replay');
  assert.equal(await page.locator('body').getAttribute('data-elastic-state'),'replay');
  const replay=await page.evaluate(()=>{
    const {elastic}=JSON.parse(document.getElementById('record').textContent);
    return elastic.timeline.find(p=>p.requested===48&&p.admitted===32).projection_routes;
  });
  assert.deepEqual((await page.locator('#projection-stats dd').allTextContents()).slice(0,4),
    replay.map(n=>n.toLocaleString('zh-CN')));
  await page.evaluate(()=>{window.calls=[]});
}

async function checkMicrophone(page) {
  // Feed the native callback directly, without opening any hardware. Playback
  // uses a silent, valid two-second WAV constructed entirely in memory.
  const notify = data=>page.evaluate(d=>window.voiceflowMic(d), data);
  const wav = Buffer.alloc(44 + 64000);
  wav.write('RIFF');wav.writeUInt32LE(wav.length-8,4);wav.write('WAVEfmt ',8);
  wav.writeUInt32LE(16,16);wav.writeUInt16LE(1,20);wav.writeUInt16LE(1,22);
  wav.writeUInt32LE(16000,24);wav.writeUInt32LE(32000,28);wav.writeUInt16LE(2,32);
  wav.writeUInt16LE(16,34);wav.write('data',36);wav.writeUInt32LE(64000,40);
  const url='data:audio/wav;base64,'+wav.toString('base64');
  await page.click('#mic-start');
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),{action:'mic_start'});
  assert(await page.locator('#monitor-start').isDisabled());
  await notify({type:'permission'});
  assert.equal(await page.locator('body').getAttribute('data-mic-state'),'permission');
  await notify({type:'error',message:'未授权'});
  assert.equal(await page.locator('#mic-status').innerText(),'未授权');
  await page.click('#mic-start');
  await notify({type:'recording',device:'测试输入设备',input_rate:48000});
  const d={type:'progress',seconds:1,frames:100,enhanced:99,missing:1,p99_ms:19,
    queue:1,level_db:-75,input:[.7,-.9,.5],output:[.4,-.3,.2],latency_ms:[14,15,37]};
  await notify(d);
  await notify({...d,seconds:2});
  assert(await page.locator('#mic-warning').isVisible());
  assert.equal(await page.locator('#mic-rate').innerText(),'99.00%');
  assert(await page.locator('#live-run').isDisabled());
  assert(!await page.locator('#mic-playback').isVisible());
  for(const width of [320,375,1366]){
    await page.setViewportSize({width,height:780});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'mic overflow '+width);
  }
  await page.click('#mic-stop');
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),{action:'mic_stop'});
  const done={...d,type:'done',raw_wav:url,enhanced_wav:url,level_db:-23};
  await notify(done);
  await page.click('#mic-raw');
  await page.click('#mic-enhanced');
  assert.equal(await page.locator('#mic-enhanced').getAttribute('aria-pressed'),'true');
  await page.click('#mic-clear');
  assert(!await page.locator('#mic-playback').isVisible());
  await page.click('#mic-start');
  await page.click('#tab-live');
  assert(await page.locator('#live-run').isDisabled());
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),{action:'mic_stop'});
  await notify(d);
  await notify(done);
  await page.click('#tab-mic');
  assert(!await page.locator('#mic-playback').isVisible());
  assert.equal(await page.locator('body').getAttribute('data-mic-state'),'idle');
  assert(await page.locator('#mic-start').isEnabled());
}

(async()=>{
  const browser = await chromium.launch({channel:'chrome',headless:true});
  try {
    const context = await browser.newContext({offline:true,reducedMotion:'reduce'});
    await context.addInitScript(()=>{
      if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia=()=>{throw Error('Forbidden microphone request')};
    });
    const errors = [];
    context.on('request', req=>{if (/^https?:/.test(req.url())) errors.push(req.url())});
    for (const check of [checkBrowser,checkBridge]) {
      const page = await context.newPage();
      page.setDefaultTimeout(5000);
      page.on('pageerror',e=>errors.push(e.message));
      page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
      await check(page);
      await page.close();
    }
    assert.deepEqual(errors, []);
    console.log('PASS: scheduling timeline, route replay and final measurements, offline navigation, monitor, microphone and benchmark contracts');
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1});
