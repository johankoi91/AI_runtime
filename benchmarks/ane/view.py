"""Render one offline report from the audited Hush ANE summary."""
import argparse
import json
from pathlib import Path


def render(summary):
    required = {"shader", "enc", "dec", "both", "rnn", "full"}
    for group in ("paced", "hot"):
        if not summary[group]:
            raise ValueError("missing end-to-end trials")
        for n, rows in summary[group].items():
            paths = {r["path"] for r in rows}
            if len(paths) != len(rows) or not required.issubset(paths):
                raise ValueError(f"incomplete {group} paths at {n} streams")
    for key in ("placement", "dual", "scan", "soak"):
        if not summary[key]:
            raise ValueError("missing " + key)
    payload = json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", "\\u003c"))


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';connect-src 'none';base-uri 'none';form-action 'none'">
<title>声流 Runtime · Hush 与 Apple 神经网络引擎</title>
<style>
:root{--bg:#08131f;--panel:#112133;--ink:#eef6ff;--sub:#b3c6da;--line:#31495f;--mint:#76e7bc;--blue:#99c4ff;--gold:#ffc777}
*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);margin:0;font:16px/1.56 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1230px,94%);margin:auto;padding:24px 0 48px}
header,.row,.tools,label{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.row{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:14px}header b{font-size:19px;color:var(--mint)}svg{width:38px;vertical-align:middle;margin-right:10px}
h1,h2,dl,dd{margin:0}h1{font-size:clamp(25px,3.5vw,40px);line-height:1.3;margin:20px 0 10px;letter-spacing:-.03em}
h2{font-size:20px}p,dt,th,small,label{font-size:14px;color:var(--sub)}p{margin:9px 0}#intro,#reading{font-size:16px;color:var(--ink)}
.tools{margin:16px 0}label{gap:8px;max-width:100%}
select{font:inherit;background:#07182a;border:1px solid var(--line);border-radius:8px;color:var(--ink);padding:0 10px;min-height:44px;max-width:100%}
select:focus-visible{outline:3px solid var(--gold);outline-offset:3px}
section{border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:17px 20px;margin-top:16px}
dl{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
dl div{background:#12283b;border-top:2px solid var(--blue);padding:12px 16px;border-radius:4px 4px 10px 10px}
dd{font-size:clamp(18px,2vw,24px);font-weight:600;margin-top:4px}
table{width:100%;border-collapse:collapse;margin:12px 0;font-size:15px}
th,td{border-bottom:1px solid var(--line);text-align:right;padding:10px 6px;font-weight:400}
td:first-child,th:first-child{text-align:left}td:first-child{color:var(--blue);font-weight:600}td small{display:block;font-size:12px}
.ref td:first-child,.pass{color:var(--mint)}.fail{color:var(--gold)}
td.bar{font-weight:600;width:19%}i{display:block;height:5px;margin:5px 0 0 auto;border-radius:3px;background:var(--blue)}
.ref i{background:var(--mint)}.excluded i{background:var(--gold)}#placement td:nth-child(2){max-width:30ch}
@media(max-width:920px){
section{padding:14px}table,tbody{display:block}thead{display:none}td:first-child small{display:inline;margin-left:10px}
tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;padding:12px 0;border-bottom:1px solid var(--line)}
td,td:first-child{display:block;text-align:left;border:0;padding:0}td:first-child{grid-column:1/-1}
td:not(:first-child)::before{content:attr(data-label);display:block;font-size:12px;color:var(--sub)}td.bar{width:100%}i{margin-left:0}}
@media(max-width:540px){tr{grid-template-columns:repeat(2,minmax(0,1fr))}dl{grid-template-columns:1fr}dl div{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:9px 12px}dd{margin:0}.tools{gap:8px}}
</style></head>
<body><main>
<header><b><svg aria-hidden="true" viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round"><path d="M2 16v4m8-11v18m8-24v30m8-22v14m8-18v22m8-14v6"/></svg>声流 Runtime</b><small id="device"></small></header>
<h1>Hush 哪些计算适合交给 ANE？</h1>
<p id="intro">实测观察到独立 ANE 活动。相同工作量下，独立任务并发可以缩短耗时。Hush 主链的 ANE 候选未通过误差门槛，默认保留 CPU 与 Metal。</p>
<section>
<h2>64 路连续回放 · 每种方式 30 秒</h2>
<p>实测 CPU 时间、整链处理与同窗 ANE 供电轨。每路每 10 ms 提交一帧，五层 GRU 的历史逐帧延续。各路径按固定顺序独立运行一次。</p>
<table id="soak" aria-label="64路连续运行"></table>
<p>使用 Core ML 替换五层 GRU 时，整批耗时缩短，但 CPU 用时增加，状态和音频误差均超限。</p>
</section>
<div class="tools">
<label>送帧方式<select id="cadence"><option value="paced">每 10 ms 一批</option><option value="hot">连续执行，不等待</option></select></label>
<label>同步流数<select id="batch"></select></label>
<label>比较指标<select id="metric"></select></label>
</div>
<dl>
<div><dt>基准 CPU 毫秒／音频秒</dt><dd id="cpu"></dd></div>
<div><dt>通过整链精度检查</dt><dd id="qualified"></dd></div>
<div><dt>基准就绪 P99</dt><dd id="deadline"></dd></div>
</dl>
<section>
<div class="row"><h2>整链对照</h2><small id="scope"></small></div>
<p id="reading" role="status"></p>
<table id="performance" aria-label="整链各计算路径的实测时间和精度"></table>
<p>基准由 CPU 做卷积、Metal Shader 做五层 GRU 和相关投影。其他路径分别替换编码器卷积、ERB 解码器卷积、五层 GRU 及投影。卷积与 GRU 组合使用独立的 Core ML 子图，音频前后处理仍由 CPU 执行。允许 ANE 的配置同时允许 CPU 执行。</p>
<p>条越短耗时越少。橙色标出未通过精度检查的测量。CPU 毫秒／音频秒为进程用户态和内核态时间之和除以所有路的输入时长之和。整批耗时包含数据处理、提交和同步。就绪时间从输入计划时刻开始，含一帧分析延迟。30 ms 是软件就绪预算。</p>
</section>
<section>
<div class="row"><h2>状态与音频的最大绝对误差</h2><small id="errorscope"></small></div>
<table id="accuracy" aria-label="循环状态、投影和音频最大绝对误差"></table>
<p>五层历史状态和投影对照 FP32 Shader，上限 2 × 10⁻⁴。主讲保护前后的音频对照独立单路 CPU 参考，上限 5 × 10⁻⁵。任一项超限就不具备上线资格。误差反映计算一致性，听感和识别率需另测。</p>
</section>
<section>
<h2>运行时是否观察到 ANE 活动？</h2>
<p>Apple 神经网络引擎（ANE）与 GPU 内的矩阵加速单元相互独立。下面先列出 Core ML 的设备计划，再列出同一测量窗口内系统供电轨的功率。比较允许 ANE 和仅 CPU 的相同负载时，可结合空闲窗口判断实际活动。供电轨是设备级观测，不能逐次归因于某个算子，也不能推算核心利用率。</p>
<table id="placement" aria-label="执行计划与供电轨"></table>
</section>
<section>
<h2>并发能否缩短两项独立任务的总时间？</h2>
<p id="overlap"></p>
<table id="dual" aria-label="独立编码器卷积与 Metal 五层 GRU 任务"></table>
<p>串行和重叠组各执行一次编码器卷积和一次 Metal 五层 GRU。持续施压组另有 GPU 提交线程，CPU 用时包含这个线程。允许 ANE 时的编码器输出误差超过 2 × 10⁻⁴。表格取两轮均值，供并发方式研究。独立任务使用非零合成激活，不存在同一语音帧的依赖关系。重叠收益不能直接代入整链时延。</p>
</section>
<section>
<h2>批量、布局和精度如何影响子图？</h2>
<div class="tools">
<label>子图<select id="part"></select></label>
<label>布局<select id="layout"></select></label>
<label>同步流数<select id="scan-batch"></select></label>
</div>
<p>本节单独测 ML Program 格式。设备证据中的卷积探针同时包含 NeuralNetwork 格式，文件名 fp32 表示权重保存精度。子图使用 Hush 实际权重与合成激活。batch 将流放在批次维，tile 将流排到空间维，各路分别计算。按每次调用报告时间，同形状 CPU FP32 输出为数值参考，最大绝对误差上限 2 × 10⁻⁴。</p>
<table id="scan" aria-label="单独子图测量"></table>
<p>Core ML 的设备选择和执行精度由系统、算子和模型格式共同决定。表中精度表示导出设置，设备使用权限取自实际配置。缺失读数显示为横线。</p>
</section>
</main><script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id);
const put=(id,text)=>el(id).textContent=text;
const fmt=(v,n=2)=>Number.isFinite(v)?v.toLocaleString('zh-CN',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const err=v=>Number.isFinite(v)?v.toExponential(2):'—';
const rate=(v,b)=>Number.isFinite(v)&&b>0?((v>b?'+':'')+fmt(100*(v/b-1),1)+'%'):'—';
const label=(text,note)=>({text,note}),gate=v=>({text:v===true?'通过':v===false?'未通过':'未测',cls:v===true?'pass':v===false?'fail':''});
const names={shader:'CPU 卷积 + Metal GRU',enc:'编码器卷积',dec:'ERB 解码卷积',both:'两段卷积',rnn:'五层 GRU 与投影',full:'卷积与 GRU 组合',
 enc_cpu:'编码器卷积 · CPU',dec_cpu:'ERB 解码卷积 · CPU',rnn32:'五层 GRU 与投影 · FP32',mlenc:'编码器卷积 · ML Program',
 mldec:'ERB 解码卷积 · ML Program',batch_enc:'编码器卷积 · batch',batch_dec:'ERB 解码卷积 · batch',rnn_cpu:'五层 GRU 与投影 · CPU'};
const units={cpuOnly:'仅 CPU',cpuAndNeuralEngine:'CPU 与 ANE',cpuAndGPU:'CPU 与 GPU',all:'所有设备',cpu:'仅 CPU',ane:'CPU 与 ANE',gpu:'CPU 与 GPU'};
const parts={stem:'首层卷积',enc:'编码器卷积',dec:'ERB 解码卷积',recurrent:'五层 GRU 与投影'};
const metrics={cpu_ms_per_audio_s:'CPU ms / 音频秒',wall_us:'整批耗时 µs',ready_p99_ms:'就绪 P99 ms'};
function options(id,items,initial){
 const select=el(id);select.replaceChildren();
 for(const [value,text] of items)select.add(new Option(text,value));
 const target=String(initial);
 if([...select.options].some(o=>o.value===target))select.value=target;
}
function table(id,labels,rows,ref=false){
 const tbl=el(id);tbl.replaceChildren();
 const head=tbl.createTHead().insertRow(),body=tbl.createTBody();
 for(const l of labels){const col=document.createElement('th');col.scope='col';col.textContent=l;head.append(col)}
 rows.forEach((items,i)=>{
  const row=body.insertRow();
  if(ref&&i===0)row.className='ref';
  if(items.at(-1)?.cls==='fail')row.className='excluded';
  items.forEach((v,k)=>{
   const c=row.insertCell();c.dataset.label=labels[k];
   if(v&&typeof v==='object'){
    c.textContent=v.text;c.className=v.cls||'';
    if(v.note){const note=document.createElement('small');note.textContent=v.note;c.append(note)}
    if(v.cls==='bar'){const bar=document.createElement('i');bar.style.width=v.percent+'%';c.append(bar)}
   }else c.textContent=v;
  });
 });
}
function refresh(){
 const paced=el('cadence').value==='paced',n=el('batch').value;
 const raw=data[el('cadence').value][n],base=raw.find(r=>r.path==='shader');
 const rows=[base,...raw.filter(r=>r.path!=='shader')];
 const key=el('metric').value,fields=Object.keys(metrics).filter(k=>paced||k!=='ready_p99_ms');
 const max=Math.max(1e-9,...rows.map(r=>r[key]||0));
 put('cpu',fmt(base.cpu_ms_per_audio_s)+' ms/s');
 put('qualified',rows.filter(r=>r.passed).length+' / '+rows.length);
 put('deadline',paced?fmt(base.ready_p99_ms)+' ms':'未测');
 const scope=n+' 路同步 · '+el('cadence').selectedOptions[0].text;
 put('scope',scope);put('errorscope',scope);
 const choices=rows.slice(1).filter(r=>r.passed&&Number.isFinite(r[key])&&(!paced||r.late_frames===0));
 const better=choices.filter(r=>r[key]<base[key]);
 put('reading',better.length?better.length+' 项替换方案通过本组检查且所选耗时更低，仍需评估跨批量稳定性。':
     choices.length?'本组通过检查的替换方案中，所选耗时均未低于基准。':
     '当前没有替换方案同时满足精度要求'+(paced?'和零超时。':'。'));
 const shown=[key,...fields.filter(k=>k!==key)];
 table('performance',['执行路径',metrics[key],'相对基准',...shown.slice(1).map(k=>metrics[k]),...(paced?['超时帧']:[]),'精度'],
   rows.map(r=>[label(names[r.path]||r.path,r.path),{text:fmt(r[key]),cls:'bar',percent:100*r[key]/max},
    rate(r[key],base[key]),...shown.slice(1).map(k=>fmt(r[k])),...(paced?[fmt(r.late_frames,0)]:[]),gate(r.passed)]),true);
 table('accuracy',['执行路径','五层历史','投影输出','保护前音频','保护后音频','精度'],
   rows.map(r=>[label(names[r.path]||r.path,r.path),...['state','projection','raw','protected'].map((k,i)=>
     ({text:err(r[k]),cls:r[k]>(i<2?2e-4:5e-5)?'fail':''})),gate(r.passed)]),true);
}
function controls(){
 const mode=el('cadence').value,groups=data[mode],n=el('batch').value||'32';
 options('batch',Object.keys(groups).map(k=>[k,k+' 路']),n);
 options('metric',Object.entries(metrics).filter(([k])=>mode==='paced'||k!=='ready_p99_ms'),el('metric').value);
 refresh();
}
function independent(name){
 if(name==='idle')return '空闲';
 if(name==='metal')return '仅 Metal 五层 GRU';
 const [unit,kind]=name.split('_');
 const names={solo:'仅卷积',serial:'串行',overlap:'重叠提交',stress:'GPU 持续施压'};
 return (units[unit]||unit)+' · '+(names[kind]||kind);
}
function placement(r){
 const match=/^(.*)-(cpu|gpu|ane)$/.exec(r.path);
 return match?label(match[1],units[match[2]]):r.path==='idle'?'空闲':r.path;
}
put('device',data.device+'　·　macOS '+data.os);
table('soak',['执行路径','整批 µs','CPU ms / 音频秒','就绪 P99 ms','ANE mW','五层状态误差','保护前误差','精度'],
 data.soak.map(r=>[names[r.path],fmt(r.wall_us),fmt(r.cpu_ms_per_audio_s,3),fmt(r.ready_p99_ms),fmt(r.ane_mw),err(r.state),err(r.raw),gate(r.passed)]),true);
table('placement',['探针与许可','设备计划','每次 µs','CPU µs','ANE mW','GPU mW'],
 data.placement.map(r=>[placement(r),r.plan||'—',fmt(r.wall_us),fmt(r.cpu_us),fmt(r.ane_mw),fmt(r.gpu_mw)]));
table('dual',['组合','每次 µs','P99 µs','CPU µs','ANE mW','GPU mW'],
 data.dual.map(r=>[label(independent(r.path),r.path),fmt(r.wall_us),fmt(r.p99_us),fmt(r.cpu_us),fmt(r.ane_mw),fmt(r.gpu_mw)]));
const paired=['cpu','ane','gpu'].map(k=>{
 const a=data.dual.find(r=>r.path===k+'_serial'),b=data.dual.find(r=>r.path===k+'_overlap');
 return a?.wall_us>0&&b?.wall_us>0?units[k]+' 用时变化 '+rate(b.wall_us,a.wall_us):'';
}).filter(Boolean);
put('overlap','相对各自串行组合，'+paired.join('，')+'。负值表示缩短。');
function unique(k,rows){return [...new Set(rows.map(r=>r[k]))]}
const scans=data.scan;
function refreshScan(){
 const part=el('part').value,layout=el('layout').value;
 const selected=scans.filter(r=>r.part===part&&r.layout===layout);
 options('scan-batch',unique('batch',selected).sort((a,b)=>a-b).map(n=>[n,n+' 路']),el('scan-batch').value||'32');
 scanRows();
}
function layouts(){
 const selected=scans.filter(r=>r.part===el('part').value);
 options('layout',unique('layout',selected).map(s=>[s,s]),el('layout').value||'tile');
 refreshScan();
}
function scanRows(){
 const n=el('scan-batch').value;
 const rows=scans.filter(r=>r.part===el('part').value&&r.layout===el('layout').value&&String(r.batch)===n);
 table('scan',['导出精度','设备许可','每次 µs','CPU µs','最大绝对误差','精度'],
 rows.map(r=>[r.precision,units[r.units]||r.units,fmt(r.wall_us),fmt(r.cpu_us),err(r.error),gate(r.passed)]));
}
options('part',unique('part',scans).map(p=>[p,parts[p]||p]),'enc');
el('cadence').onchange=controls;
el('batch').onchange=el('metric').onchange=refresh;
el('part').onchange=layouts;el('layout').onchange=refreshScan;el('scan-batch').onchange=scanRows;
controls();layouts();
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.summary.resolve():
        parser.error("summary and output must differ")
    decoded = json.loads(args.summary.read_text(encoding="utf-8"))
    args.output.write_text(render(decoded), encoding="utf-8")
