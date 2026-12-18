"""Build one offline Shader/TensorOps report from six verified runs."""
import argparse
import gzip
import json
from pathlib import Path

if __package__:
    from .verify_cooperation import report
else:
    from verify_cooperation import report


def render(folder):
    summary=report(folder)
    # Attribute a transition to the completion window and actual width of
    # the destination batch. CPU work leaves the last GPU plan unchanged.
    for mode in ("auto","shader"):
        for phase in [summary["whole"],*summary["stages"],*summary["widths"].values()]:
            if phase[mode] is not None:
                phase[mode]["switches"]=0
        for i in (1,2,3):
            with gzip.open(folder/f"{i}-{mode}.json.gz","rt") as file:
                trial=json.load(file)
            previous=None
            cursor=0
            for k,stage in enumerate(trial["stages"]):
                stop=cursor+stage["gpu_batches"]+stage["cpu_batches"]
                for batch in trial["batches"][cursor:stop]:
                    width,plan=batch[1:3]
                    if plan=="cpu":
                        continue
                    if previous and previous!=plan:
                        for phase in (summary["whole"],summary["stages"][k],summary["widths"][str(width)]):
                            phase[mode]["switches"]+=1
                    previous=plan
                cursor=stop
    data=json.dumps(summary,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    return PAGE.replace("__DATA__",data.replace("<","\\u003c"))


PAGE=r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';connect-src 'none';base-uri 'none';form-action 'none'">
<title>声流 Runtime · GPU 协同实测</title>
<style>
:root{--bg:#09131f;--panel:#101f30;--ink:#eff6fe;--sub:#adc4da;--line:#31485e;--jade:#6ce0b9;--blue:#91bcff;--gold:#ffc376;--grey:#8293a4}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1230px,94%);margin:auto;padding:26px 0 50px}
header,.row,label,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.row{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:14px}
header b{font-size:19px;color:var(--jade)}svg{vertical-align:middle;width:36px;margin-right:8px}
h1,h2,p{margin:0}h1{margin:21px 0 8px;font-size:clamp(26px,3.5vw,40px);line-height:1.27;letter-spacing:-.03em}h2{font-size:19px}
p,label,small,th,.legend{font-size:14px;color:var(--sub)}p{margin:9px 0}#delta,#widthDelta{font-size:16px;color:var(--ink)}
section{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 22px;margin-top:15px}
select,button{color:var(--ink);background:var(--bg);font:inherit;min-height:42px;padding:0 10px;border-radius:8px;border:1px solid var(--line);cursor:pointer;max-width:100%}
:is(select,button):focus-visible{outline:3px solid var(--gold);outline-offset:2px}
.legend{gap:16px;margin:14px 0 5px}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}
#timeline{display:grid;grid-template-columns:repeat(18,minmax(0,1fr));gap:4px;margin-top:12px}
#timeline button{display:flex;align-items:center;flex-direction:column;gap:5px;padding:6px 1px}
button[aria-pressed=true]{border-color:var(--jade);background:#143332}
#timeline b{font-size:14px}#timeline small{font-size:12px}
.track{height:84px;width:60%;display:flex;flex-direction:column-reverse;border-radius:4px;overflow:hidden}
table{width:100%;border-collapse:collapse;font-size:15px;margin:12px 0}
th,td{padding:10px 6px;text-align:right;border-bottom:1px solid var(--line);font-weight:400}
td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600;color:var(--blue)}
tbody tr:first-child td:first-child{color:var(--jade)}
@media(max-width:1000px){
 #timeline{grid-template-columns:repeat(9,minmax(0,1fr))}.track{height:48px}
 section{padding:14px}table,tbody{display:block}thead{display:none}
 tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;padding:12px 0;border-bottom:1px solid var(--line)}
 td,td:first-child{display:block;text-align:left;border:0;padding:0}
 td:first-child{grid-column:1/-1}td:not(:first-child)::before{content:attr(data-label);display:block;font-size:12px;color:var(--sub)}
}
@media(max-width:560px){#timeline{grid-template-columns:repeat(6,minmax(0,1fr))}tr{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head>
<body><main>
<header><b><svg viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M2 16v4m8-11v18m8-24v30m8-22v14m8-18v22m8-14v6"/></svg>声流 Runtime</b><small id="device"></small></header>
<h1>Hush 从 1 路升到 128 路，再减回单路</h1>
<p id="intro"></p>
<p>同一条独立音频流跨阶段延续历史。自动调度可由融合 Shader 执行，或把五层 GRU 的矩阵交给 FP32 TensorOps，再独立决定是否交给它计算末端投影。门控、激活和状态更新始终由 Shader 完成。对照组禁用 TensorOps，均允许 CPU 接管。</p>
<section>
<div class="row"><h2>各阶段实际执行计划</h2><label>负载阶段<select id="stage"><option value="-1">全程</option></select></label></div>
<div id="legend" class="legend"></div><div id="timeline" aria-label="自动调度各阶段的批次构成"></div>
<p>上方数字为阶段序号，下方为同时活跃的流数。色带按该阶段实际完成的批次数分配高度。选择阶段查看成对实测，再次点击可回到全程。</p>
<h2 id="scope"></h2><p id="delta" role="status"></p>
<table id="comparison" aria-label="CPU 与音频交付"></table>
<table id="dispatch" aria-label="批次与 GPU 计划切换"></table>
<p id="quality"></p>
<p>时间与吞吐为三轮中位数，计数为三轮合计。CPU 时间除以各路输入音频总秒数，包含驱动、准备和提交计算及交付开销。GPU 时间为窗口内所有 GPU 命令用时之和。设备计数按完成时刻归属，音频按输入释放时刻归属，包括跨阶段完成和最后排空的工作。</p>
</section>
<section>
<div class="row"><h2>相同实际批量下的执行成本</h2><label>每批就绪流数<select id="width"></select></label></div>
<p id="widthDelta" role="status"></p>
<table id="actual" aria-label="按实际提交宽度比较"></table>
<p>本表覆盖全程。按批次编号去重，每个编号的实际参与流数须与记录宽度一致。GPU 列统计每条 GPU 命令的平均用时，执行列统计每批墙钟均值，含 CPU 接管。就绪 P99 使用这个宽度实际产出的音频帧。先按轮次计算，再取中位数。空白样本显示为横线，两组都覆盖三轮时才计算变化比例。</p>
</section>
<section>
<h2>如何读数</h2>
<p>一次切换表示同一轮前后两次 GPU 提交使用不同的执行计划。中间的 CPU 批次不改变上一次 GPU 计划，切换归入新计划所在的窗口及批宽。首次提交不计切换。</p>
<p>每路每 10 ms 送入 160 个采样，软件就绪预算 30 ms。模型首步只建立历史，最后增加一次排尾。超时交付对齐原声。就绪时间包含一帧分析延迟，软件取帧还要等待期限。本次同步送帧会形成较宽的批次，结论仅适用于本次负载和设备。</p>
</section></main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id),d=JSON.parse(el('data').textContent);
const put=(id,text)=>el(id).textContent=text;
const fmt=(v,n=2)=>Number.isFinite(v)?v.toLocaleString('zh-CN',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const count=v=>fmt(v,0),modes=['auto','shader'],group=['自动协同','仅 Shader 对照'];
const plans=[['shader','融合 Shader','blue'],['tensor_gru','TensorOps 计算 GRU 矩阵','jade'],['tensor_full','TensorOps 计算 GRU 矩阵与末端投影','gold'],['cpu','CPU','grey']];
const change=(row,k)=>{const x=row.change_pct[k];return Number.isFinite(x)?(x>0?'+':'')+fmt(x)+'%':'—'};
function table(id,labels,items){
 const t=el(id);t.replaceChildren();
 const header=t.createTHead().insertRow(),body=t.createTBody();
 for(const label of labels){const cell=document.createElement('th');cell.scope='col';cell.textContent=label;header.append(cell)}
 items.forEach((values,j)=>{
  const row=body.insertRow();
  [group[j],...values].forEach((v,i)=>{const c=row.insertCell();c.dataset.label=labels[i];c.textContent=v});
 });
}
put('device',d.device+'　·　macOS '+d.os+'　·　FP32');
put('intro','同一组输入，自动协同和仅 Shader 各 3 轮。每阶段 '+d.ticks+' 帧 / 路，最大批量 128，推理工作线程 1 个。');
for(const [key,name,color] of plans){
 const label=document.createElement('span'),icon=document.createElement('i');icon.style.background='var(--'+color+')';label.append(icon,name);el('legend').append(label);
}
for(const s of d.stages){
 const i=String(s.stage+1).padStart(2,'0'),n=s.streams;
 el('stage').add(new Option(i+' · '+n+' 路',s.stage));
 const btn=document.createElement('button'),top=document.createElement('small'),bar=document.createElement('span'),bottom=document.createElement('b');
 top.textContent=i;bottom.textContent=n;bar.className='track';
 const text=[i+' · '+n+' 路'];
 for(const [key,name,color] of plans){
  const num=s.auto[key+'_batches'],part=document.createElement('i');
  part.style.height=(100*num/Math.max(1,s.auto.cpu_batches+s.auto.gpu_batches))+'%';
  part.style.background='var(--'+color+')';bar.append(part);text.push(name+' '+count(num)+' 批');
 }
 btn.append(top,bar,bottom);btn.title=text.join(' · ');btn.setAttribute('aria-label',btn.title);
 btn.onclick=()=>{el('stage').value=String(+el('stage').value===s.stage?-1:s.stage);refresh()};
 el('timeline').append(btn);
}
function refresh(){
 const index=+el('stage').value,r=index<0?d.whole:d.stages[index];
 [...el('timeline').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
 put('scope',index<0?'全程 · 18 个阶段':'阶段 '+(index+1)+' · '+r.streams+' 路');
 put('delta','自动协同相对仅 Shader 的变化　CPU 用时 '+change(r,'cpu_ms_per_audio_s')+'　GPU 用时 '+change(r,'gpu_us')+'　就绪 P99 '+change(r,'ready_p99_ms')+'。负值表示耗时减少。');
 table('comparison',['执行方式','CPU ms / 音频秒','就绪 P99 ms','最慢一路 P99 ms','取帧 P99 ms','按时帧 / 秒','回退帧','缺失帧'],
 modes.map(k=>{const x=r[k];return [fmt(x.cpu_ms_per_audio_s,3),fmt(x.ready_p99_ms),fmt(x.max_stream_p99_ms),fmt(x.read_p99_ms),fmt(x.goodput_fps),count(x.fallback),count(x.missing)]}));
 table('dispatch',['执行方式','GPU 总计 ms','Shader 批','GRU 批','GRU + 投影批','CPU 批','GPU 计划切换次数'],
 modes.map(k=>{const x=r[k];return [fmt(x.gpu_us/1000,3),count(x.shader_batches),count(x.tensor_gru_batches),count(x.tensor_full_batches),count(x.cpu_batches),count(x.switches)]}));
 put('quality','两组最大音频绝对误差分别为 '+r.auto.max_abs_error.toExponential(2)+' 和 '+r.shader.max_abs_error.toExponential(2)+'，验收门槛 5 × 10⁻⁵。');
}
for(const w of Object.keys(d.widths))el('width').add(new Option(w+' 路',w));
if(d.widths['64'])el('width').value='64';
function actual(){
 const w=el('width').value,r=d.widths[w];
 put('widthDelta','实际 '+w+' 路合批，GPU 每批用时变化 '+change(r,'gpu_us')+'，每批执行耗时变化 '+change(r,'execution_us')+'，就绪 P99 变化 '+change(r,'ready_p99_ms')+'。');
 table('actual',['执行方式','轮数','每次 GPU µs','每批执行 µs','就绪 P99 ms','Shader 批','GRU 批','GRU + 投影批','CPU 批','切换次数'],
 modes.map(k=>{const x=r[k];return x?[x.rounds,fmt(x.gpu_us),fmt(x.execution_us),fmt(x.ready_p99_ms),...plans.map(([id])=>count(x.plan_batches[id]||0)),count(x.switches)]:Array(9).fill('—')}));
}
el('stage').onchange=refresh;el('width').onchange=actual;refresh();actual();
</script></body></html>'''


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.write_text(render(args.directory),encoding="utf-8")
