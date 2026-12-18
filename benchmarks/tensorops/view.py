"""Generate an offline view of an audited Hush TensorOps summary."""
import argparse
import json
from pathlib import Path


def render(summary):
    for mode, required in (("paced", {"shader","out_split","df_split","gru_split","all_split","enc_erb_split"}),
                           ("hot", {"shader","out_half","gru_half","all_half"})):
        for n in [1,8,16,32,64,128]:
            rows = summary[mode][str(n)]
            if not required.issubset(r["path"] for r in rows):
                raise ValueError(f"incomplete {mode} experiment at {n} streams")
    if not summary["sweep"]:
        raise ValueError("missing matrix measurements")
    data = json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__SUMMARY__", data.replace("<", "\\u003c"))


PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';base-uri 'none';form-action 'none'">
<title>声流 Runtime · Hush 与 Metal TensorOps</title>
<style>
:root{--bg:#09131f;--panel:#101f30;--ink:#eef5fc;--sub:#b4c7db;--line:#30465b;--jade:#6ce0b9;--blue:#98c1ff;--amber:#ffca80}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;margin:0}
main{width:min(1220px,94%);margin:auto;padding:24px 0 40px}
header,.row,.tools,label{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.row{justify-content:space-between}header{border-bottom:1px solid var(--line);padding-bottom:14px}
header b{font-size:19px;color:var(--jade)}svg{width:36px;margin-right:9px;vertical-align:middle}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3.6vw,41px);line-height:1.3;letter-spacing:-.03em;margin-top:22px}
h2{font-size:19px}p,label,th,small{font-size:14px;color:var(--sub)}p{margin:8px 0}
section{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 22px;margin-top:15px}
.tools{margin:16px 0}label{gap:6px;max-width:100%}select,button{background:#0b1928;color:var(--ink);font:inherit;min-height:42px;padding:0 10px;max-width:100%;border:1px solid var(--line);border-radius:8px;cursor:pointer}
:is(select,button):focus-visible{outline:3px solid var(--amber);outline-offset:3px}
table{width:100%;border-collapse:collapse;font-size:15px;margin:12px 0}
th,td{padding:11px 5px;text-align:right;border-bottom:1px solid var(--line);font-weight:400}
td:first-child,th:first-child{text-align:left}
td:first-child{font-weight:550;color:var(--blue)}
tr.ref td:first-child,.pass{color:var(--jade)}.fail{color:var(--amber)}
td.bar{width:20%;font-weight:600}i{display:block;height:5px;border-radius:4px;background:var(--blue);margin:5px 0 0 auto}
tr.ref i{background:var(--jade)}#delta{font-size:16px;color:var(--ink)}
#widths{display:flex;gap:6px;flex-wrap:wrap;margin:12px 0}
#widths button{flex:1 1 104px;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:8px 4px;font-size:14px}
#widths button[aria-pressed=true]{border-color:var(--jade);background:#133537}
@media(max-width:900px){
 section{padding:14px}table,tbody{display:block}thead{display:none}
 tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;padding:12px 0;border-bottom:1px solid var(--line)}
 td,td:first-child{display:block;text-align:left;border:0;padding:0}
 td:first-child{grid-column:1/-1}td:not(:first-child)::before{content:attr(data-label);display:block;font-size:12px;color:var(--sub)}
 td.bar{width:100%}i{margin-left:0}
}
@media(max-width:510px){tr{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body><main>
<header><b><svg viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M2 16v4m8-11v18m8-24v30m8-22v14m8-18v22m8-14v6"/></svg>声流 Runtime</b><small id="device"></small></header>
<h1>Hush 哪些计算适合交给 TensorOps？</h1>
<p>每 10 ms 同时送入一批独立音频流。基准由 FP32 Metal Shader 执行五层 GRU 和投影。实验将不同位置的矩阵乘法交给 Metal 4 TensorOps，门控、激活和状态更新仍由 Shader 执行。每批只提交一个命令缓冲区。</p>
<section>
<div class="row"><h2>原生 FP32 · 矩阵乘法放在哪一层</h2><label>实际批量<select id="fp-batch"></select></label></div>
<p id="fp-conclusion"></p>
<h2>先看 GRU，再看末端投影</h2>
<p id="panel-note"></p>
<table id="placement" aria-label="逐轮整批耗时节省"></table>
<p>每列给出同轮对照节省的整批微秒数。正数表示加快，负数表示变慢。第二行只比较在 GRU 已采用 TensorOps 后，再替换末端投影的增量。实际选路还要检查精度、剩余时间和 CPU 成本。</p>
<table id="float" aria-label="原生 FP32 交叉对照"></table>
<p id="fp-observed"></p>
<p>输入和权重均采用 FP32，包含布局转换及同步。每档四轮，轮换先后顺序。GPU 用时来自 Metal 命令缓冲区，反映整批 GPU 工作，无法据此确定专用矩阵单元的利用率。</p>
<h2>批量与整链耗时</h2>
<table id="scaling" aria-label="FP32 交叉点"></table>
<p>整链耗时从开始处理本批到增强结果就绪。就绪 P99 另含分析延迟和调度抖动。正百分比表示耗时增加。</p>
</section>
<section><h2>FP16 高低位补偿 · 替换位置对照</h2>
<div class="tools">
<label>同步流数<select id="batch"></select></label>
<label>条形图指标<select id="metric">
<option value="cpu_ms_per_audio_s">CPU 毫秒 / 音频秒</option>
<option value="gpu_us">GPU 每批 µs</option>
<option value="wall_us">整链每批 µs</option>
<option value="ready_p99_ms">就绪 P99 ms</option>
</select></label>
</div>
<div class="row"><h2 id="scope"></h2><small id="coverage"></small></div>
<p id="delta" role="status"></p>
<p id="contrast"></p>
<table id="performance" aria-label="同步批次的整链表现"></table>
<p>条越短耗时越少，百分比为所选指标相对 Shader 的变化。各轮平均耗时和就绪 P99 跨轮取中位数，超时为各轮合计。CPU 时间含驱动、前后处理和排尾，除以各路音频秒数之和。GPU 时间取自命令缓冲区。整链每批耗时从开始处理到输出就绪，含提交与等待。</p>
<p>就绪 P99 从对应输入的计划时刻算起，含一帧分析延迟。超时指超过 30 ms 的音频帧，批内各路共用就绪时刻。数据来自同步回放，独立错峰到达时的实际合批大小可能更小。</p>
</section>
<section>
<div class="row"><h2>数值与跨帧状态</h2><small id="acc-scope"></small></div>
<p>补偿方案把输入和权重各拆为两个 FP16 分量，计算四个部分积后以 FP32 合并。每个 32 列面板容纳 16 路音频，末尾补零只用于计算。</p>
<table id="accuracy" aria-label="逐项最大绝对误差"></table>
<p>状态和投影与 FP32 Shader 对照，最大绝对误差上限 2 × 10⁻⁴。主讲保护前后的音频分别与单路 NEON CPU 参考对照，上限 5 × 10⁻⁵。</p>
</section>
<section>
<div class="row"><h2>不做高低位补偿会怎样？</h2><label>连续运行<select id="hot-batch"></select></label></div>
<p>直接使用 FP16 输入和权重，保留 FP32 累加。这里连续执行相同片段，不按 10 ms 等待。未通过数值门槛的方案仅供诊断。</p>
<table id="half" aria-label="直接使用半精度的性能与误差"></table>
</section>
<section>
<h2>单独测矩阵乘法</h2>
<p>除大矩阵对照外，采用 Hush 实际权重和合成输入。嵌入模型后还需要处理布局、批次补齐、状态更新和同步。以下单算子时间按中位数计。</p>
<div class="tools"><label>矩阵<select id="op"></select></label><label>批量<select id="width"></select></label></div>
<div id="widths" role="group" aria-label="选择批量，对比 GPU 时间"></div>
<p id="matrix-scope"></p>
<table id="sweep" aria-label="单独矩阵性能"></table>
<p>预打包组使用已转换的输入，含转换组计入输入转换和输出布局恢复。两种 TensorOps 都使用 FP16 输入和权重，FP32 累加。原值误差对照未舍入的输入，同精度误差对照转换到相同精度的输入，参考均采用 FP64 计算。</p>
</section></main>
<script id="data" type="application/json">__SUMMARY__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id);
const put=(id,text)=>el(id).textContent=text;
const fmt=(x,n=2)=>x==null?'—':x.toLocaleString('zh-CN',{minimumFractionDigits:n,maximumFractionDigits:n});
const err=x=>x==null?'—':x.toExponential(2);
const delta=(x,b)=>b>0?((x>b?'+':'')+fmt((x/b-1)*100,1)+'%'):'—';
const labels={shader:'Shader 基准',out_split:'末端投影',df_split:'DF 三层 GRU',gru_split:'全部五层 GRU',all_split:'五层 GRU 和末端投影',enc_erb_split:'编码器与 ERB 两层 GRU',out_half:'末端投影',gru_half:'全部五层 GRU',all_half:'五层 GRU 和末端投影'};
const names={accelerate_fp32:'Accelerate · FP32',shader_fp32:'Shader · FP32',shader_fp16:'Shader · FP16',tensor_fp16:'TensorOps · 预打包',tensor_fp16_io:'TensorOps · 含转换'};
const ops={'df.38.W':'DF 输入矩阵 W','df.38.R':'DF 循环矩阵 R','df.73':'DF 末端投影','enc.108':'编码器输入','enc.146':'编码器输出','synthetic_square':'合成大矩阵'};
function options(id,items,current){
 const box=el(id);box.replaceChildren();
 for(const [key,text] of items)box.add(new Option(text,key));
 box.value=current;
}
function table(id,heads,rows){
 const t=el(id);t.replaceChildren();
 const header=t.createTHead().insertRow(),b=t.createTBody();
 for(const name of heads){const h=document.createElement('th');h.textContent=name;h.scope='col';header.append(h)}
 rows.forEach((cols,j)=>{
  const tr=b.insertRow();if(!j)tr.className='ref';
  cols.forEach((v,i)=>{
   const cell=tr.insertCell();cell.dataset.label=heads[i];
   if(typeof v==='object'){
    cell.textContent=v.text;cell.className=v.cls;
    if(v.cls==='bar'){const bar=document.createElement('i');bar.style.width=v.width+'%';cell.append(bar)}
   }else cell.textContent=v;
  });
 });
}
const gate=r=>({text:r.passed?'通过':'未通过',cls:r.passed?'pass':'fail'});
const tests=D['float-paced'],fs=['Shader 基准','仅末端投影','五层 GRU 矩阵','五层 GRU 与末端投影'];
options('fp-batch',Object.keys(tests).map(n=>[n,n+' 路']),'64');
function native(){
 const n=el('fp-batch').value,rows=tests[n],b=rows[0],a=rows[3];
 put('fp-conclusion',n+' 路同步，五层 GRU 与末端投影均使用 TensorOps 时，GPU 用时变化 '+delta(a.gpu_us,b.gpu_us)+'，整链批耗时变化 '+delta(a.wall_us,b.wall_us)+'，CPU 时间变化 '+delta(a.cpu_ms_per_audio_s,b.cpu_ms_per_audio_s)+'。');
 put('panel-note',n+' 路输入按 '+rows[2].padded_columns+' 列计算，补齐 '+(rows[2].padded_columns-Number(n))+' 列。列数按 32 向上取整。');
 table('placement',['替换环节','第 1 轮 µs','第 2 轮 µs','第 3 轮 µs','第 4 轮 µs','加快轮次'],rows.slice(2).map((r,i)=>{
    const saved=r.wall_saved_us_by_round;
    return [i?'再加末端投影':'仅改五层 GRU',...saved.map(x=>fmt(x,1)),saved.filter(x=>x>0).length+' / '+saved.length];
 }));
 table('float',['执行方式','GPU µs','整链 µs','CPU ms / 音频秒','就绪 P99 ms','超时帧','精度'],rows.map((r,i)=>[fs[i],fmt(r.gpu_us),fmt(r.wall_us),fmt(r.cpu_ms_per_audio_s,3),fmt(r.ready_p99_ms),String(r.late_frames),gate(r)]));
}
if(D.observed)put('fp-observed','已有 1→64→1 路错峰测试的三轮记录中，'+fmt(D.observed.gpu_batches,0)+' 批 GPU 工作最大实际批量为 '+D.observed.max+'。分配设备时，应查看能同时提交的就绪帧数。');
table('scaling',['同步流数','Shader µs','TensorOps µs','整链变化','GPU 变化','CPU 变化'],Object.entries(tests).map(([n,r])=>[n+' 路',fmt(r[0].wall_us),fmt(r[3].wall_us),delta(r[3].wall_us,r[0].wall_us),delta(r[3].gpu_us,r[0].gpu_us),delta(r[3].cpu_ms_per_audio_s,r[0].cpu_ms_per_audio_s)]));
el('fp-batch').onchange=native;native();
const paced=['shader','out_split','enc_erb_split','df_split','gru_split','all_split'];
const raw=['shader','out_half','gru_half','all_half'];
const ordered=(items,order)=>order.map(k=>items.find(r=>r.path===k));
put('device',D.device+'　·　macOS '+D.os+'　·　Metal 4');
for(const [id,src] of [['batch',D.paced],['hot-batch',D.hot]])options(id,Object.keys(src).map(n=>[n,n+' 路']),'32');
function update(){
 const n=el('batch').value, rows=ordered(D.paced[n],paced), base=rows[0];
 const k=el('metric').value, title=el('metric').selectedOptions[0].text;
 const best=rows.filter(r=>r.passed&&r.late_frames===0).sort((a,b)=>a[k]-b[k])[0];
 const max=Math.max(...rows.map(r=>r[k]),1e-9);
 put('scope',n+' 路同步 · 整链表现');
 put('coverage',base.rounds+' 轮 · 每轮 '+base.ticks+' 批有效音频');
 const unit=k==='cpu_ms_per_audio_s'?' ms / 音频秒':k==='ready_p99_ms'?' ms':' µs';
 put('delta',best?('在精度通过且没有超时的方案中，'+labels[best.path]+' 的所选耗时最低，为 '+fmt(best[k])+unit+'。'):'本档没有同时通过精度和零超时要求的方案。');
 const all=rows.find(r=>r.path==='all_split');
 put('contrast','把五层 GRU 和末端投影的矩阵计算都交给 TensorOps 后，相对 Shader 基准，GPU 时间变化 '+delta(all.gpu_us,base.gpu_us)+'，整链每批耗时变化 '+delta(all.wall_us,base.wall_us)+'，CPU 时间变化 '+delta(all.cpu_ms_per_audio_s,base.cpu_ms_per_audio_s)+'。');
 const units={gpu_us:'GPU 每批 µs',wall_us:'整链每批 µs',cpu_ms_per_audio_s:'CPU ms / 音频秒',ready_p99_ms:'就绪 P99 ms'};
 const others=Object.keys(units).filter(field=>field!==k);
 table('performance',['替换位置',title,'相对基准',...others.map(f=>units[f]),'超时帧','精度'],
  rows.map(r=>[labels[r.path],{text:fmt(r[k]),width:r[k]/max*100,cls:'bar'},r===base?'基准':delta(r[k],base[k]),...others.map(f=>fmt(r[f])),fmt(r.late_frames,0),gate(r)]));
 put('acc-scope',n+' 路 · 最大绝对误差');
 table('accuracy',['替换位置','计算列数','五层状态','投影输出','重建音频','保护后音频','精度'],
  rows.map(r=>[labels[r.path],r.path==='shader'?'—':fmt(r.padded_columns,0),err(r.max_state),err(r.max_projection),err(r.max_pcm),err(r.max_protected),gate(r)]));
}
function updateHalf(){
 const rows=ordered(D.hot[el('hot-batch').value],raw);
 table('half',['替换位置','GPU 每批 µs','CPU ms / 音频秒','五层状态误差','投影误差','音频误差','保护后误差','精度'],
 rows.map(r=>[labels[r.path],fmt(r.gpu_us),fmt(r.cpu_ms_per_audio_s),err(r.max_state),err(r.max_projection),err(r.max_pcm),err(r.max_protected),gate(r)]));
}
const shapes=new Map(D.sweep.map(s=>[s.op,ops[s.op]+' · '+s.k+' → '+s.m]));
options('op',shapes,shapes.has('df.38.W')?'df.38.W':shapes.keys().next().value);
const matrixRows=()=>D.sweep.filter(s=>s.op===el('op').value).sort((a,b)=>a.batch-b.batch);
function selectOp(){
 const rows=matrixRows();
 options('width',rows.map(r=>[r.batch,String(r.batch)]),rows.some(r=>r.batch===32)?32:rows[0].batch);
 updateSweep();
}
function updateSweep(){
 const rows=matrixRows(),r=rows.find(s=>s.batch===+el('width').value);
 const widths=el('widths');widths.replaceChildren();
 for(const s of rows){
  const base=s.methods.find(m=>m.method==='shader_fp32'),test=s.methods.find(m=>m.method==='tensor_fp16_io');
  const button=document.createElement('button'),title=document.createElement('span'),value=document.createElement('b');
  title.textContent='批量 '+s.batch;
  value.textContent=delta(test.gpu_p50_us,base.gpu_p50_us);
  button.append(title,value);button.setAttribute('aria-pressed',String(s===r));
  button.onclick=()=>{el('width').value=String(s.batch);updateSweep();widths.children[rows.indexOf(s)].focus()};
  widths.append(button);
 }
 put('matrix-scope','上方百分比为含转换 TensorOps 相对 FP32 Shader 的 GPU 时间变化。当前有效批量 '+r.batch+'，TensorOps 计算列数 '+r.padded_batch+'。负值表示节省 GPU 时间。');
 table('sweep',['计算方式','GPU 每批 µs','提交到完成 µs','进程 CPU µs','原值误差','同精度误差'],
 r.methods.map(m=>[names[m.method],fmt(m.gpu_p50_us),fmt(m.wall_p50_us),fmt(m.cpu_p50_us),err(m.fp32_max_abs),err(m.matched_input_max_abs)]));
}
el('batch').onchange=el('metric').onchange=update;
el('hot-batch').onchange=updateHalf;
el('op').onchange=selectOp;el('width').onchange=updateSweep;
update();updateHalf();selectOp();
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.summary.resolve() == args.output.resolve():
        parser.error("input and output must differ")
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.output.write_text(render(summary), encoding="utf-8")
