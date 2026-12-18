"""Render a verified 3-round Hush comparison as self-contained offline HTML."""
import argparse
import json
from pathlib import Path

if __package__:
    from .verify_comparison import read, verify_all
else:
    from verify_comparison import read, verify_all


ENGINES = ("voiceflow", "voiceflow_cpu", "onnxruntime", "vllm")
METRICS = """frames enhanced fallback missing enhanced_pct ready_p99_ms max_stream_p99_ms
goodput_fps cpu_ms_per_audio_s average_cpu_cores read_p99_ms longest_unenhanced max_abs_error
wall_ms gpu_steps cpu_steps""".split()


def compact(run):
    return dict(proof=run["proof"], values=[
        {k: section[k] for k in METRICS} for section in (run, *run["stages"])])


def render(folder):
    rows = []
    for i in (1, 2, 3):
        for engine in ENGINES:
            row = read(folder / f"{i}-{engine}.json.gz")
            if row["engine"] != engine:
                raise ValueError("Engine does not match filename")
            rows.append(row)
    verify_all(rows)
    first = rows[0]
    for r in rows:
        if r["engine"] == "onnxruntime" and r["proof"].get("binding", "Python") != "Python":
            raise ValueError("Expected the Python binding in the main ONNX Runtime trials")
        if (r["stage_ms"], r["os"], r["device"], r["proof"]["versions"]) != (
                first["stage_ms"], first["os"], first["device"], first["proof"]["versions"]):
            raise ValueError("Expected identical hardware, software and stage durations")

    # Keep the supplementary trials separate from the interleaved series.
    native = []
    previous_end = max(r["end_unix"] for r in rows)
    for i in (1, 2, 3):
        r = read(folder / "native" / f"{i}-onnxruntime.json.gz")
        if r["engine"] != "onnxruntime" or r["proof"].get("binding") != "C++":
            raise ValueError("Expected native ONNX Runtime execution evidence")
        if (any(r[k] != first[k] for k in ("stage_ms", "device", "os", "input_sha256"))
                or r["proof"]["versions"]["onnxruntime"] != first["proof"]["versions"]["onnxruntime"]
                or [l["input_sha256"] for l in r["lanes"]] !=
                   [l["input_sha256"] for l in first["lanes"]]):
            raise ValueError("Supplementary trial hardware, version, input or stage duration changed")
        if r["start_unix"] < previous_end:
            raise ValueError("Native trials must follow the main trials without overlap")
        previous_end = r["end_unix"]
        native.append(compact(r))
    payload = dict(chip=first["device"], os=first["os"], ms=first["stage_ms"],
                   versions=first["proof"]["versions"], native=native,
                   runs=[[compact(r) for r in rows if r["engine"] == name] for name in ENGINES])
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return HTML.replace("__VERIFIED_DATA__", content.replace("<", "\\u003c"))


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline';base-uri 'none';form-action 'none'">
<title>声流 Runtime · Hush 三方实时推理对照</title>
<style>
:root{--ink:#eef5fc;--sub:#b2c6d9;--edge:#30465b;--bg:#09131f;--panel:#101f30;--a:#6ce0b9;--b:#8bbafa;--c:#ffc170;--d:#c2a4fc}
*{box-sizing:border-box}
body{font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums;color:var(--ink);background:var(--bg);margin:0;overflow-wrap:anywhere}
main{width:min(1240px,94%);margin:auto;padding:24px 0 48px}
header,.row,.filters,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}
header{border-bottom:1px solid var(--edge);padding-bottom:15px}
header b{color:var(--a);letter-spacing:.02em;font-size:19px}
header svg{width:36px;height:30px;vertical-align:middle;margin-right:9px}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3.4vw,40px);line-height:1.3;margin:22px 0 9px}
h2{font-size:19px}p,small,label,th{color:var(--sub);font-size:14px}
p{margin:7px 0}.filters{margin:16px 0}.filters label{display:flex;align-items:center;gap:7px}
section{border:1px solid var(--edge);border-radius:14px;background:var(--panel);padding:18px 22px;margin:14px 0}
select,button{background:#0b1928;border:1px solid var(--edge);border-radius:8px;color:var(--ink);font:inherit;cursor:pointer}
select{min-height:42px;padding:0 10px;max-width:100%}
:focus-visible{outline:3px solid var(--c);outline-offset:2px}
table{width:100%;border-collapse:collapse;font-size:15px;margin:10px 0 14px}
td,th{padding:12px 5px;text-align:right;font-weight:400;vertical-align:middle;border-bottom:1px solid var(--edge)}
td:first-child,th:first-child{text-align:left}
td:first-child,.legend span{color:var(--color);font-weight:600}
td:first-child small{display:block;font-weight:400;font-size:12px}
#comparison td:nth-child(2){width:20%;font-weight:600}
meter{display:block;height:6px;width:100%;margin-top:5px;background:#22374b;border:0;border-radius:4px}
meter::-webkit-meter-bar{background:#22374b;border:0}
meter::-webkit-meter-optimum-value{background:var(--color)}
meter::-moz-meter-bar{background:var(--color)}
.legend{font-size:13px;margin:13px 0}
.legend span:before{display:inline-block;width:9px;height:9px;border-radius:2px;background:currentColor;content:"";margin-right:6px}
#timeline{display:grid;grid-template-columns:repeat(7,minmax(105px,1fr));gap:6px;overflow-x:auto;padding:5px}
#timeline button{min-width:0;font-size:14px;padding:8px}
#timeline button:hover,#timeline button[aria-pressed=true]{border-color:var(--a);background:#153637}
.plot{display:flex;gap:6%;justify-content:center;align-items:flex-end;height:114px;border-bottom:1px solid var(--edge);margin:7px 0}
.plot i{width:16%;border-radius:3px 3px 0 0;background:var(--color)}
#focus{font-size:16px;color:var(--ink);margin:5px 0 12px}
.warn{color:var(--c)}.fine{color:var(--a)}
summary{cursor:pointer;font-size:17px;font-weight:600}
#proof{color:var(--ink)}
@media(max-width:940px){
 main{width:95%;padding-top:12px}section{padding:14px}.row{gap:6px}
 thead{display:none}table,tbody{display:block}
 tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px 10px;padding:10px 0;border-bottom:1px solid var(--edge)}
 td,td:first-child{display:block;text-align:left;padding:1px 0;border:0}
 td:first-child{grid-column:1/-1}
 td:first-child small{display:inline;margin-left:9px}
 td:not(:first-child):before{content:attr(data-label);display:block;font-size:12px;color:var(--sub)}
 #comparison td:nth-child(2){width:100%}
 .filters{gap:7px}
}
@media(max-width:470px){tr{grid-template-columns:repeat(2,minmax(0,1fr))}td:first-child small{display:block;margin:0}}
</style></head>
<body><main>
<header><b><svg viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M2 16v4m8-11v18m8-24v30m8-22v14m8-18v22m8-14v6"/></svg>声流 Runtime</b><small id="device"></small></header>
<h1>历史实验 · 七阶段对照</h1>
<p>本页使用 vLLM 0.11.2 自定义 Hush 模型，结果仅适用于当时的 CPU 接入方案。</p>
<p id="intro"></p>
<div class="filters">
<label>轮次<select id="round"><option value="0">三轮汇总</option><option value="1">第 1 轮</option><option value="2">第 2 轮</option><option value="3">第 3 轮</option></select></label>
<label>负载<select id="stage"><option value="-1">全程</option></select></label>
</div>
<section>
<div class="row"><h2 id="scope">按时交付</h2><small>10 ms 一帧 · 30 ms 就绪期限</small></div>
<p id="focus" role="status"></p>
<table id="comparison" aria-label="各引擎按时增强与计算成本"></table>
<p id="aggregation"></p>
<p>回退时交付同一位置的混合原声。原声可以维持声音连续，但没有获得增强。按时增强率和有效吞吐仅计算及时完成的增强帧。</p>
</section>
<section>
<div class="row"><h2>ONNX Runtime · 两种调用方式</h2><small id="native-scope"></small></div>
<table id="native" aria-label="ONNX Runtime Python 绑定与 C++ 直接调用"></table>
<p>两组使用同一份输入、同一单步图、同一工作线程配置和 CPUExecutionProvider。C++ 直接调用 Ort::Session::Run，预先绑定输入输出 Tensor，全程没有逐批 Python 调用。</p>
<p>主测采用 Python 绑定。全部主测完成后，另跑三轮 C++ 直调。两种方式没有交错运行，轮次编号表示组内顺序。负载和温度可能变化，耗时差不能完全归因于绑定方式。</p>
</section>
<section>
<div class="row"><h2>负载从 1 路升至 64 路，再回到 1 路</h2>
<label>比较指标 <select id="metric">
<option value="enhanced_pct">按时增强率（%）</option>
<option value="cpu_ms_per_audio_s">CPU 毫秒 / 音频秒</option>
<option value="ready_p99_ms">就绪 P99（ms）</option>
<option value="goodput_fps">按时增强帧 / 秒</option>
</select></label></div>
<div id="legend" class="legend"></div>
<div id="timeline" role="group" aria-label="选择阶段"></div>
<p id="scale"></p>
<p>点击柱组可查看该阶段，重复点击回到全程。相邻阶段的模型历史和积压会延续，降载后仍可能在处理峰值期间的输入。</p>
</section>
<section>
<h2>尾延迟与逐帧核对</h2>
<table id="delivery" aria-label="各引擎交付和一致性"></table>
<p>就绪时间从对应输入帧的计划释放时刻起算，包括一帧模型分析延迟和所有迟到结果。最慢一路取各路就绪 P99 的最大值。送帧和取帧各自按计划时刻触发，由同一 I/O 驱动执行。</p>
<p>所有模型输出都与独立的单路 CPU 参考逐样本比较，包括已经回退的帧。音频最大绝对误差的限值为 5 × 10⁻⁵。该检查评估计算一致性。</p>
</section>
<section>
<details open><summary>引擎与测量范围</summary>
<p id="versions"></p>
<p id="proof"></p>
<p>四组共用声流 C++ 送帧、音频前后处理、工作线程调度和交付机制。时限均为 30 ms，本次没有注入设备故障。对照程序为每路保留 512 帧积压空间，仍按 30 ms 判定。外部图允许逾期后继续合批追赶。声流使用统一调度，另设禁用 GPU 的同版本对照。GPU 路径使用 Metal Shader 计算编码器、ERB 和 DF 共五层 GRU 与相关投影，TensorOps 和 ANE 未参与本轮。</p>
<p>主测中，外部引擎使用单线程 CPU 推理，通过进程内 Python 回调接入，结果含适配开销。ONNX Runtime 通过 CPUExecutionProvider 执行固定单路的 ONNX 单步图，输入输出内存预先绑定。vLLM 通过 LLM.encode 执行自定义 Hush 模型，每批最多 32 路。</p>
<p>进程 CPU 总时间包括用户态与内核态，除以各路有效输入的音频秒数之和。全程计入排空，按时增强帧数除以实测时长得到有效吞吐。阶段帧数按计划释放时刻归属，CPU 用时按实际观测窗口统计。跨阶段积压会影响局部读数。</p>
<p>这是同机错峰语音回放，结论仅适用于此 Hush 负载。限时测试不能推断长期容量、设备声学往返延迟或其他模型的性能。</p>
</details>
</section>
</main>
<script type="application/json" id="data">__VERIFIED_DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id),put=(id,text)=>el(id).textContent=text;
const data=JSON.parse(el("data").textContent),versions=data.versions;
const names=['声流','声流 · 仅 CPU','ONNX Runtime','vLLM'];
const hints=['统一调度','同版本对照','Python 绑定 · CPUExecutionProvider','自定义 Hush 模型'];
const colors=['var(--a)','var(--b)','var(--c)','var(--d)'];
const labels=['单路','增至 8 路','增至 32 路','峰值 64 路','减至 32 路','减至 8 路','回到单路'];
const fmt=(n,d=2)=>n.toLocaleString('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d}),num=n=>fmt(n,0);
const sum=arr=>arr.reduce((a,b)=>a+b,0);
put('device',data.chip+'　·　macOS '+data.os+'　·　FP32');
put('intro','统一权重，独立音频流错峰到达。每阶段计划 '+fmt(data.ms/1000)+' 秒，每轮每种配置应交付 '+num(data.runs[0][0].values[0].frames)+' 帧。');
put('versions','ONNX Runtime '+versions.onnxruntime+'　·　vLLM '+versions.vllm+'　·　PyTorch '+versions.torch);
labels.forEach((name,i)=>el('stage').add(new Option(name,i)));
names.forEach((name,i)=>{
 const marker=document.createElement('span');
 marker.style.setProperty('--color',colors[i]);marker.textContent=name;el('legend').append(marker);
});
function selected(engine){
 const round=+el('round').value;
 const runs=engine==='native'?data.native:data.runs[engine];
 return round?[runs[round-1]]:runs;
}
function metrics(engine,stage){
 const rows=selected(engine).map(r=>r.values[stage+1]),result={};
 for(const k of Object.keys(rows[0])){
   const v=rows.map(r=>r[k]).sort((a,b)=>a-b);
   if(['frames','enhanced','fallback','missing','gpu_steps','cpu_steps'].includes(k))result[k]=sum(v);
   else if(['longest_unenhanced','max_abs_error'].includes(k))result[k]=v.at(-1);
   else result[k]=v[Math.floor(v.length/2)];
 }
 return result;
}
function table(id,heads,values,titles=names,notes=hints,palette=colors){
 const t=el(id);t.replaceChildren();
 const header=t.createTHead().insertRow(),body=t.createTBody();
 heads.forEach(label=>{const th=document.createElement('th');th.textContent=label;th.scope='col';header.append(th)});
 values.forEach((row,i)=>{
   const tr=body.insertRow();tr.style.setProperty('--color',palette[i]);
   [titles[i],...row].forEach((value,j)=>{
     const td=tr.insertCell();td.dataset.label=heads[j];td.textContent=value;
     if(!j&&notes[i]){const hint=document.createElement('small');hint.textContent=notes[i];td.append(hint)}
   });
 });
}
function render(){
 const stage=+el('stage').value,round=+el('round').value,key=el('metric').value;
 const items=names.map((_,i)=>metrics(i,stage));
 put('scope',(round?'第 '+round+' 轮':'三轮汇总')+' · '+(stage<0?'全程':labels[stage]));
 put('aggregation',round?'本页当前显示所选轮次的实际读数。':'按时率、耗时和有效吞吐取三轮中位数。交付、回退和缺失按三轮合计，最长连续未增强和数值误差取最差值。');
 const ok=items.filter(r=>r.fallback+r.missing===0).length;
 put('focus',ok===4?'所选范围内，四组全部按时交付增强结果。':'所选范围内，'+ok+' 组全部按时增强。请同时查看迟到回退、音频缺失与有效吞吐。');
 table('comparison',['执行方式','按时增强率','回退原声 / 帧','缺失 / 帧','CPU ms / 音频秒','增强帧 / 秒','就绪 P99 ms'],
 items.map(r=>[fmt(r.enhanced_pct,3)+'%',num(r.fallback),num(r.missing),fmt(r.cpu_ms_per_audio_s),fmt(r.goodput_fps),fmt(r.ready_p99_ms)]));
 items.forEach((r,i)=>{
   const cells=el('comparison').tBodies[0].rows[i].cells;
   const bar=document.createElement('meter');bar.max=100;bar.value=r.enhanced_pct;bar.setAttribute('aria-label',names[i]+'按时增强率');cells[1].append(bar);
   cells[1].className=r.fallback+r.missing?'warn':'fine';
   if(r.fallback)cells[2].className='warn';
   if(r.missing)cells[3].className='warn';
   if(r.ready_p99_ms>30)cells[6].className='warn';
 });
 put('native-scope',el('scope').textContent);
 table('native',['调用方式','按时增强率','回退原声 / 帧','缺失 / 帧','CPU ms / 音频秒','增强帧 / 秒','就绪 P99 ms'],
 [items[2],metrics('native',stage)].map(r=>[fmt(r.enhanced_pct,3)+'%',num(r.fallback),num(r.missing),fmt(r.cpu_ms_per_audio_s),fmt(r.goodput_fps),fmt(r.ready_p99_ms)]),
 ['Python 绑定','C++ 直调'],['主测','补充验证'],[colors[2],colors[1]]);
 table('delivery',['执行方式','应交付帧','按时增强帧','最慢一路 P99 ms','取帧 P99 ms','最长连续未增强 / 帧','最大绝对误差','时长 / 秒'],
 items.map(r=>[num(r.frames),num(r.enhanced),fmt(r.max_stream_p99_ms),fmt(r.read_p99_ms),num(r.longest_unenhanced),r.max_abs_error.toExponential(2),fmt(r.wall_ms/1000)]));
 const plot=el('timeline'),scroll=plot.scrollLeft;
 plot.replaceChildren();
 const scale=key==='enhanced_pct'?100:Math.max(...data.runs.flatMap((_,i)=>labels.map((label,j)=>metrics(i,j)[key])),1e-8);
 labels.forEach((name,j)=>{
   const b=document.createElement('button'),bars=document.createElement('span');
   const points=names.map((_,i)=>metrics(i,j)[key]);
   b.type='button';b.setAttribute('aria-pressed',String(stage===j));
   b.title=name+' · '+names.map((x,i)=>x+' '+fmt(points[i],key==='enhanced_pct'?3:2)).join(' · ');
   b.setAttribute('aria-label',b.title);
   const number=document.createElement('small');number.textContent='0'+(j+1);
   bars.className='plot';
   points.forEach((n,i)=>{
      const mark=document.createElement('i');
      mark.style.setProperty('--color',colors[i]);mark.style.height=100*n/scale+'%';bars.append(mark);
   });
   const label=document.createElement('b');label.textContent=name;
   b.append(number,bars,label);b.onclick=()=>{el('stage').value=stage===j?'-1':String(j);render();plot.children[j].focus({preventScroll:true})};plot.append(b);
 });
 plot.scrollLeft=scroll;
 if(stage>=0)plot.scrollLeft=plot.children[stage].offsetLeft-plot.children[0].offsetLeft-(plot.clientWidth-plot.children[stage].offsetWidth)/2;
 put('scale','纵轴范围 0 至 '+fmt(scale)+'　'+el('metric').selectedOptions[0].textContent);
 const v=selected(3).map(r=>r.proof.vllm);
 put('proof',(round?'本轮':'三轮合计')+'全程，vLLM 的调度器通过 '+num(sum(v.map(p=>p.encode_calls)))+' 次 LLM.encode 调用处理了 '+num(sum(v.map(p=>p.scheduled_rows)))+' 路帧，前缀缓存命中 '+num(sum(v.map(p=>p.cached_rows)))+' 次。声流统一调度使用 GPU 执行了 '+num(metrics(0,-1).gpu_steps)+' 个模型步。');
}
for(const id of ['round','stage','metric'])el(id).onchange=render;
render();
</script>
</body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.series.resolve():
        parser.error("Expected a dedicated output file")
    args.output.write_text(render(args.series), encoding="utf-8")


if __name__ == "__main__":
    main()
