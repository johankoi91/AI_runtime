"""Create a private, self-contained report from audited paced Hush trials."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

if __package__:
    from . import verify
else:
    import verify


METRICS = ("graph_batch_mean_us", "graph_batch_p99_us", "cpu_ms_per_audio_second",
           "cpu_ms_per_scene_second", "ready_p99_ms", "playout_p99_ms", "on_time_percent",
           "fallback_frames", "missing_samples", "max_abs", "vllm", "pid")


def render(data, archive_digest):
    verify.verify(data, [1, 2, 4, 8])
    env = data["environment"]
    rows = {}
    for row in data["trials"]:
        group = rows.setdefault(row["streams"], {})
        group.setdefault(row["engine"], []).append({key: row[key] for key in METRICS})
    summary = dict(chip=env["chip"], macos=env["macos"], packages=env["packages"],
                   deadline=env["deadline_ms"], warmup=env["warmup"], hop=env["hop_ms"],
                   samples=verify.SAMPLES, frames=verify.FRAMES, ticks=verify.TICKS,
                   streams=data["streams"], trials=len(data["trials"]), groups=rows,
                   checksum=archive_digest)
    payload = json.dumps(summary, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", "\\u003c"))


PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';connect-src 'none';base-uri 'none';form-action 'none'">
<title>声流 Runtime · Hush 实时推理同机对照</title>
<style>
:root{--bg:#08121e;--panel:#101f30;--ink:#edf5ff;--muted:#adc3d9;--line:#2b4258;--mint:#71e6bf;--sky:#90bdff;--gold:#ffbe70;--mono:ui-monospace,"SF Mono",Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.58 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1320px,93%);margin:auto;padding:26px 0 40px}
header,.bar,.tools,.tabs,.brand{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,.bar,.tools{justify-content:space-between}
.brand{font-weight:650;font-size:20px;letter-spacing:-.03em}.brand svg{width:38px;color:var(--mint)}
h1,h2,p,dl,dd{margin:0}h1{margin:20px 0 10px;font-size:clamp(28px,3.2vw,42px);line-height:1.27;letter-spacing:-.035em}
h2{font-size:20px;line-height:1.4}p,small,dt,th,#device{color:var(--muted)}
p{margin:8px 0;font-size:15px}small,#device,dt,th{font-size:14px}
.tools{margin:20px 0 14px}.tabs{display:inline-flex;gap:4px;background:#0d1b2b;padding:4px;border:1px solid var(--line);border-radius:12px}
button,select,summary{font:inherit;min-height:44px;cursor:pointer;touch-action:manipulation}
button,select{border:1px solid transparent;background:none;font-size:15px;color:var(--muted);border-radius:8px;padding:5px 14px}
button[aria-pressed=true]{color:var(--mint);background:#143d39;border-color:#40816e}
button:hover,select:hover{border-color:var(--sky);color:var(--ink)}
select{background:var(--bg);border-color:#526a82;color:var(--ink);max-width:100%}
:focus-visible{outline:3px solid var(--sky);outline-offset:3px}
section{margin:16px 0;border:1px solid var(--line);background:var(--panel);border-radius:17px;padding:clamp(16px,2vw,26px)}
#reading{font-size:16px;color:var(--ink);margin:12px 0}
table{width:100%;border-collapse:collapse;text-align:right}
td,th{padding:13px 7px;border-top:1px solid var(--line);vertical-align:middle}
td{font:600 15px var(--mono)}th{font-weight:500}
td:first-child,th:first-child{padding-left:0;text-align:left;max-width:232px}
td:first-child{font:600 15px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
td small{display:block;font:12px/1.45 var(--mono);margin-top:4px}
#paced .metric{width:30%;min-width:220px}
.meter{display:flex;align-items:center;gap:14px;justify-content:flex-end}
.rail{flex:1;background:#223a50;height:9px;border-radius:8px;overflow:hidden}
.rail i{display:block;background:var(--c);height:100%;border-radius:8px}
.meter b{min-width:76px;text-align:right;color:var(--c);font:650 17px var(--mono)}
.voiceflow{--c:var(--mint)}.onnxruntime{--c:var(--sky)}.vllm{--c:#d1b8ff}.torch{--c:#f7c78d}
tr.torch td{border-top:1px dashed #637990}.warn{color:var(--gold)}
summary{font-size:15px;color:var(--sky);padding:10px 0}details{border-top:1px solid var(--line);margin-top:12px}
#proof{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:16px 0}
#proof>div{border-left:2px solid #487463;padding:2px 12px}dd{font:650 23px/1.4 var(--mono);color:var(--mint)}
#route{display:grid;grid-template-columns:auto 1fr;gap:6px 18px}#route dd,code{font:14px/1.55 var(--mono);color:var(--ink);overflow-wrap:anywhere;min-width:0}
#checksum{font:12px/1.6 var(--mono);margin-top:16px}
@media(max-width:1080px){.scroll{overflow-x:auto}td,th{padding:12px 6px}.tools{gap:8px}}
@media(max-width:900px){
 table,thead,tbody,tr,th,td{display:block}thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 tr{padding:14px 0;border-top:1px solid var(--line)}
 td,td:first-child{padding:5px 0;max-width:none;border:0}tr.torch td{border:0}
 td:first-child{color:var(--c);font-size:17px;padding-bottom:7px}
 td:not(:first-child){display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
 td:not(:first-child)::before{content:attr(data-label);color:var(--muted);font:14px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
 #paced .metric{width:100%;min-width:0;display:block}#paced .metric::before{display:block;text-align:left}
 .meter{margin-top:6px}#proof{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media(max-width:650px){main{padding-top:18px}header,.bar{gap:6px}.tabs{width:100%;gap:2px}button{font-size:14px;flex:1;padding:4px 5px;white-space:nowrap}.bar select{width:100%;margin-top:6px}#route{display:block}#route dt{margin-top:8px}#proof>div{padding:0 8px}dd{font-size:19px}p{font-size:14px}section{border-radius:13px}}
@media(max-width:380px){button{font-size:13px;padding:4px 2px}section{padding:12px}h1{font-size:25px}}
@media print{body{background:white;color:black}section{background:white;break-inside:avoid}p,dd,dt,th,small,td:first-child,#device,#reading,.meter b{color:#21384d}.tools,select,summary{display:none}main{width:100%}}
</style></head>
<body><main>
<header><div class="brand"><svg viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M2 16v4m8-11v18m8-24v30m8-22v14m8-18v22m8-14v6"/></svg>声流 Runtime</div><span id="device"></span></header>
<h1>历史实验 · 单步模型对照</h1>
<p>本页使用 vLLM 0.11.2 自定义 Hush 模型，结果仅适用于当时的 CPU 接入方案。</p>
<p id="intro"></p>
<p>三种主测方式逐轮轮换先后顺序，PyTorch 直接执行组在每轮最后单独运行。每次测量使用新进程。</p>
<div class="tools">
<div class="tabs" id="loads" role="group" aria-label="并发路数"></div>
<div class="tabs" id="rounds" role="group" aria-label="实测轮次"></div>
</div>
<section>
<div class="bar"><h2 id="pacedTitle">按时交付与计算成本</h2>
<select id="metric" aria-label="切换条形图指标">
<option value="cpu_ms_per_audio_second">CPU 毫秒 / 音频秒</option>
<option value="cpu_ms_per_scene_second">CPU 毫秒 / 场景秒</option>
<option value="ready_p99_ms">就绪 P99（ms）</option>
<option value="playout_p99_ms">软件取帧 P99（ms）</option>
<option value="graph_batch_mean_us">模型图每批均值（µs）</option>
<option value="graph_batch_p99_us">模型图每批 P99（µs）</option>
</select></div>
<p id="reading" role="status"></p>
<div class="scroll" id="paced"></div>
<p id="method"></p>
<p>就绪时间从输入帧计划释放算起。按时率以每帧是否在 30 ms 内就绪判定。超时回退到对齐原声。缺失按样本数统计。软件取帧时间还包含等待交付时刻的时间。</p>
</section>
<section>
<div class="bar"><h2>模型图与软件时钟</h2><small id="ticks"></small></div>
<p>每批覆盖当前选择的所有路数，包含引擎调用和数据交接。多路共用批次就绪时刻，无法从这里推算每一路独立调度的尾延迟。</p>
<div class="scroll" id="graph"></div>
<p>CPU 时间为进程内用户态与内核态之和。按场景秒计时只除以单路输入时长，按音频秒计时除以所有路的时长之和。计量范围含公共驱动、音频前后处理和软件播放线程。</p>
</section>
<section>
<div class="bar"><h2>逐帧数值核验</h2><small id="errorScope"></small></div>
<p>每一步与通用 CPU 参考实现比较。前四列最大绝对误差上限为 2 × 10⁻⁴，两列音频误差上限为 5 × 10⁻⁵。</p>
<div class="scroll" id="accuracy"></div>
<p>这些误差检验计算的一致性。增强是否改善主讲人的听感或识别效果，需要独立音质和识别实验。</p>
</section>
<section>
<div class="bar"><h2>vLLM 执行记录</h2><small id="version"></small></div>
<p id="proofScope"></p><dl id="proof"></dl>
<p>适配器将每路输入和历史写入独立槽位，通过 <code>LLM.encode</code> 提交。槽位编号用于定位该路输入。调度器把请求交给自定义 Hush 模型，模型返回增强参数与新的历史状态。</p>
<details open><summary>查看引擎、调度器与执行器</summary><dl id="route"></dl></details>
</section>
<section>
<h2>对照范围</h2>
<p>声流 HushPlan 与 ONNX Runtime 逐路执行。vLLM 和直接调用 PyTorch 的对照组允许合批。四者共用 Hush 权重、每档相同的输入特征和相同的音频处理流程。</p>
<p>vLLM 运行自定义 Hush 池化模型。直接调用 PyTorch 的一组执行同一个 HushStep，用于观察接入引擎后的整体代价。两者的耗时差还包含请求构造、输入输出复制和批处理差异，不能单独归因为调度器开销。</p>
<p>本轮只覆盖所列设备的 CPU 和 FP32 语音负载。没有测量大语言模型生成、GPU 推理、麦克风到扬声器的物理延迟或网络通话质量。</p>
<p id="versions"></p><p id="checksum"></p>
</section>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),d=JSON.parse($('data').textContent);
const fmt=(v,n=2)=>v.toLocaleString('zh-CN',{minimumFractionDigits:n,maximumFractionDigits:n});
const count=v=>fmt(v,0),put=(id,value)=>$(id).textContent=value;
const engines=['voiceflow','onnxruntime','vllm','torch'];
const labels={voiceflow:['声流 HushPlan','静态执行计划'],onnxruntime:['ONNX Runtime','CPUExecutionProvider'],vllm:['vLLM','Hush 自定义模型'],torch:['PyTorch','直接执行 · 对照组']};
const errors=['mask','coefs','history','gru','raw','wet'];
let load=1,round=0;
put('device',d.chip+'　macOS '+d.macos+'　CPU / FP32');
put('intro','每路 '+count(d.samples)+' 个输入样本，步长 '+d.hop+' ms，软件交付预算 '+d.deadline+' ms，预热 '+d.warmup+' 步。共核验 '+d.trials+' 次独立运行。');
put('version','vLLM '+d.packages.vllm);
put('versions','Python 依赖版本　ONNX Runtime '+d.packages.onnxruntime+'　PyTorch '+d.packages.torch+'　vLLM '+d.packages.vllm);
put('checksum','trials.json.gz　SHA-256　'+d.checksum);
function choose(id,values,select){
 for(const [value,label] of values){
  const b=document.createElement('button');b.value=value;b.textContent=label;
  b.onclick=()=>{select(value);render()};$(id).append(b);
 }
}
choose('loads',d.streams.map(n=>[n,n+' 路']),n=>load=n);
choose('rounds',[[0,'三轮汇总'],[1,'第 1 轮'],[2,'第 2 轮'],[3,'第 3 轮']],n=>round=n);
function rows(key){return d.groups[load][key].filter((r,i)=>!round||i+1===round)}
function stats(key,metric){
 const values=rows(key).map(r=>r[metric]).sort((a,b)=>a-b);
 return {lo:values[0],mid:values[Math.floor(values.length/2)],hi:values.at(-1)};
}
const sum=(list,key)=>list.reduce((a,r)=>a+r[key],0);
function label(key){
 const root=document.createElement('div'),note=document.createElement('small');
 root.textContent=labels[key][0];note.textContent=labels[key][1];root.append(note);return root;
}
function meter(v,max){
 const root=document.createElement('div'),row=document.createElement('div'),rail=document.createElement('div'),
       bar=document.createElement('i'),strong=document.createElement('b');
 row.className='meter';rail.className='rail';rail.setAttribute('aria-hidden','true');
 bar.style.width=(v.mid/max*100)+'%';strong.textContent=fmt(v.mid);
 rail.append(bar);row.append(rail,strong);root.append(row);
 if(!round){const range=document.createElement('small');range.textContent=fmt(v.lo)+' – '+fmt(v.hi);root.append(range)}
 return root;
}
function table(id,head,items){
 const t=document.createElement('table'),hr=t.createTHead().insertRow(),body=t.createTBody();
 t.setAttribute('aria-label',$(id).closest('section').querySelector('h2').textContent);
 head.forEach((text,i)=>{const cell=document.createElement('th');cell.scope='col';cell.textContent=text;if(id==='paced'&&i===1)cell.className='metric';hr.append(cell)});
 items.forEach((values,j)=>{
  const row=body.insertRow();row.className=engines[j];
  values.forEach((value,i)=>{
   const cell=row.insertCell();cell.dataset.label=head[i];
   if(id==='paced'&&i===1)cell.className='metric';
   cell.append(value);
  });
 });
 $(id).replaceChildren(t);
}
function field(id,list){
 const root=$(id);root.replaceChildren();
 for(const [key,value] of list){
  const box=id==='proof'?document.createElement('div'):root,dt=document.createElement('dt'),dd=document.createElement('dd');
  dt.textContent=key;dd.textContent=value;box.append(dt,dd);if(box!==root)root.append(box);
 }
}
function render(){
 const name=$('metric').selectedOptions[0].textContent,k=$('metric').value;
 for(const [id,value] of [['loads',load],['rounds',round]]){
  for(const b of $(id).children)b.setAttribute('aria-pressed',String(+b.value===value));
 }
 const selected=engines.map(key=>stats(key,k)),max=Math.max(...selected.map(v=>v.mid),1e-9);
 const scope=load+' 路 · '+(round?'第 '+round+' 轮':'三轮汇总');
 put('pacedTitle',scope);
 put('reading','当前条形图显示 '+name+'，长度按本组最大值等比例绘制。');
 put('method',round?'当前为单轮实测，比例和帧数均取自本轮。':'耗时为三轮中位数，条形下列出最小值和最大值。按时率取最低一轮，回退帧和缺失样本取三轮合计。');
 table('paced',['执行方式',name,'就绪 P99 ms',round?'按时增强率':'最低按时增强率','回退帧','缺失样本'],engines.map((key,i)=>{
  const batch=rows(key),ready=stats(key,'ready_p99_ms').mid;
  const flag=document.createElement('span');flag.textContent=fmt(ready);if(ready>d.deadline)flag.className='warn';
  return [label(key),meter(selected[i],max),flag,fmt(stats(key,'on_time_percent').lo,3)+'%',count(sum(batch,'fallback_frames')),count(sum(batch,'missing_samples'))];
 }));
 put('ticks',count(d.ticks)+' 批模型计算 · '+count(d.frames)+' 个交付时刻 / 路 / 轮');
 table('graph',['执行方式','批均值 µs','批 P99 µs','CPU ms / 音频秒','CPU ms / 场景秒','软件取帧 P99 ms'],
   engines.map(key=>[label(key),...['graph_batch_mean_us','graph_batch_p99_us','cpu_ms_per_audio_second','cpu_ms_per_scene_second','playout_p99_ms'].map(m=>fmt(stats(key,m).mid))]));
 put('errorScope',scope+' · 最大绝对误差');
 table('accuracy',['执行方式','掩码','滤波系数','历史帧','GRU 状态','重建音频','保护后音频'],
   engines.map(key=>[label(key),...errors.map(e=>Math.max(...rows(key).map(r=>r.max_abs[e])).toExponential(2))]));
 const proofs=rows('vllm').map(r=>r.vllm),v=proofs[0];
 put('proofScope',scope+'，下列次数为所选轮次合计。已核对执行进程与测量进程的标识。');
 field('proof',[['encode 调用',count(sum(proofs,'encode_calls'))],['调度的路帧',count(sum(proofs,'scheduled_rows'))],
                ['模型前向调用',count(sum(proofs,'forwards'))],['命中缓存的路帧',count(sum(proofs,'cached_rows'))]]);
 field('route',[['引擎',v.engine],['调度器',v.scheduler],['执行器',v.executor],
   ['进程 ID',proofs.map(q=>q.worker_pid).join(' / ')]]);
}
$('metric').onchange=render;render();
</script>
</body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.archive.resolve():
        parser.error("input and output must differ")
    with gzip.open(args.archive, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    html = render(data, hashlib.sha256(args.archive.read_bytes()).hexdigest())
    args.output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
