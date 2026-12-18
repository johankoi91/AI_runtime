"""Make a standalone offline replay of the four Hush DF projection candidates."""
import argparse
import json
import math
from pathlib import Path


POLICIES = {"auto", "cpu", "metal", "tensorops", "coreml", "round_robin",
            "queue", "pressure", "baseline"}


def validate(data):
    def check(ok, why):
        if not ok:
            raise ValueError(why)

    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    check(isinstance(data["device"], str) and data["device"], "missing device")
    check(len(data["profiles"]) == 4 and data["runs"], "expected four profiles and at least one run")
    for p in data["profiles"]:
        check(type(p["eligible"]) is bool, "invalid profile eligibility")
        for field in ("median_us", "copied_us"):
            check(len(p[field]) == 3 and all(finite(x) and x >= 0 for x in p[field]),
                  "invalid pressure calibration")
        for field in ("cold_us", "worst_error", "shared_bytes", "copied_bytes"):
            check(finite(p[field]) and p[field] >= 0, "invalid profile measurement")
    seen = set()
    for r in data["runs"]:
        key = (r["policy"], r["round"])
        check(key not in seen and key[0] in POLICIES and type(key[1]) is int, "unknown or duplicate run")
        seen.add(key)
        check(len(r["routes"]) == 4 and all(type(x) is int and x >= 0 for x in r["routes"]),
              "invalid route counts")
        check(all(type(r[k]) is int and r[k] >= 0 for k in ("frames", "enhanced", "fallback",
              "missing", "switches", "degraded")), "invalid run counter")
        check(r["frames"] > 0 and r["frames"] == r["enhanced"] + r["fallback"] + r["missing"],
              "incomplete delivery counters")
        check(all(finite(r[k]) and r[k] >= 0 for k in ("p99_ms", "cpu_ms_per_audio_s", "max_error",
              "decision_us")), "invalid run measurement")
        check(r.get("energy_mj") is None or finite(r["energy_mj"]), "invalid energy reading")
        trace = r["trace"]
        check((r["policy"] == "baseline" and not trace) or len(trace) == r["frames"],
              "incomplete frame trace")
        for i, f in enumerate(trace):
            check(f["frame"] == i and all(type(f[k]) is int and 0 <= f[k] < n for k, n in
                  (("executed", 4), ("requested", 4), ("load", 3), ("profile_load", 3))),
                  "invalid frame identity, path or pressure")
            check(len(f["forecast"]) == 4 and all(finite(x) for x in f["forecast"]), "bad prediction")
            check(type(f["degraded"]) is bool and all(finite(f[k]) and f[k] >= 0 for k in
                  ("decision_us", "elapsed_us", "hardware_us", "handoff_us", "copy_bytes",
                   "ready_ms", "error")), "invalid frame measurement")


def render(data):
    validate(data)
    # Keep arbitrary error strings inside a non-executable JSON script. All
    # browser-side data is written as text, never interpreted as markup.
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    return PAGE.replace("__ROUTES_DATA__", payload.replace("<", r"\u003c"))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';connect-src 'none';object-src 'none';base-uri 'none';form-action 'none'">
<title>声流 Runtime · Hush 投影路由实测回放</title>
<style>
:root{--ink:#edf5ff;--muted:#acc1d7;--mint:#71e6bf;--sky:#90bdff;--gold:#ffbe70;--lilac:#c2a8ff;--bg:#08121e;--panel:#101f30;--plot:#091726;--rail:#1c3349;--line:#2b4258;--active:#143d39;--focus:#a6d3ff;--mono:ui-monospace,"SF Mono",Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1360px,94%);margin:auto;padding:22px 0 48px}
h1,h2,p,dl,dd{margin:0}h1{font-size:clamp(27px,3vw,41px);line-height:1.3;letter-spacing:-.03em;text-wrap:balance}
h2{font-size:18px;font-weight:620}p,small,dt,label{color:var(--muted)}small,dt,label,.caption{font-size:14px}
button,select,input{font:inherit;min-height:44px;min-width:44px;max-width:100%;color:var(--ink);accent-color:var(--mint)}
button,select{cursor:pointer;background:var(--plot);border:1px solid #526b83;border-radius:9px;padding:6px 13px;touch-action:manipulation}
button:hover:not(:disabled),select:hover:not(:disabled){background:var(--rail);border-color:var(--sky)}
button:active:not(:disabled){opacity:.72}button:disabled,select:disabled{cursor:default;opacity:.5}
:focus-visible{outline:3px solid var(--focus);outline-offset:3px}
[hidden]{display:none!important}
header,.row,.controls,.tabs{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}header{align-items:flex-end;gap:18px;margin-bottom:12px}
.source{font:500 14px/1.5 var(--mono);color:var(--mint);margin-bottom:6px;overflow-wrap:anywhere}
label{display:flex;gap:8px;align-items:center}select{font-size:15px}
#policy{max-width:270px}
.explanation{color:var(--muted);font-size:15px;margin-bottom:18px}
summary{cursor:pointer;padding:14px 0;font-weight:600}
.panel{border:1px solid var(--line);border-radius:16px;background:var(--panel);overflow:hidden}
.metrics{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:16px;padding:17px 22px;border-bottom:1px solid var(--line)}
.metrics dd{font:600 clamp(19px,2.15vw,31px)/1.4 var(--mono);letter-spacing:-.045em;margin-top:3px}
.metrics small{display:block;color:var(--muted);font:400 13px/1.6 -apple-system,sans-serif;letter-spacing:0}
.mint{color:var(--mint)}.warn{color:var(--gold)}.muted{color:var(--muted)}
.board{display:grid;grid-template-columns:minmax(0,2.25fr) minmax(300px,1fr)}
.board>section,.board>aside,.block{min-width:0;padding:20px 22px}
aside{border-left:1px solid var(--line);background:linear-gradient(145deg,#132c39,#102132 72%)}
.tabs{gap:8px;margin:14px 0}.tabs button{font-size:14px;padding:7px 12px;display:flex;align-items:center;gap:7px}
.tabs button[aria-pressed=true]{background:var(--active);border-color:var(--mint);color:var(--mint)}
.swatch{display:inline-block;width:9px;height:9px;border-radius:2px;flex:none}
.tabs b{font:500 13px var(--mono)}
.chart{position:relative;background:var(--plot);border-radius:9px;overflow:hidden}
canvas{display:block;width:100%;height:clamp(175px,24vh,262px);touch-action:pan-y;cursor:crosshair}
.scrub{display:grid;align-items:center;grid-template-columns:auto minmax(48px,1fr) auto;gap:10px;margin-top:8px}
.scrub input{width:100%;cursor:pointer;margin:0}
.scrub button{font-size:14px}
#frame,#actual{font-weight:650}#frame{color:var(--mint);font-size:19px}
#actual{display:block;font-size:clamp(22px,2.1vw,31px);margin:9px 0;line-height:1.35}
#why{font-size:14px;overflow-wrap:anywhere;min-height:46px}
.ledger{margin-top:12px}
.ledger>div{display:flex;align-items:baseline;justify-content:space-between;gap:10px;padding:6px 0;border-top:1px solid var(--line)}
.ledger dd{text-align:right;font:500 14px/1.45 var(--mono);overflow-wrap:anywhere}
#filter-note{font-size:14px;min-height:24px}
#empty{padding:40px 22px}
#candidates{border-top:1px solid var(--line)}
table{border-collapse:collapse;width:100%;font-size:15px;margin-top:13px}td,th{padding:11px 10px;border-top:1px solid var(--line);vertical-align:middle;text-align:right;font-variant-numeric:tabular-nums}
thead th{font-size:13px;font-weight:500;color:var(--muted);white-space:nowrap}th:first-child,td:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}tbody th{font-weight:570}
tr.chosen{color:var(--mint);background:#113332}tr.chosen th:first-child{padding-left:10px}
td small,th small{display:block;font-size:13px;overflow-wrap:anywhere;font-weight:400}
.rail{display:inline-flex;width:clamp(32px,7vw,104px);background:var(--rail);height:7px;margin-right:10px;border-radius:6px;overflow:hidden;vertical-align:middle}.rail i{width:var(--value);background:var(--tone)}
.caption{color:var(--muted);margin-top:10px;overflow-wrap:anywhere}
details{margin-top:14px;border:1px solid var(--line);border-radius:14px;padding:0 22px;background:var(--panel)}
details[open]{padding-bottom:18px}
details p{font-size:14px;margin:9px 0}
#profile-notes{overflow-wrap:anywhere}
#summary-runs button{border:0;background:none;color:var(--sky);padding:3px 8px;text-align:left}
#summary-runs button:hover{text-decoration:underline}
@media(max-width:1060px){.board{grid-template-columns:minmax(0,1.7fr) minmax(290px,1fr)}.board>section,.board>aside,.block{padding:16px}.metrics{padding:16px;gap:12px}.metrics dt{font-size:13px}.tabs button{padding:6px 10px}}
@media(max-width:860px){.board{grid-template-columns:1fr}aside{border:0;border-top:1px solid var(--line)}.ledger{display:grid;grid-template-columns:1fr 1fr;column-gap:18px}#why{min-height:0}.metrics{grid-template-columns:repeat(3,minmax(0,1fr))}.rail{display:none}}
@media(max-width:760px){
 main{width:93%;padding-top:16px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metrics dd{font-size:23px}
 .controls{width:100%;gap:12px}.controls label{flex:1 1 auto;align-items:flex-start;flex-direction:column;gap:4px}.controls select{width:100%}
 .ledger{display:block}details{padding:0 14px}
 table,tbody,tr,td,th{display:block}thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
 tbody tr{padding:10px 0;border-top:1px solid var(--line)}tbody th,tbody td{border:0;padding:4px 0}
 tbody td{display:flex;align-items:baseline;justify-content:space-between;gap:12px}
 tbody td:before{content:attr(data-label);color:var(--muted);font-size:13px;flex-shrink:0}
 tr.chosen{padding:10px}.rail{display:none}.scrub{gap:6px}.scrub button{padding:5px 8px}
 .tabs{gap:7px}.tabs button{font-size:13px}.board>section,.board>aside,.block{padding:15px}
 #actual{font-size:25px}.row{gap:8px}
}
</style>
</head>
<body>
<main>
<header>
<div><div class="source" id="source"></div><h1>一帧语音为什么走这条路径？</h1></div>
<div class="controls">
<label>调度策略<select id="policy"></select></label>
<label>测量轮次<select id="round"></select></label>
</div>
</header>
<p id="description" class="explanation"></p>
<div class="panel">
<dl class="metrics" id="metrics"></dl>
<div id="empty" hidden></div>
<div class="board" id="board">
<section aria-labelledby="timeline-title">
<div class="row"><h2 id="timeline-title">整帧就绪时间 <small>毫秒</small></h2>
<label>实际路径<select id="filter" aria-label="按实际执行路径筛选"></select></label></div>
<div class="tabs" id="paths" role="group" aria-label="各路径实际执行帧数"></div>
<div class="chart"><canvas id="timeline" role="img" aria-label="逐帧就绪时间和实际执行路径"></canvas></div>
<p class="caption">蓝线为就绪时间，下方色带表示执行路径，橙色上沿标记降级。筛选后按符合条件的帧依次排列。</p>
<div class="scrub"><button id="prev" type="button">上一帧</button>
<input id="seek" type="range" min="0" max="0" value="0" step="1" aria-label="定位记录帧">
<button id="next" type="button">下一帧</button></div>
<div class="row"><output id="filter-note" aria-live="polite"></output>
<button id="jump" type="button">下一次设备降级</button></div>
</section>
<aside aria-labelledby="frame">
<div class="row"><h2 id="frame"></h2><small id="load"></small></div>
<output id="actual"></output><p id="why"></p>
<dl class="ledger" id="ledger"></dl>
</aside>
</div>
<section id="candidates" class="block">
<div class="row"><h2>四条候选路径</h2><small id="profile-load"></small></div>
<table id="forecast"><thead><tr><th>候选实现</th><th>资格</th><th>预计完成耗时</th><th>实际执行耗时</th><th>状态</th></tr></thead><tbody></tbody></table>
<p class="caption">预测包括预计等待，实测列仅展示最终执行路径。设备降级发生时，执行耗时可能包含失败尝试和 CPU 重算。</p>
</section>
</div>
<details open><summary>同轮策略对照</summary>
<p id="run-cost"></p>
<table id="summary-runs"><thead><tr><th>策略</th><th>按时增强</th><th>就绪 P99</th><th>CPU ms / 音频秒</th><th>平均决策耗时</th><th>设备降级</th><th>音频回退 / 缺失</th></tr></thead><tbody></tbody></table>
<p class="caption">点击策略名定位到相应记录。强制轮转依序尝试四条路径，用于检查切换和降级。自动策略按预测及资格选择，两者分开计量。</p>
</details>
<details><summary>设备资格、共享缓冲与复制成本</summary>
<label>标定负载<select id="calibration"></select></label>
<table id="profile"><thead><tr><th>候选实现</th><th>资格</th><th>准备耗时</th><th>最大绝对差</th><th>共享 / 复制耗时</th><th>共享 / 复制字节</th></tr></thead><tbody></tbody></table>
<div id="profile-notes"></div>
<p>标定测量同一份 256 维输入到 640 维输出的投影与激活。共享缓冲允许直接读取输出，输入仍需写入设备缓冲。字节数只统计显式主机复制，系统或驱动内部搬运未计入。</p>
</details>
<details><summary>怎样解读实验</summary>
<p>路由只覆盖 Hush 深度滤波解码器末端的投影与 tanh。上一层已更新的循环状态保留在 CPU，设备不可用时只在 CPU 上重算这一段。</p>
<p>Shader 与 TensorOps 共用 GPU。TensorOps 指 Metal 4 矩阵接口。Core ML 允许独立 ANE，并由系统决定实际落点。计算计划的偏好和 API 调用都不能单独证明专用硬件已执行。</p>
<p>整帧就绪时间从计划释放时刻算起，30 毫秒为交付预算。投影的决策、交接、执行与 GPU 命令耗时用微秒表示。交接和 GPU 命令区间可能已包含在执行耗时中，不能再次相加。</p>
<p>受控计算与访存负载用于比较竞争条件，不能据此推算整机内存带宽。设备降级表示实际计算走了替代路径。音频回退表示播放时未拿到按时增强的结果，两者分别统计。</p>
</details>
</main>
<script type="application/json" id="record">__ROUTES_DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('record').textContent);
const labels=['CPU','Metal Shader','TensorOps','Core ML'];
const tones=['#71e6bf','#90bdff','#c2a8ff','#ffbe70'];
const loads=['独跑','计算竞争','访存竞争'];
const policies={
 auto:['自动选路','按负载和队列预测完成时间，收益不足以覆盖预测误差时保留原路径。'],
 round_robin:['强制轮转','按固定顺序尝试四条路径。未通过资格检查或暂时不可用的路径会降级到 CPU。'],
 baseline:['静态基线','直接运行原静态执行计划，未启用逐帧投影调度。'],
 cpu:['固定 CPU','只请求 CPU，在同一调度接口下测量开销。'],
 metal:['固定 Metal Shader','固定请求普通 GPU 着色器，实际执行以逐帧记录为准。'],
 tensorops:['固定 TensorOps','固定请求 Metal 4 矩阵计算，实际执行以逐帧记录为准。'],
 coreml:['固定 Core ML','Core ML 允许 ANE，系统决定执行位置。设备计划偏好不能证明实际落点。'],
 queue:['仅队列预测','按独跑标定和队列选择，仍显示当时实际施加的负载。'],
 pressure:['负载与队列','按当前受控压力与排队情况估计耗时，不使用自动策略的切换误差保护。']
};
const fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):'—';
const num=x=>x.toLocaleString('zh-CN');
const micro=x=>Number.isFinite(x)&&x>0?fmt(x)+' µs':'—';
const sci=x=>x===0?'0':x.toExponential(2);
const text=(id,value)=>{$(id).textContent=value};
function element(tag,value,cls){
 const node=document.createElement(tag);
 if(value!==undefined)node.textContent=value;
 if(cls)node.className=cls;
 return node;
}
function option(select,value,label){select.add(new Option(label,String(value)))}
function metric(target,key,value,caption,cls){
 const group=element('div'),out=element('dd',value,cls);
 group.append(element('dt',key),out);
 if(caption)out.append(element('small',caption));
 target.append(group);
}
function row(id,cells,cls){
 const table=$(id),tr=element('tr',undefined,cls);
 cells.forEach((value,j)=>{
   const cell=element(j?'td':'th');
   if(j)cell.dataset.label=table.tHead.rows[0].cells[j].textContent;
   else cell.scope='row';
   if(value instanceof Node)cell.append(value);else cell.textContent=value;
   tr.append(cell);
 });
 table.tBodies[0].append(tr);
}
function pathName(i){
 const span=element('span');
 const mark=element('i',undefined,'swatch');mark.style.background=tones[i];mark.style.marginRight='8px';
 span.append(mark,document.createTextNode(labels[i]));
 if(i===3)span.append(element('small','允许 ANE'));
 return span;
}
function profile(){
 const load=Number($('calibration').value);
 $('profile').tBodies[0].replaceChildren();
 $('profile-notes').replaceChildren();
 data.profiles.forEach((p,i)=>{
   const pair=[p.median_us[load],p.copied_us[load]];
   row('profile',[pathName(i),element('span',p.eligible?'通过':'停用',p.eligible?'mint':'warn'),
     micro(p.cold_us),p.worst_error===0&&!p.eligible?'—':sci(p.worst_error),
     pair.map(x=>micro(x)).join(' / '),pair.some(x=>x>0)?num(p.shared_bytes)+' / '+num(p.copied_bytes):'—']);
   if(p.preference||p.reason)$('profile-notes').append(element('p',
     labels[i]+'　'+[p.preference?'计划偏好 '+p.preference:'',p.reason].filter(Boolean).join('。')));
 });
}
let run,frames=[],cursor=0,mode='all',drag=false;
function choose(policy,round){
 const choices=data.runs.filter(r=>r.policy===policy).sort((a,b)=>a.round-b.round);
 run=choices.find(r=>r.round===round)||choices[0];
 $('policy').value=run.policy;
 $('round').replaceChildren();
 for(const r of choices)option($('round'),r.round,'第 '+r.round+' 轮');
 $('round').value=String(run.round);
 text('description',policies[run.policy][1]+' 本页只回放 Hush 末端投影和激活的路由记录。');
 const m=$('metrics');m.replaceChildren();
 metric(m,'按时增强',fmt(run.enhanced/run.frames*100,2)+'%',num(run.enhanced)+' / '+num(run.frames)+' 帧','mint');
 metric(m,'整帧就绪 P99',fmt(run.p99_ms)+' ms','音频回退 '+run.fallback+' 帧，缺失 '+run.missing+' 帧',run.p99_ms>30?'warn':'');
 metric(m,'进程 CPU',fmt(run.cpu_ms_per_audio_s),'毫秒 / 输入音频秒');
 metric(m,'平均决策耗时',run.policy==='baseline'?'—':fmt(run.decision_us)+' µs','路径切换 '+run.switches+' 次');
 metric(m,'设备降级',String(run.degraded)+' 次','最大绝对差 '+sci(run.max_error),run.degraded?'warn':'');
 const table=$('summary-runs').tBodies[0];table.replaceChildren();
 for(const other of data.runs.filter(r=>r.round===run.round)){
   const button=element('button',policies[other.policy][0]);
   button.onclick=()=>{choose(other.policy,other.round);$('policy').focus()};
   row('summary-runs',[button,num(other.enhanced)+' / '+num(other.frames),fmt(other.p99_ms)+' ms',
      fmt(other.cpu_ms_per_audio_s),other.policy==='baseline'?'—':fmt(other.decision_us)+' µs',
      other.degraded,other.fallback+' / '+other.missing],other===run?'chosen':'');
 }
 const absent=run.trace.length===0;
 $('board').hidden=$('candidates').hidden=absent;
 text('run-cost','本组路径调用量　'+labels.map((name,i)=>name+' '+num(run.routes[i])).join('　')+
   '。'+(Number.isFinite(run.energy_mj)?'本次记录能量 '+fmt(run.energy_mj)+' mJ。':'本次未采集能量数据。'));
 $('empty').hidden=!absent;
 text('empty','静态基线没有逐帧路由记录。可通过上方策略菜单选择自动选路或强制轮转。');
 if(absent){frames=[];return}
 const filter=$('filter');filter.replaceChildren();
 const tabs=$('paths');tabs.replaceChildren();
 const counts=labels.map((_,i)=>run.trace.filter(f=>f.executed===i).length);
 for(const [key,name,count] of [['all','全部',run.trace.length],...labels.map((x,i)=>[String(i),x,counts[i]]),
      ['degraded','设备降级',run.trace.filter(f=>f.degraded).length]]){
   option(filter,key,name+'（'+num(count)+'）');
   filter.options[filter.options.length-1].disabled=count===0;
   if(key==='degraded')continue;
   const button=element('button');button.type='button';button.dataset.filter=key;button.disabled=count===0;
   if(key!=='all'){const dot=element('i',undefined,'swatch');dot.style.background=tones[Number(key)];button.append(dot)}
   button.append(document.createTextNode(name),element('b',num(count)));
   button.onclick=()=>applyFilter(key);
   tabs.append(button);
 }
 $('jump').disabled=!run.trace.some(f=>f.degraded);
 const previous=frames[cursor]?.frame;
 const initial=run.policy==='round_robin'?run.trace.find(f=>f.degraded)?.frame:undefined;
 applyFilter('all',initial??previous??run.trace.reduce((a,b)=>a.ready_ms>b.ready_ms?a:b).frame);
}
function applyFilter(next,preferred=frames[cursor]?.frame??0){
 mode=next;
 frames=run.trace.filter(f=>next==='all'||(next==='degraded'?f.degraded:f.executed===Number(next)));
 if(!frames.length)return applyFilter('all',preferred);
 $('filter').value=next;
 for(const button of $('paths').children)button.setAttribute('aria-pressed',String(button.dataset.filter===mode));
 $('seek').max=String(frames.length-1);
 const target=frames.findIndex(f=>f.frame>=preferred);
 seek(target<0?frames.length-1:target);
}
function seek(index){
 if(!frames.length)return;
 cursor=Math.max(0,Math.min(frames.length-1,index));
 const f=frames[cursor];
 $('seek').value=String(cursor);
 $('seek').setAttribute('aria-valuetext','帧号 '+f.frame+'，'+labels[f.executed]+'，就绪 '+fmt(f.ready_ms)+' 毫秒');
 $('prev').disabled=!cursor;$('next').disabled=cursor===frames.length-1;
 text('filter-note','第 '+num(cursor+1)+' / '+num(frames.length)+' 条，原始帧号从 0 开始');
 text('frame','帧号 '+num(f.frame));text('load',loads[f.load]);
 text('actual',labels[f.executed]+(f.degraded?' 设备降级':''));
 $('actual').style.color=f.degraded?tones[3]:tones[f.executed];
 let why='本帧请求 '+labels[f.requested]+'，由该路径完成投影。';
 if(f.degraded)why='本帧请求 '+labels[f.requested]+'，改由 '+labels[f.executed]+' 执行。'+
   (f.forecast[f.requested]<0?'请求路径未通过资格检查。':'该路径繁忙或执行失败。');
 else if(run.policy==='round_robin')why='强制轮转按顺序请求 '+labels[f.requested]+'，本帧没有自动选路。';
 else if(run.policy==='auto'&&f.held===true)why='预测优势不足以覆盖误差，保留上一条路径。';
 text('why',why);
 const l=$('ledger');l.replaceChildren();
 metric(l,'整帧就绪',fmt(f.ready_ms)+' ms',null,f.ready_ms>30?'warn':'');
 metric(l,'决策耗时',fmt(f.decision_us)+' µs');
 metric(l,'执行耗时',fmt(f.elapsed_us)+' µs');
 metric(l,'输入交接',fmt(f.handoff_us)+' µs');
 metric(l,'GPU 命令',micro(f.hardware_us));
 metric(l,'主机显式复制',num(f.copy_bytes)+' B');
 metric(l,'绝对误差',sci(f.error));
 text('profile-load','施加负载为'+loads[f.load]+'，预测采用'+loads[f.profile_load]+'标定');
 const max=Math.max(...f.forecast);$('forecast').tBodies[0].replaceChildren();
 f.forecast.forEach((time,i)=>{
   const cell=element('span');
   if(time>=0&&max>0){
     const rail=element('span',undefined,'rail'),bar=element('i');
     bar.style.setProperty('--tone',tones[i]);bar.style.setProperty('--value',String(100*time/max)+'%');
     rail.append(bar);cell.append(rail);
   }
   cell.append(document.createTextNode(time<0?'—':fmt(time)+' µs'));
   const state=i===f.executed?(f.degraded?'降级后执行':'本帧执行'):i===f.requested?'请求未执行':'—';
   row('forecast',[pathName(i),element('span',time<0?'停用':'通过',time<0?'warn':'mint'),cell,
       i===f.executed?fmt(f.elapsed_us)+' µs':'—',state],i===f.executed?'chosen':'');
 });
 draw();
}
function draw(){
 if(!frames.length)return;
 const canvas=$('timeline'),w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
 const ratio=Math.min(2,window.devicePixelRatio||1),ctx=canvas.getContext('2d');
 canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);ctx.scale(ratio,ratio);
 const a=38,b=w-15,top=15,bottom=h-51;
 const max=Math.max(40,Math.ceil(frames.reduce((v,f)=>Math.max(v,f.ready_ms),0)/10)*10);
 const x=i=>frames.length===1?(a+b)/2:a+i*(b-a)/(frames.length-1);
 const y=v=>bottom-v*(bottom-top)/max;
 const line=(x0,y0,x1,y1,color)=>{ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.strokeStyle=color;ctx.stroke()};
 ctx.font='12px ui-monospace, Menlo, monospace';ctx.textAlign='right';ctx.textBaseline='middle';
 for(const n of [...new Set([0,10,20,30,max])]){
   ctx.setLineDash(n===30?[5,4]:[]);line(a,y(n),b,y(n),n===30?tones[3]:'#254057');
   ctx.fillStyle=n===30?tones[3]:'#b1c6d9';ctx.fillText(n,a-8,y(n));
 }
 ctx.setLineDash([]);ctx.fillStyle=tones[3];ctx.fillText('30 ms 期限',b-3,y(30)-9);
 ctx.lineWidth=1.5;ctx.strokeStyle=tones[1];ctx.beginPath();
 frames.forEach((f,i)=>{if(i)ctx.lineTo(x(i),y(f.ready_ms));else ctx.moveTo(x(i),y(f.ready_ms))});ctx.stroke();
 const size=(b-a)/frames.length;
 frames.forEach((f,i)=>{ctx.fillStyle=tones[f.executed];ctx.fillRect(a+i*size,bottom+9,Math.max(1,size),8);
  if(f.degraded){ctx.fillStyle=tones[3];ctx.fillRect(a+i*size,bottom+4,Math.max(1,size),4)}});
 const n=Math.min(frames.length-1,w<400?2:5);
 ctx.fillStyle='#b1c6d9';ctx.textBaseline='bottom';
 for(let j=0;j<=n;j++){
   const i=n?Math.round((frames.length-1)*j/n):0;ctx.textAlign=!j?'left':j===n?'right':'center';
   ctx.fillText('#'+frames[i].frame,x(i),h-6);
 }
 const f=frames[cursor],px=x(cursor),py=y(f.ready_ms);
 line(px,top,px,bottom+19,'#f1f7ff');ctx.fillStyle=tones[f.executed];
 ctx.beginPath();ctx.arc(px,py,4.5,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#edf5ff';ctx.stroke();
 canvas.setAttribute('aria-label','所选帧号 '+f.frame+'，就绪 '+fmt(f.ready_ms)+' 毫秒。色带表示实际路径，橙色上沿表示设备降级。');
}
function point(e){
 const rect=$('timeline').getBoundingClientRect();
 seek(Math.round((e.clientX-rect.left-38)/Math.max(1,rect.width-53)*(frames.length-1)));
}
$('timeline').onpointerdown=e=>{drag=true;e.currentTarget.setPointerCapture(e.pointerId);point(e)};
$('timeline').onpointermove=e=>{if(drag)point(e)};
$('timeline').onlostpointercapture=$('timeline').onpointercancel=$('timeline').onpointerup=()=>{drag=false};
$('seek').oninput=e=>seek(+e.target.value);
$('prev').onclick=()=>seek(cursor-1);
$('next').onclick=()=>seek(cursor+1);
$('jump').onclick=()=>{
 const frame=frames[cursor].frame;
 const next=run.trace.find(f=>f.degraded&&f.frame>frame)||run.trace.find(f=>f.degraded);
 if(next)applyFilter('all',next.frame);
};
$('filter').onchange=e=>applyFilter(e.target.value);
$('policy').onchange=e=>choose(e.target.value,Number($('round').value));
$('round').onchange=e=>choose(run.policy,Number(e.target.value));
$('calibration').onchange=profile;
for(const [key,[label]] of Object.entries(policies))if(data.runs.some(r=>r.policy===key))option($('policy'),key,label);
loads.forEach((v,i)=>option($('calibration'),i,v));
text('source',data.device+'　/　Hush 末端投影　/　离线实测回放');
profile();choose($('policy').value,1);
new ResizeObserver(draw).observe($('timeline'));
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        print(render(json.loads(args.trace.read_text(encoding="utf-8"))))
    except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
