"""Render verified, paired continuous Hush trials as one offline HTML document."""
import argparse
import json
from pathlib import Path

if __package__:
    from .verify_continuous import read, p99
else:
    from verify_continuous import read, p99


FIELDS = """wall_ms cpu_ms_per_audio_s average_cpu_cores ready_p99_ms max_stream_p99_ms
read_p99_ms goodput_fps throughput_fps enhanced fallback missing frames longest_unenhanced
cpu_batches gpu_batches cpu_steps gpu_steps gpu_failures gpu_takeovers gpu_recoveries
max_abs_error rejected_steps""".split()


def compact(run, part, stage):
    ticks = run["stage_ms"] // 10
    candidates = []
    for lane in run["lanes"]:
        if stage == -1:
            latency = lane["ready_p99_ms"]
        elif lane["start_stage"] <= stage < lane["end_stage"]:
            i = (stage - lane["start_stage"]) * ticks
            latency = p99([x[2] for x in lane["trace"][i:i + ticks]])
        else:
            continue
        candidates.append((latency, lane["stream"]))
    result = {k: part[k] for k in FIELDS}
    result["worst"] = max(candidates)[1]
    result["streams"] = len(candidates)
    return result


def render(folder):
    rounds, signature = [], None
    for index in range(1, 4):
        pair = []
        for mode in ("unified", "cpu"):
            run = read(folder / f"{index}-{mode}.json.gz")
            current = (run["stage_ms"], run["os"], [lane["input_sha256"] for lane in run["lanes"]])
            if run["cpu_only"] != (mode == "cpu") or (signature and signature != current):
                raise ValueError("Expected six matched trials in unified / CPU pairs")
            signature = current
            pair.append([compact(run, run, -1)] +
                        [compact(run, s, i) for i, s in enumerate(run["stages"])])
        rounds.append(pair)
    payload = json.dumps({"rounds": rounds, "os": signature[1], "ms": signature[0]},
                         separators=(",", ":"), allow_nan=False)
    return HTML.replace("DATA_HERE", payload.replace("<", "\\u003c"))


HTML = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>声流 Runtime · 连续负载实测</title>
<style>
:root{--ink:#ebf6fc;--sub:#adbed3;--line:#2d435a;--mint:#75e6b7;--blue:#92bafa;--gold:#ffc577}
*{box-sizing:border-box}
body{background:#08121f;color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums;margin:0}
main{width:min(1216px,94%);margin:auto;padding:24px 0}
header,.row,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:14px}
header b{font-size:20px;color:var(--mint)}
h1{font-size:clamp(25px,4vw,40px);line-height:1.3;margin:22px 0 10px}
h2{font-size:19px;margin:0}
p,small,th,label{font-size:14px;color:var(--sub)}
p{margin:8px 0}
select,button{cursor:pointer;border-radius:8px;font:inherit;background:#101f30;color:inherit;border:1px solid var(--line)}
select{min-height:42px;padding:0 10px;color:var(--ink);margin-left:4px}
:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
section{background:#101f30;border:1px solid var(--line);border-radius:16px;padding:18px;margin-top:14px}
.legend{justify-content:flex-start;font-size:14px;margin:12px 0}
em{color:var(--mint);font-style:normal}
.blue{color:var(--blue)}
#timeline{display:grid;grid-template-columns:repeat(11,minmax(0,1fr));gap:4px}
button{background:#0b1828;padding:8px 2px;min-width:0;font-size:13px}
button:hover,button[aria-pressed=true]{border-color:var(--mint);background:#193a40}
button small,button b{display:block;font-size:12px}
.track{display:flex;align-items:flex-end;justify-content:center;gap:6%;height:112px;border-bottom:1px solid var(--line);margin:8px 6px}
i{background:var(--mint);width:34%;border-radius:3px 3px 0 0;min-height:1px}
i+i{background:var(--blue)}
.rail{display:block;margin:7px 6px;background:var(--gold);height:5px;border-radius:3px;overflow:hidden}
.rail span{display:block;height:100%;background:var(--mint)}
table{width:100%;border-collapse:collapse;margin-top:8px;font-size:15px}
th,td{text-align:right;font-weight:400;padding:10px 4px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
tbody tr:first-child td:first-child{color:var(--mint)}
tbody tr:last-child td:first-child{color:var(--blue)}
#fault{font-size:16px;color:var(--ink)}
#focus{font-size:16px;color:var(--mint)}
@media(max-width:900px){
#timeline{grid-template-columns:repeat(11,minmax(74px,1fr));overflow-x:auto;padding:5px}
section{padding:13px}
thead{display:none}tbody,tr,table{display:block}
tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
td,td:first-child{text-align:left;padding:7px 0}td:first-child{grid-column:1/-1;font-weight:bold}
td:not(:first-child):before{display:block;content:attr(data-label);font-size:12px;color:var(--sub)}
}
</style>
<main>
<header><b>声流 Runtime</b><small id="device"></small></header>
<h1>从 1 路到 64 路，再回到 1 路</h1>
<p id="intro"></p>
<div class="row">
<div><label>轮次<select id="round"><option value="1">第 1 轮</option><option value="2">第 2 轮</option><option value="3">第 3 轮</option></select></label>
<label>阶段<select id="stage"><option value="-1">全程</option></select></label></div>
<label>图表<select id="metric">
<option value="cpu_ms_per_audio_s">CPU 毫秒 / 音频秒</option>
<option value="ready_p99_ms">就绪 P99（ms）</option>
<option value="goodput_fps">按时增强帧 / 秒</option>
</select></label>
</div>
<section>
<div class="row"><h2>连续 11 阶段</h2><small id="scale"></small></div>
<div class="legend"><em>■ 统一调度</em><span class="blue">■ 仅 CPU</span><small>选择柱组查看该阶段的实测数据</small></div>
<div id="timeline"></div>
<p>每组下方的横条显示统一调度的模型计算分工。<em>绿色为 GPU</em>，<span style="color:var(--gold)">橙色为 CPU</span>。首步只积累历史，每路计算次数比音频帧数多一次。</p>
</section>
<section>
<h2 id="scope"></h2><p id="focus" role="status"></p>
<table id="comparison"></table>
<p>CPU 时间含驱动、推理、前后处理和排尾，除以所有路的有效音频秒数之和。就绪时间从输入帧计划释放算起，包含一帧分析延迟。实际取帧还包含等待 30 ms 交付时刻的时间。</p>
</section>
<section>
<h2>设备接管与恢复</h2><p id="fault"></p><table id="devices"></table>
<p>第 5～7 阶段通过宿主 API 模拟资源忙碌。第 8 阶段统一调度主动拒绝一次已完成的 Metal 命令结果，检查 CPU 接管及后续恢复。仅 CPU 组保持相同的输入和时间表，无 GPU 故障注入。设备接管后仍可按时交付增强音频。</p>
</section>
<section>
<h2>音频交付核对</h2><table id="delivery"></table>
<p>应交付帧数等于按时增强、对齐原声回退和缺失之和。逐样本核对实际交付，模型结果与独立的单流 CPU 参考比较，最大绝对误差限值为 5 × 10⁻⁵。最长连续回退或缺失按单路统计。</p>
<p>各阶段按输入计划时刻归属音频帧，按实际观测窗口统计 CPU 时间与设备批次，跨阶段的在途计算可能在后一窗口完成。每轮内部两次独立运行，比较时使用同一轮的两组记录。短测只代表所列设备和工作负载。</p>
</section>
</main>
<script id="data" type="application/json">DATA_HERE</script>
<script>
'use strict';
const el=id=>document.getElementById(id),data=JSON.parse(el('data').textContent);
const labels=['单路','增至 8','增至 32','峰值','GPU 忙','CPU 忙','内存忙','故障','恢复','减至 8','回单路'];
const fmt=(n,d=2)=>n.toLocaleString('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d}),num=n=>fmt(n,0);
const pct=n=>fmt(n*100,2)+'%',put=(id,v)=>el(id).textContent=v;
put('device','Apple M5 Pro　·　macOS '+data.os+'　·　Hush FP32');
put('intro','每次在同一实例内连续增减流，保持一套配置。每阶段计划 '+fmt(data.ms/1000)+' 秒，单路每 10 ms 提交 160 个采样，独立错峰并加入 0～550 µs 输入抖动。');
labels.forEach((v,i)=>el('stage').add(new Option((i+1)+' · '+v,i)));
function table(id,heads,rows){
 const t=el(id);t.replaceChildren();
 const head=t.createTHead().insertRow(),body=t.createTBody();
 heads.forEach(h=>{const th=document.createElement('th');th.textContent=h;th.scope='col';head.append(th)});
 rows.forEach((cells,j)=>{
   const row=body.insertRow();
   [j?'仅 CPU':'统一调度',...cells].forEach((v,i)=>{const td=row.insertCell();td.dataset.label=heads[i];td.textContent=v});
 });
}
function show(){
 const index=+el('stage').value,round=+el('round').value,pair=data.rounds[round-1],key=el('metric').value;
 const x=pair.map(group=>group[index+1]),[a,b]=x;
 const max=Math.max(...pair.flatMap(g=>g.slice(1).map(s=>s[key])),1e-9);
 put('scale','纵轴从 0 至 '+fmt(max)+'　'+el('metric').selectedOptions[0].textContent);
 const plot=el('timeline'),scroll=plot.scrollLeft;
 plot.replaceChildren();
 labels.forEach((label,i)=>{
   const s=pair[0][i+1],t=pair[1][i+1],btn=document.createElement('button');
   const share=s.gpu_steps/Math.max(1,s.cpu_steps+s.gpu_steps);
   btn.setAttribute('aria-pressed',String(index===i));
   btn.title=label+' · 统一调度 '+fmt(s[key])+' · 仅 CPU '+fmt(t[key])+' · GPU 占比 '+pct(share);
   btn.setAttribute('aria-label',btn.title);
   btn.innerHTML='<small>'+String(i+1).padStart(2,'0')+' · '+s.streams+' 路</small><span class="track"><i style="height:'+100*s[key]/max+'%"></i><i style="height:'+100*t[key]/max+'%"></i></span><b>'+label+'</b><span class="rail"><span style="width:'+100*share+'%"></span></span>';
   btn.onclick=()=>{el('stage').value=String(i===index?-1:i);show();plot.children[i].focus({preventScroll:true})};
   plot.append(btn);
 });
 plot.scrollLeft=scroll;
 if(index>=0){
   const btn=plot.children[index];
   plot.scrollLeft=btn.offsetLeft-plot.children[0].offsetLeft-(plot.clientWidth-btn.offsetWidth)/2;
 }
 put('scope','第 '+round+' 轮 · '+(index<0?'全程':labels[index]+' · '+a.streams+' 路')+' · '+fmt(a.wall_ms/1000)+' 秒');
 const diff=1-a.cpu_ms_per_audio_s/b.cpu_ms_per_audio_s;
 put('focus','统一调度的 CPU 用时比仅 CPU '+(diff>=0?'低 ':'高 ')+pct(Math.abs(diff))+'，按时增强率为 '+pct(a.enhanced/a.frames)+'。');
 table('comparison',['执行方式','CPU ms / 音频秒','平均 CPU 核数','就绪 P99 ms','最慢一路 P99 ms','取帧 P99 ms','按时增强帧 / 秒'],
 x.map(r=>[fmt(r.cpu_ms_per_audio_s),fmt(r.average_cpu_cores,3),fmt(r.ready_p99_ms),fmt(r.max_stream_p99_ms)+' · #'+r.worst,fmt(r.read_p99_ms),fmt(r.goodput_fps)]));
 const all=pair[0][0];
 put('fault','本轮全程触发 '+num(all.gpu_failures)+' 次故障，CPU 接管 '+num(all.gpu_takeovers)+' 个模型步，GPU 恢复 '+num(all.gpu_recoveries)+' 次。恢复阶段由 GPU 完成 '+num(pair[0][9].gpu_steps)+' 步。');
 table('devices',['执行方式','CPU 步数','GPU 步数','CPU 批次','GPU 批次','CPU 接管步数','GPU 恢复次数','拒收步数'],
 x.map(r=>[r.cpu_steps,r.gpu_steps,r.cpu_batches,r.gpu_batches,r.gpu_takeovers,r.gpu_recoveries,r.rejected_steps].map(num)));
 table('delivery',['执行方式','应交付帧','按时增强','回退原声','缺失','最长连续未增强','最大绝对误差'],
 x.map(r=>[num(r.frames),num(r.enhanced),num(r.fallback),num(r.missing),num(r.longest_unenhanced),r.max_abs_error.toExponential(2)]));
}
for(const id of ['round','stage','metric'])el(id).onchange=show;
show();
</script>
</html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.series), encoding="utf-8")
