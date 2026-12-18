"""Turn the final Markdown acceptance ledger into a standalone searchable report."""
import argparse
from collections import Counter
from html import escape, unescape
from pathlib import Path
import posixpath
import re
from urllib.parse import urlsplit


TOKEN = re.compile(r"`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\(([^)]+)\)|<br\s*/?>", re.I)
HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
COLUMNS = ("编号", "验收项目", "如何解决", "验证结果", "结论", "证据")
TONES = {"已验证": "mint", "有限验证": "gold", "按约定替代": "blue", "未达到": "red"}


def inline(value):
    """Escape raw HTML. Only the report's small Markdown vocabulary is active."""
    parts = []
    start = 0
    for match in TOKEN.finditer(value):
        parts.append(escape(value[start:match.start()]))
        code, strong, label, link = match.groups()
        if code is not None:
            parts.append("<code>" + escape(code) + "</code>")
        elif strong is not None:
            parts.append("<strong>" + inline(strong) + "</strong>")
        elif label is not None:
            link = link.strip()
            parsed = urlsplit(link)
            if (parsed.scheme.lower() not in ("", "https", "http") or
                    (not parsed.scheme and parsed.netloc) or "\\" in link or
                    any(ord(c) < 32 for c in link)):
                raise ValueError(f"unsupported evidence link {link!r}")
            # The source lives in studies/ and the HTML sits one level above it.
            if not parsed.scheme and parsed.path and not parsed.path.startswith("/"):
                path = posixpath.normpath(posixpath.join("studies", parsed.path))
                link = parsed._replace(path=path).geturl()
            parts.append(f'<a href="{escape(link)}">{inline(label)}</a>')
        else:
            parts.append("<br>")
        start = match.end()
    return "".join(parts) + escape(value[start:])


def plain(value):
    return unescape(re.sub(r"<[^>]+>", "", inline(value))).strip()


def cells(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith(r"\|"):
        line = line[:-1]
    fields, buf, quoted, escaped = [], [], False, False
    for char in line:
        if escaped:
            if char != "|":
                buf.append("\\")
            buf.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "`":
            quoted = not quoted
            buf.append(char)
        elif char == "|" and not quoted:
            fields.append("".join(buf).strip())
            buf.clear()
        else:
            buf.append(char)
    if escaped:
        buf.append("\\")
    return fields + ["".join(buf).strip()]


def is_separator(line):
    return "|" in line and all(re.fullmatch(r":?-+:?", x) for x in cells(line))


def table(head, rows):
    header = "".join(f'<th scope="col">{inline(v)}</th>' for v in head)
    body = "".join("<tr>" + "".join(f"<td>{inline(v)}</td>" for v in row) + "</tr>"
                   for row in rows)
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(plain(head[0]))}">'
            f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>")


def card(row, seen, counts):
    number, issue, remedy, result, verdict, evidence = row
    label = plain(number)
    if not re.fullmatch(r"\d{1,2}", label) or not 1 <= int(label) <= 30:
        raise ValueError(f"invalid item number {label!r}")
    key = f"{int(label):02d}"
    if key in seen:
        raise ValueError(f"duplicate item {key}")
    status = plain(verdict)
    if not all(plain(v) for v in row):
        raise ValueError(f"empty field in item {key}")
    seen.add(key)
    counts[status] += 1
    tone = TONES.get(status, "neutral")
    return f'''<article class="item" id="item-{key}" data-number="{key}" data-status="{escape(status)}">
<div class="top"><span class="number">{key}</span><h3>{inline(issue)}</h3>
<span class="verdict {tone}">{inline(verdict)}</span></div>
<div class="detail"><div><h4>如何解决</h4><p>{inline(remedy)}</p></div>
<div><h4>验证结果</h4><p>{inline(result)}</p></div></div>
<footer><span>证据</span><div>{inline(evidence)}</div></footer></article>'''


def render(markdown):
    lines = markdown.lstrip("\ufeff").splitlines()
    seen, counts = set(), Counter()
    title = None
    groups = [[]]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line in ("---", "***"):
            continue
        h = HEADING.match(line)
        if h:
            level, name = len(h[1]), h[2].strip()
            if level == 1:
                if title is not None:
                    raise ValueError("expected a single report title")
                title = name
            else:
                if level == 2:
                    groups.append([])
                groups[-1].append(f'<h{level}>{inline(name)}</h{level}>')
            continue
        if "|" in line and i < len(lines) and is_separator(lines[i]):
            header = cells(line)
            if len(cells(lines[i])) != len(header):
                raise ValueError(f"wrong table width at line {i}")
            i += 1
            rows = []
            while i < len(lines) and "|" in lines[i] and not HEADING.match(lines[i].strip()):
                row = cells(lines[i])
                if len(row) != len(header):
                    raise ValueError(f"wrong column count at line {i+1}")
                rows.append(row)
                i += 1
            if tuple(map(plain, header)) == COLUMNS:
                groups[-1].extend(card(row, seen, counts) for row in rows)
            else:
                groups[-1].append(table(header, rows))
            continue
        if line.startswith(("- ", "* ")):
            items = [inline(line[2:])]
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ")):
                items.append(inline(lines[i].strip()[2:]))
                i += 1
            groups[-1].append("<ul><li>" + "</li><li>".join(items) + "</li></ul>")
        elif line.startswith("> "):
            groups[-1].append("<blockquote>"+inline(line[2:])+"</blockquote>")
        else:
            groups[-1].append("<p>"+inline(line)+"</p>")
    if not title:
        raise ValueError("missing report title")
    missing = sorted({f"{i:02d}" for i in range(1, 31)} - seen)
    if missing:
        raise ValueError("missing acceptance items: "+", ".join(missing))
    buttons = [f'<button data-status="" aria-pressed="true">全部 <b>{len(seen)}</b></button>']
    for status, count in counts.items():
        tone = TONES.get(status, "neutral")
        buttons.append(f'<button data-status="{escape(status)}" class="{tone}" '
                       f'aria-pressed="false">{escape(status)} <b>{count}</b></button>')
    intro, sections = groups[0], groups[1:]
    # A ledger can begin immediately below its title, without a level-two heading.
    first = next((i for i, x in enumerate(intro) if x.startswith("<article")), len(intro))
    if first < len(intro):
        sections.insert(0, intro[first:])
        intro = intro[:first]
    body = "".join('<section class="group">'+"\n".join(section)+"</section>" for section in sections)
    values = {"TITLE": inline(title), "PLAIN": escape(plain(title)), "INTRO": "\n".join(intro),
              "BUTTONS": "".join(buttons), "SECTIONS": body, "TOTAL": str(len(seen))}
    return re.sub(r"__(TITLE|PLAIN|INTRO|BUTTONS|SECTIONS|TOTAL)__", lambda m: values[m[1]], HTML)


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';connect-src 'none';base-uri 'none';form-action 'none'">
<title>__PLAIN__</title>
<style>
:root{--bg:#08121e;--panel:#101f30;--ink:#edf5ff;--muted:#afc4d9;--line:#2b4258;--mint:#71e6bf;--sky:#90bdff;--gold:#ffbe70;--red:#ff9b9b;--mono:ui-monospace,"SF Mono",Menlo,monospace}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main{width:min(1190px,92%);margin:auto;padding:32px 0 64px}
.brand,.top,.bar,#filters,footer,.search{display:flex;gap:12px;align-items:center}
.brand{color:var(--mint);font-size:16px;font-weight:650;letter-spacing:.025em}
.brand svg{width:32px}
h1,h2,h3,h4,p,blockquote{margin:0}h1{font-size:clamp(26px,3.4vw,43px);line-height:1.27;letter-spacing:-.035em;margin:16px 0}
header p,section>p,li{color:var(--muted);max-width:96ch}
header p+p,section>p+p{margin-top:6px}
a{color:var(--sky);text-decoration-thickness:1px;text-underline-offset:4px}
a:hover{color:var(--mint)}strong{color:var(--ink)}
code{font: .92em/1.55 var(--mono);color:#b9dcff;overflow-wrap:anywhere}
button,input{background:#112338;color:var(--ink);border:1px solid #435e79;border-radius:9px;font:inherit;font-size:14px;padding:8px 14px;min-height:44px}
button{font-weight:550;cursor:pointer;touch-action:manipulation}
button:hover{border-color:var(--mint)}button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid var(--sky);outline-offset:3px}
nav{margin:22px 0 0;border-block:1px solid var(--line);padding:16px 0 12px}
.bar{flex-wrap:wrap;justify-content:space-between}.search{flex:auto}
.search input{flex:1;min-width:0;max-width:520px;background:var(--bg);font-size:16px}
#filters{gap:8px;flex-wrap:wrap;margin-top:12px}
#filters button{color:var(--ink);background:transparent}
#filters b{padding-left:6px;font:650 16px var(--mono);color:var(--tone,var(--mint))}
#filters button[aria-pressed=true]{background:#143d39;border-color:#70dfbd;box-shadow:inset 0 0 0 1px #70dfbd}
#count{font-size:14px;color:var(--muted);margin-top:9px}
.mint{--tone:var(--mint)}.gold{--tone:var(--gold)}.blue{--tone:var(--sky)}.red{--tone:var(--red)}.neutral{--tone:var(--ink)}
section{margin-top:32px}h2{font-size:clamp(20px,2vw,26px);line-height:1.42;margin-bottom:12px;letter-spacing:-.02em}
h3{font-size:18px;line-height:1.5}section>h3{margin:16px 0 8px}
h4,footer>span{color:var(--muted);font-size:13px;font-weight:600}
.item{background:var(--panel);border:1px solid var(--line);border-radius:15px;margin:12px 0 16px;padding:19px 23px;break-inside:avoid;scroll-margin:18px}
.top{align-items:baseline}.top h3{flex:1}.number{font:600 18px var(--mono);color:var(--mint)}
.verdict{color:var(--tone);font-size:14px;font-weight:600;padding:2px 11px;border:1px solid;border-radius:8px}.verdict strong{color:inherit}
.detail{display:grid;grid-template-columns:1fr 1fr;gap:14px 34px;padding:14px 0}
.detail p{margin-top:3px}.detail>div{min-width:0}
footer{border-top:1px solid var(--line);padding-top:10px;align-items:baseline;font-size:14px}footer>span{flex:none}
footer a{display:inline-block;margin-right:5px;padding-block:2px}
blockquote{border-left:3px solid var(--mint);margin:12px 0;padding-left:16px;color:var(--muted)}
.scroll{overflow:auto;border:1px solid var(--line);border-radius:12px;margin:12px 0}
table{width:100%;border-collapse:collapse;font-size:15px}th,td{padding:10px 13px;vertical-align:top;text-align:left;border-bottom:1px solid var(--line)}
th{background:#142d3c;white-space:nowrap}tr:last-child td{border:0}
#empty{padding:30px 0;color:var(--muted)}
@media(max-width:760px){
 main{padding-top:18px;width:93%}.detail{grid-template-columns:1fr}
 .item{padding:15px}.top{display:grid;grid-template-columns:auto 1fr;gap:6px 10px}
 .top h3{grid-column:1/-1;grid-row:2}.verdict{justify-self:start}
 .bar{gap:8px}.search{width:100%;gap:8px}#filters{gap:7px}button{padding:8px 11px}
 .search label{font-size:14px}footer{display:block}footer>span{display:block;margin-bottom:3px}footer a{padding:6px 0}
}
@media print{
 @page{margin:15mm}
 :root{--ink:#101828;--muted:#36455c;--bg:white;--panel:white;--line:#c5cfdb;--mint:#04654f;--sky:#12477a;--gold:#855400;--red:#862121}
 main{width:100%;padding:0}body{font-size:10pt;line-height:1.45}
 nav,.brand,#empty{display:none!important}h1{font-size:20pt}h2{font-size:15pt}h3{font-size:12pt}h2,h3,h4{break-after:avoid}
 .item{margin:8pt 0;padding:9pt;border-radius:4pt}.detail{gap:14pt;padding:7pt 0;grid-template-columns:1fr 1fr}
 .top{display:flex}.verdict,footer,h4,footer>span{font-size:9pt}
 code,th{color:var(--ink);background:white}.scroll{overflow:visible}table{font-size:9pt}th,td{padding:5pt}
}
</style>
</head>
<body><main>
<header>
<div class="brand"><svg viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M2 16v4m8-11v18m8-24v30m8-22v14m8-18v22m8-14v6"/></svg>声流 Runtime</div>
<h1>__TITLE__</h1>__INTRO__
</header>
<nav aria-label="筛选验收项">
<div class="bar"><div class="search"><label for="search">搜索</label><input id="search" type="search" placeholder="编号、问题、方案或证据" autocomplete="off"><button id="clear">清除</button></div>
<button id="print">打印当前结果</button></div>
<div id="filters" role="group" aria-label="按结论筛选">__BUTTONS__</div>
<p id="count" role="status">共 __TOTAL__ 项</p>
</nav>
<p id="empty" hidden>没有匹配的验收项。请清除筛选条件，或换一个关键词。</p>
<div id="sections">__SECTIONS__</div>
</main>
<script>
'use strict';
const $=id=>document.getElementById(id);
const cards=Array.from(document.querySelectorAll('article.item'));
const groups=Array.from(document.querySelectorAll('section.group'));
const filters=Array.from(document.querySelectorAll('#filters button'));
const normalize=s=>s.normalize('NFKC').toLocaleLowerCase().replace(/\s+/g,' ').trim();
const texts=cards.map(c=>normalize(c.innerText+' '+Array.from(c.querySelectorAll('a'),a=>a.getAttribute('href')).join(' ')));
let statusFilter='';
function filter(){
 const query=normalize($('search').value),terms=query.split(' ').filter(Boolean);
 let visible=0;
 cards.forEach((c,i)=>{
  const found=(!statusFilter||c.dataset.status===statusFilter)&&terms.every(t=>texts[i].includes(t));
  c.hidden=!found;
  if(found)visible++;
 });
 for(const section of groups){
  const items=section.querySelectorAll('article');
  section.hidden=items.length?!section.querySelector('article:not([hidden])'):!!(statusFilter||query);
 }
 for(const b of filters)b.setAttribute('aria-pressed',String(statusFilter===b.dataset.status));
 $('count').textContent='显示 '+visible+' / '+cards.length+' 项';
 $('empty').hidden=visible!==0;$('print').disabled=!visible;
}
for(const b of filters)b.onclick=()=>{statusFilter=b.dataset.status;filter()};
$('search').oninput=filter;
$('clear').onclick=()=>{$('search').value='';statusFilter='';filter();$('search').focus()};
$('print').onclick=()=>window.print();
filter();
</script>
</body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    print(render(parser.parse_args().input.read_text(encoding="utf-8")))
