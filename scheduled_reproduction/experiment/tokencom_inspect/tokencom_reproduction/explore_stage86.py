"""Offline viewer for an audited prefix of the Stage 86 paired experiment."""
import argparse
import json
from pathlib import Path

from verify_stage86_panel import verify, publish, DEFAULT
from verify_stage84_controls import sha


def dataset(summary,grids):
    n = len(summary["trials"])
    if summary["images"] != 40 or set(grids)!=set(range(n+1)):
        raise ValueError("Unmatched image or trial scope")
    readings = {str(t):{str(s):grids[t][s].tolist() for s in (6,8)} for t in range(n+1)}
    return dict(seeds=summary["seeds"],n=n,grids=readings,steps=summary["per_trial_counts"],
                primary=[summary["additional"]["by_snr"][s]["effects"]["class_effect"]["clip_clipped"]
                         for s in ("6","8")])


def build(summary,grids):
    data = dataset(summary,grids)
    payload = json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)
    if "<" in payload:
        raise ValueError("Invalid inline content")
    return HTML.replace("@@JSON@@",payload).encode("utf-8")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>TokCom · 第二次及后续接收的配对结果</title>
<style>
:root{--fg:#123037;--muted:#49616a;--teal:#006e63;--copper:#ae4928;--line:#d5dfde;--paper:#f3f6f3;--blue:#2a557d}
*{box-sizing:border-box} body{margin:0;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:var(--fg);background:var(--paper);font-variant-numeric:tabular-nums}
.wrap{width:min(1140px,92%);margin:auto}header{background:#12363c;color:white;padding:34px 0}
h1,h2,h3,p{margin:0 0 .55em}h1{font-size:clamp(25px,3.2vw,42px);line-height:1.25;max-width:19em}
h2{font-size:clamp(20px,2vw,27px);letter-spacing:-.03em}h3{font-size:17px}
p{max-width:76ch}header p{color:#d6e6e8}.mono{font:600 13px/1.5 ui-monospace,monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--teal);display:block;margin-bottom:12px}
header .mono{color:#a6e9c7}.grid{display:grid;gap:15px;grid-template-columns:repeat(2,minmax(0,1fr))}.header{display:grid;gap:28px;grid-template-columns:1fr 1fr;align-items:center}
.kpi{padding:15px;border-radius:14px;background:#1a4850;border:1px solid #3f6971}.kpi b{font-size:clamp(23px,2.6vw,37px);color:#c2f5c1;display:block}.kpi small{display:block;font-size:13px;line-height:1.65}
section{margin:31px 0 35px}.card{background:white;border:1px solid var(--line);border-radius:16px;padding:22px;min-width:0}
.flex{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}.note,small{font-size:13px;color:var(--muted)}.kpi small{color:#e0f2f3}
button,select{font:inherit;color:var(--fg);background:#fff;border:1px solid #a5b8b8;border-radius:9px;padding:8px;cursor:pointer;max-width:100%}
button:hover,button:focus-visible{border-color:var(--teal);background:#dff2ee}.controls{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:15px 0}
label{display:grid;gap:4px;min-width:0;font-size:14px;color:var(--muted)}select{width:100%}
#legend{display:flex;gap:18px;margin:8px 0;flex-wrap:wrap;font-size:13px}
#legend span:before{content:"";display:inline-block;width:10px;height:10px;border-radius:100%;background:var(--teal);margin-right:5px}
#legend span+span:before{background:var(--blue);border-radius:1px}
#graph{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
#graph .cluster{display:grid;gap:2px;min-width:0}.unit,.axis{display:grid;grid-template-columns:7.2em 1fr 5em 5em;align-items:center;font-size:13px;gap:7px;min-width:0;width:100%;text-align:right}
.unit{border-radius:7px;border-color:transparent;padding:6px 5px}.axis{padding:1px 5px 7px;color:var(--muted);font-size:13px}
.unit span:first-child,.axis span:first-child{text-align:left}.unit[aria-pressed=true]{background:#e2f3ea;border-color:var(--teal)}
.track{position:relative;height:19px;background:linear-gradient(to right,#f6edeb 0%,#f6edeb 49.8%,#95a6a6 49.8%,#95a6a6 50.3%,#e4f3ed 50.3%,#e4f3ed 100%);border-radius:4px}
.track i{width:8px;height:8px;border-radius:10px;background:var(--teal);position:absolute;top:1px;transform:translateX(-50%)}
.track i+i{background:var(--blue);border-radius:1px;top:10px}.v6{color:var(--teal)}.v8{color:var(--blue)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;padding:9px 4px;border-bottom:1px solid #e4e9e8}th:first-child,td:first-child{text-align:left}th{font-weight:600}
tr.emph{background:#e8f3ef}td.neg{color:var(--copper)}td.pos{color:var(--teal)}
footer{border-top:1px solid var(--line);padding:22px 0 30px;color:var(--muted)}a{color:var(--teal)}
#compareTitle{margin:8px 0}.cells{margin:10px 0}.sub{font-weight:600;color:var(--teal);margin:14px 0 5px}.num{font-size:21px;font-weight:650}
@media(max-width:1020px){.header{grid-template-columns:1fr}.grid.tables{grid-template-columns:1fr}#graph{grid-template-columns:1fr}.card{padding:17px}}
@media(max-width:670px){.controls{grid-template-columns:1fr;gap:8px}.grid{gap:8px}.card{padding:13px 9px}.unit,.axis{font-size:11.5px;gap:3px;grid-template-columns:6.4em minmax(46px,1fr) 4.7em 4.7em}.kpi{padding:10px}.kpi small{font-size:11.5px}th,td{padding:8px 2px;font-size:11.5px}.wrap{width:94%}header{padding:20px 0}.header{gap:8px}}
@media(max-width:380px){.unit,.axis,th,td{font-size:10.5px}.kpi b{font-size:21px}}
</style></head>
<body>
<header><div class="wrap header"><div>
<span class="mono">TokCom　/　06 + 08 dB　/　阶段 86</span>
<h1>再次接收后，类别信息还能改善语义相似度吗？</h1>
<p id="scope"></p>
</div><div><p>新增试次的整包恢复 CLIP 差值 · 有类别减无类别</p><div class="grid" id="primary"></div></div></div></header>
<main class="wrap">
<noscript>打开相同目录中的 Markdown 报告可直接查看各档汇总。</noscript>
<section>
<span class="mono">01　/　逐图配对</span>
<h2>同一张图在两档信噪比下的变化</h2>
<p>先选择要比较的接收记录、生成方法和种子。图中每行对应一张图，点击可查看逐项分数。表头的两个结论始终采用新增试次和三个种子的平均值。</p>
<div class="controls">
<label>信道试次<select id="trial"></select></label>
<label>CLIP 差值<select id="effect">
<option value="3,2">整包有类别 − 整包无类别</option><option value="3,1">整包有类别 − 直接解码</option>
<option value="5,1">全票有类别 − 直接解码</option><option value="4,1">全票无类别 − 直接解码</option>
<option value="5,3">全票有类别 − 整包有类别</option><option value="5,4">全票有类别 − 全票无类别</option>
</select></label>
<label>整包生成种子<select id="seed"></select></label></div>
<div class="card"><div id="legend"><span>6 dB</span><span>8 dB</span></div>
<p class="note" id="scale"></p><h3 id="compareTitle" aria-live="polite"></h3>
<details open><summary>查看 40 张图的差值</summary><div class="cells" id="graph"></div></details>
<p class="note">图号从 00 开始。全票仅在 CRC 掩码内三个候选一致时替换，其余位置保留接收 ID。切换单个种子只会改变整包恢复结果。</p>
</div></section>
<section id="scores">
<span class="mono">02　/　六种输出</span>
<div class="flex"><h2 id="caption"></h2><button id="reset" type="button">查看全部 40 张图均值</button></div>
<div class="grid tables" id="detail"></div></section>
<section>
<span class="mono">03　/　纠错与误改</span>
<h2>哪些改动真正修复了令牌？</h2>
<p>下表使用所选试次的全部 40 张图。整包恢复累计三个种子的全部结果。每个全票决策只记一次。比较时请注意两种方法观察的位置总数不同。</p>
<div class="grid tables" id="changes"></div>
<p class="note">净修正 = 错变对 − 对变错。错换错表示将错误 ID 换成另一个错误 ID。它不会改变 TER。TER 和 LPIPS 越低越好，PSNR 和 CLIP 越高越好。</p>
</section>
<footer>每张图每档每试次使用 1,664 个前向符号。真实类别直接提供，未计传输开销。每档同一试次的三个种子共享一次接收。首次结果已被观察，合并结果仅作描述。区间按类别分层，以图为单位进行 20,000 次配对重采样，未做多重比较校正。全部图像来自同一开发划分。</footer>
</main>
<script type="application/json" id="payload">@@JSON@@</script>
<script>
"use strict";
const e=k=>document.getElementById(k),d=JSON.parse(e("payload").textContent),snrs=[6,8],
names=["丁鱥鱼","史宾格犬","录音机","链锯","教堂","圆号","垃圾车","加油机","高尔夫球","降落伞"],
arms=["仅 VQ","直接解码","整包无类","整包有类","全票无类","全票有类"],codes=["no_class","supplied","vote_no_class","vote_supplied"],
idx=Array.from({length:40},(_,i)=>i),all=Array.from({length:d.n+1},(_,i)=>i);
const signed=(x,k=5)=>(x>0?"+":"")+x.toFixed(k),avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length,
vector=rows=>[0,1,2,3].map(k=>avg(rows.map(x=>x[k]))),label=i=>String(i).padStart(2,"0")+" "+names[i%10];
let focusImage=null,chosen=[],rows={};
e("scope").textContent="40 张开发图，每类 4 张。已完成 4 次计划追加接收中的 "+d.n+" 次，共新增 "+d.n*480+" 份生成结果。试次 0 为首次接收。";
e("primary").innerHTML=d.primary.map((r,j)=>'<div class="kpi">'+snrs[j]+' dB<b>'+signed(r.mean)+'</b><small>95% 区间<br>'+signed(r.ci95[0])+' 至 '+signed(r.ci95[1])+'</small><small>'+r.improved_images+' / 40 张提高</small></div>').join("");
e("trial").add(new Option("新增试次均值","new"));
e("trial").add(new Option("全部试次均值（含首次）","all"));
all.forEach(t=>e("trial").add(new Option(t?"试次 "+t:"首次接收 · 0",String(t))));
e("seed").add(new Option("三个种子均值","all"));d.seeds.forEach((s,j)=>e("seed").add(new Option(String(s),String(j))));
function measure(t,s,i){
 const a=d.grids[t][s][i],q=e("seed").value,p=k=>q==="all"?vector(a.slice(k,k+3)):a[k+Number(q)];
 return [a[0],a[1],p(2),p(5),a[8],a[9]];
}
function table(title,heads,lines){
 return '<div class="card"><h3>'+title+'</h3><table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join("")+
 '</tr></thead><tbody>'+lines.join("")+'</tbody></table></div>';
}
function details(){
 const k=focusImage;
 e("caption").textContent=k===null?"全部 40 张图的平均表现":"图 "+label(k);
 e("detail").innerHTML=snrs.map(s=>table(s+' dB',["方法","TER ↓","PSNR ↑","LPIPS ↓","CLIP ↑"],arms.map((name,a)=>{
  const v=k===null?vector(idx.map(i=>rows[s][i][a])):rows[s][k][a];
  return '<tr class="'+(a===1?"emph":"")+'"><th>'+name+'</th><td>'+(v[0]*100).toFixed(2)+'%</td><td>'+v[1].toFixed(3)+'</td><td>'+v[2].toFixed(5)+'</td><td>'+v[3].toFixed(5)+'</td></tr>';
 }))).join("");
 document.querySelectorAll(".unit").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.i)===k)));
}
function redraw(){
 const t=e("trial").value;
 chosen=t==="all"?all:t==="new"?all.slice(1):[Number(t)];
 const [left,right]=e("effect").value.split(",").map(Number);
 let diff={};
 for(let s of snrs){
  rows[s]=idx.map(i=>{let ms=chosen.map(t=>measure(t,s,i));return arms.map((_,a)=>vector(ms.map(r=>r[a])))});
  diff[s]=rows[s].map(x=>x[left][3]-x[right][3]);
 }
 const span=Math.max(0.01,Math.ceil(100*Math.max(...diff[6].concat(diff[8]).map(Math.abs)))/100);
 const pos=x=>(50+43*x/span).toFixed(4)+"%";
 e("scale").textContent="两档共用刻度，范围 ±"+span.toFixed(2)+"。中线为零，右侧表示左边的方法得分更高。";
 e("compareTitle").textContent=snrs.map(s=>s+" dB 均值 "+signed(avg(diff[s]))+"，"+diff[s].filter(x=>x>1e-12).length+" 张提高").join("　·　");
 e("graph").innerHTML=[0,20].map(j=>'<div class="cluster"><div class="axis"><span>图像</span><span></span><span>6 dB</span><span>8 dB</span></div>'+idx.slice(j,j+20).map(i=>
  '<button type="button" class="unit" data-i="'+i+'"><span>'+label(i)+'</span><span class="track" aria-hidden="true"><i style="left:'+pos(diff[6][i])+'"></i><i style="left:'+pos(diff[8][i])+'"></i></span><span class="v6">'+signed(diff[6][i],4)+'</span><span class="v8">'+signed(diff[8][i],4)+'</span></button>').join("")+'</div>').join("");
 e("changes").innerHTML=snrs.map(s=>table(s+' dB',["方法","总位置","错变对","对变错","错换错","净修正"],codes.map((a,j)=>{
  const sum=k=>chosen.reduce((z,t)=>z+d.steps[t][s][a][k],0),net=sum("net_corrected");
  return '<tr><th>'+arms[j+2]+'</th>'+["positions","repaired","spoiled","wrong_to_different_wrong"].map(k=>'<td>'+sum(k)+'</td>').join("")+
  '<td class="'+(net<0?"neg":"pos")+'">'+signed(net,0)+'</td></tr>';
 }))).join("");
 details();
}
for(const id of ["trial","seed","effect"])e(id).addEventListener("change",redraw);
e("graph").addEventListener("click",event=>{const b=event.target.closest(".unit");if(!b)return;focusImage=Number(b.dataset.i);details();e("scores").scrollIntoView({block:"start"})});
e("reset").onclick=()=>{focusImage=null;details()};
redraw();
</script></body></html>
"""


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--through-trial",type=int,choices=(1,2,3,4),required=True)
    cli.add_argument("--evidence",type=Path,default=DEFAULT)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    n=args.through_trial
    summary, grids=verify(args.evidence,n)
    content=build(summary,grids)
    path=args.out/f"TokCom_stage86_t{n}_explorer.html"
    publish({path:content},True)
    print("Verified interactive report",path.name,len(content),sha(content))
