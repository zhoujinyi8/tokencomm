"""Deterministic vector figure for the 40 new images. No plotting dependencies."""
import argparse
from html import escape
from pathlib import Path

from verify_stage84_public import DEFAULT, verify, check, SNRS

INK, MUTED, LINE, PAPER = "#132e36", "#516b70", "#d6e3e3", "#f4f7f5"
COLORS = {6:"#006d61", 8:"#ba4c25"}
COMPARISONS = [("class_effect","整包恢复中加入类别"),
               ("no_class_direct","整包无类别 − 直接"),
               ("supplied_direct","整包有类别 − 直接"),
               ("vote_no_class_direct","全票无类别 − 直接"),
               ("vote_supplied_direct","全票有类别 − 直接")]
CONDS = [("direct","直接解码"),("no_class","整包，无类别"),("supplied","整包，有类别"),
         ("vote_no_class","全票，无类别"),("vote_supplied","全票，有类别")]
W,H = 1540,1100


def render(summary):
    check(summary["complete"] and summary["images"]==40 and summary["verified_scores"]==760,"full panel")
    groups = summary["by_snr"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
             '<title id="title">40 张开发图的类别增益与残余 token 错误率</title>',
             '<desc id="desc">两档信噪比，左侧为按图配对的 CLIP 差值及分层区间，右侧为残余错误率。下方按类别给出每组四张图的平均类别增益。</desc>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" style="font-variant-numeric:tabular-nums">']
    def rect(x,y,w,h,c,r=0):
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{c}"/>')
    def label(x,y,txt,px=18,color=INK,weight=400,anchor="start"):
        parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-weight="{weight}" text-anchor="{anchor}" font-size="{px}" fill="{color}">{escape(str(txt))}</text>')
    def line(x,y,x1,y1,c=LINE,w=1):
        parts.append(f'<path d="M{x:.2f} {y:.2f} L{x1:.2f} {y1:.2f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round" fill="none"/>')
    def dot(x,y,r,c):
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="white" stroke-width="1.5"/>')
    def eff(s,k):
        return groups[str(s)]["effects"][k]["clip_clipped"]
    def ter(s,k):
        return groups[str(s)]["means"][k]["residual_ter"]*100
    rect(0,0,W,H,PAPER)
    rect(0,0,W,155,"#10373a")
    label(50,39,"TokCom    /    40 张追加开发图    ·    10 类    ·    80 帧    ·    3 个生成种子",18,"#b0e5d4",600)
    label(48,102,"类别信息带来的语义增益与重建后的错误率",38,"#ffffff",700)
    for j,s in enumerate(SNRS):
        x=1220+135*j
        rect(x,59,114,46,"#f0f6ef",23)
        dot(x+23,82,8,COLORS[s])
        label(x+41,89,f"{s} dB",21,COLORS[s],700)
    rect(36,182,827,572,"white",20)
    rect(886,182,618,572,"white",20)
    label(64,230,"CLIP 配对差值",26,INK,700)
    label(64,264,"横线为逐项 95% 区间。差值大于零表示左侧条件的 CLIP 更高。",17,MUTED)
    label(915,230,"残余 TER",26,INK,700)
    label(915,264,"直接与发送 ID 逐位置比较，数值越低越好。",17,MUTED)
    all_ci=[c for s in SNRS for k,_ in COMPARISONS for c in eff(s,k)["ci95"]]
    import math
    left=math.floor(min(-.02,min(all_ci))/.02)*.02
    right=math.ceil(max(.02,max(all_ci))/.02)*.02
    def xcoord(t):return 282+(t-left)/(right-left)*433
    upper=math.ceil(max(ter(s,k) for s in SNRS for k,_ in CONDS)/10)*10
    def rx(t):return 1100+288*t/upper
    for j in range(5):
        y=356+78*j
        if j%2==0:
            rect(48,y-35,802,70,"#f7faf9",9)
            rect(899,y-35,593,70,"#f7faf9",9)
    tick_count=round((right-left)/.02)
    for j in range(tick_count+1):
        t=left+j*.02
        x=xcoord(t)
        line(x,317,x,705,"#70878a" if abs(t)<1e-8 else LINE,2 if abs(t)<1e-8 else 1)
        if j%max(1,math.ceil(tick_count/6))==0:
            label(x,307,"0" if abs(t)<1e-8 else f"{t:+.2f}",15,MUTED,400,"middle")
    for j in range(4):
        t=upper*j/3
        line(rx(t),317,rx(t),705)
        label(rx(t),307,f"{t:.0f}%",15,MUTED,400,"middle")
    for j,((key,name),(arm,title)) in enumerate(zip(COMPARISONS,CONDS)):
        y=356+78*j
        label(64,y+6,name,18,INK,600 if j==0 else 400)
        label(915,y+6,title,18)
        for s,offset in ((6,-13),(8,13)):
            yy=y+offset
            item=eff(s,key)
            lo,hi=item["ci95"]
            line(xcoord(lo),yy,xcoord(hi),yy,COLORS[s],4)
            dot(xcoord(item["mean"]),yy,6.5,COLORS[s])
            label(832,yy+6,f"{item['mean']:+.5f}",18,COLORS[s],600,"end")
            val=ter(s,arm)
            rect(rx(0),yy-7,rx(val)-rx(0),14,COLORS[s],4)
            label(1478,yy+6,f"{val:.2f}%",17,COLORS[s],600,"end")
    label(64,735,"首行为提供真实类别减去关闭类别。其余四行均采用直接解码作基线。",16,MUTED)
    label(915,735,"三个生成种子共享一条接收记录。",16,MUTED)
    rect(36,780,1468,222,"white",20)
    label(64,822,"各类别的 CLIP 增益",24,INK,700)
    label(393,822,"每格为四张图的整包恢复均值之差，有类别减无类别，列号为开发集类别编号。",17,MUTED)
    for j in range(10):
        x=184+j*130
        label(x+61,860,f"{j:02}",16,MUTED,500,"middle")
        for s,y in ((6,874),(8,929)):
            v=eff(s,"class_effect")["by_class"][j]
            if j==0:label(65,y+30,f"{s} dB",20,COLORS[s],700)
            bg,fg=("#dff1e9","#105c52") if v>0 else (("#f9e6de","#893f26") if v<0 else (PAPER,MUTED))
            rect(x,y,121,43,bg,6)
            label(x+60.5,y+28,f"{v:+.4f}",18,fg,600,"middle")
    label(48,1043,"按类别有放回抽样 20,000 次，每类固定 4 张图。全票仅在三个生成 ID 相同时替换，其他位置保留接收 ID。",18,INK)
    label(48,1076,"每图每档仅一次接收。真实类别的传输成本未计入。结果限于 Imagenette 开发划分，未用于估计独立测试集表现。",17,MUTED)
    parts.append("</g></svg>")
    return "\n".join(parts)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=DEFAULT)
    p.add_argument("--out",type=Path,default=Path.cwd())
    a=p.parse_args()
    result,_=verify(a.evidence)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"TokCom_stage84_results.svg").write_bytes(render(result).encode("utf8"))
    print("Rebuilt stage84 paired figure")
