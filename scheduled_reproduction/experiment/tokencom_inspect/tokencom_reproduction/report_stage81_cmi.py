"""Generate the 6/8 dB three-seed class ablation report from public evidence."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
from verify_stage81_cmi import verify, SEEDS, NAMES
from report_stage81_factorial import NAVY, DARK, TEAL, RUST, BLUE, GREY


def fmt(v,metric):
    return f'{v*100:+.2f}' if metric==NAMES[0] else f'{v:+.3f}' if metric==NAMES[1] else f'{v:+.5f}'


CLIP=NAMES[-1]


def figure(r):
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1600 965',width='1600',height='965',role='img')
    ET.SubElement(svg,'title').text='相同接收与生成种子，比较提供和不提供类别时的恢复效果'
    def el(tag,**kw):
        return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
    def text(x,y,s,size=21,color=NAVY,bold=False,align='start'):
        el('text',x=x,y=y,fill=color,font_size=size,font_family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif",
           font_weight=700 if bold else 400,text_anchor=align).text=str(s)
    def line(x,y,u,v,c='#cbd9de',w=2):
        el('line',x1=x,y1=y,x2=u,y2=v,stroke=c,stroke_width=w,stroke_linecap='round')
    el('rect',width=1600,height=965,fill='#f5f8f9')
    text(60,55,'TokCom      /      6 dB 与 8 dB      /      第 81 阶段',21,TEAL,True)
    text(60,120,'同一次接收，提供真实类别会改变什么？',45,DARK,True)
    text(60,168,'10 张图像     ×     2 档信噪比     ×     3 个生成种子       ·       每档每图使用同一份接收记录（trial 1）',23,GREY)
    names=['残余错误率 ↓','PSNR ↑','LPIPS ↓','CLIP ↑']
    for j,s in enumerate(['6','8']):
        b=r['by_snr'][s]
        x=44+766*j
        el('rect',x=x,y=206,width=740,height=595,rx=18,fill='white',stroke='#dce7e8')
        text(x+30,257,s+' dB',32,DARK,True)
        text(x+704,255,'30 对生成结果  /  10 张图',20,GREY,False,'end')
        cols=[155,291,427,570,704]
        for k,title in enumerate(['指标','直接解码','无类别','有类别','有减无']):
            text(x+cols[k],313,title,20,GREY,True,'end')
        line(x+32,332,x+705,332)
        for i,m in enumerate(NAMES):
            y=383+i*102
            text(x+cols[0],y,names[i],19,NAVY,True,'end')
            def score(v):return f'{v:.2%}' if i==0 else f'{v:.3f}' if i==1 else f'{v:.5f}'
            for k,key in enumerate(['direct','generated','supplied_class']):
                text(x+cols[k+1],y,score(b[key][m]),22,NAVY,False,'end')
            p=b['supplied_minus_absent'][m]
            direction=-1 if i in [0,2] else 1
            def color(v):return TEAL if v*direction>0 else RUST if v*direction<0 else GREY
            text(x+cols[-1],y,fmt(p['mean'],m),22,color(p['mean']),True,'end')
            for idx,v in enumerate(p['by_image']):
                marker=el('circle',cx=x+189+24*idx,cy=y+35,r=7.5,fill=color(v))
                ET.SubElement(marker,'title').text=f'图 {idx} · 有减无 {fmt(v,m)}'
            text(x+706,y+42,"改善 "+str(p['better_images'])+"/10 张图",18,GREY,False,'end')
            if i<3:line(x+31,y+65,x+704,y+65,'#e8eff1',1)
        text(x+35,775,'每对生成结果平均有 '+f"{b['mean_changed_with_class']:.2f}"+' 个位置的 ID 改变',20,BLUE,True)
    text(60,856,'每个圆点代表一张图的三种子均值。绿色表示有类别时改善，橙色表示退化，灰色表示持平。',22,NAVY)
    text(60,905,'差值取有类别减无类别。错误率差值用百分点，PSNR 用 dB。仅为开发集的单次接收对照，未计类别开销。',22,NAVY)
    return ET.tostring(svg,encoding='utf-8',xml_declaration=True)


def build(r):
    blocks=[]
    add=blocks.append
    def table(header,rows):
        pad=['---']+['---:']*(len(header)-1)
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in (header,pad,*rows))
    def ci(p,k):return '［'+'，'.join(fmt(x,k) for x in p['ci95'])+'］'
    title=['错误率 / 百分点','PSNR / dB','LPIPS','CLIP']
    add('# 真实类别对 6 dB 与 8 dB 恢复结果的影响')
    add('**首批 60 组新推理已完成。** 10 张开发图、两个信噪比，每档每图使用已存的第二次接收（trial 1），每份输入用三个固定种子。新增 60 次无类别生成，对应上轮 60 次有类别生成。直接解码共有 20 份。其余 4 次接收共 240 组仍待完成。')
    for s,b in r['by_snr'].items():
        d=b['supplied_minus_absent'][CLIP]
        a=b['paired_generated_minus_direct'][CLIP]['mean']
        t=b['supplied_minus_direct'][CLIP]['mean']
        sign='区间包含零' if d['ci95'][0]<=0<=d['ci95'][1] else '区间在零以上' if d['mean']>0 else '区间在零以下'
        add(f"**{s} dB** 下，以直接解码为基准，无类别生成的 CLIP 变化为 {a:+.5f}，有类别时为 {t:+.5f}。在相同输入和相同种子下，提供真实类别使 CLIP 平均变化 {d['mean']:+.5f}，逐点 95% 区间为 {ci(d,CLIP)}，{sign}。{d['better_images']} 张图的三种子平均 CLIP 提高，其中 {b['all_seeds_improved'][CLIP]} 张图在三个种子上均提高。")
    add('![三种子与类别信息配对对照](TokCom_stage81_trial1.svg)')
    add('## 方法均值')
    rows=[]
    for s,b in r['by_snr'].items():
        for a,kind in [('直接解码','direct'),('无类别','generated'),('有类别','supplied_class')]:
            v=b[kind]
            rows.append([s+' dB',a,f"{v[NAMES[0]]:.2%}",f"{v[NAMES[1]]:.3f}",*[f'{v[k]:.5f}' for k in NAMES[2:]]])
    add(table(['信噪比','解码方法','残余错误率 ↓','PSNR / dB ↑','LPIPS ↓','CLIP ↑'],rows))
    add('## 提供真实类别后的变化')
    add('差值统一按有类别减无类别计算。错误率与 LPIPS 越低越好。PSNR 与 CLIP 越高越好。图数按每张图的三种子均值判断。')
    rows=[]
    for s,b in r['by_snr'].items():
        for k,n in zip(NAMES,title):
            v=b['supplied_minus_absent'][k]
            rows.append([s+' dB',n,fmt(v['mean'],k),ci(v,k),*[fmt(b['supplied_minus_absent_by_seed'][str(z)][k],k) for z in SEEDS],str(v['better_images'])+'/10'])
    add(table(['信噪比','指标','均值','逐点 95% 区间',*SEEDS,'改善图数'],rows))
    p=r['class_effect_8_minus_6'][CLIP]
    add(f"类别对 CLIP 的作用在 8 dB 相对 6 dB 的变化为 {fmt(p['mean'],CLIP)}，配对区间为 {ci(p,CLIP)}。")
    add('## 类别信息改变了哪些位置')
    rows=[]
    for s,b in r['by_snr'].items():
        p=b['class_changes']
        rows.append([s+' dB',*[f'{p[n]/30:.2f}' for n in ['changed','fixed','spoiled','changed_both_wrong']],f"{b['changed_fraction_in_mask']:.2%}"])
    add(table(['每帧均值','ID 不同','错变对','对变错','换了 ID 但仍错','掩码内变化占比'],rows))
    add('对错以实际发送 ID 为准。每个原始接收输入和 CRC 掩码固定不变。每行的 ID 不同数等于后三类计数之和，表中各项分别四舍五入。')
    add('## 核验与适用范围')
    add(f"无类别配置将 w 设为 0，在 {r['classes_dropped_steps']:,} 个生成步骤逐次确认类别被屏蔽。选定两档信噪比各一条对照，将占位标签从 0 改为 999 后，输出 ID 全部相同。两个额外检查不重复计入 60 组实验。历史种子 20261124 的 20 个基准输出共 5,120 个 ID 全部相同。两条生成路径的图像评分与历史基准最大绝对偏差为 {r['historical_max_abs_drift']:.5g}。")
    add('图像先在种子内配对，随后对 10 张图等权平均。区间以图为单位成对重采样 20,000 次，种子 7906。未作多重比较校正，不能将种子当作独立图像。重复使用历史接收记录，未新增物理层模拟或训练。真实类别的传输开销没有计入。')
    add('另见[六档单种子历史分析](TokCom_stage81_factorial.md)。该表固定一个种子并平均五次接收，本表固定一次接收并平均三个种子。两组数据部分重合，不能合并为独立样本。')
    add('在 GitHub 快照的实验目录中运行 §python verify_stage81_cmi.py --trial1§，可从逐位置相等性标志和图像评分复算差异、计数与区间。运行 §python report_stage81_cmi.py§ 可重建表格和图。公开数据不包含图像、原始 ID 或权重。')
    return ('\n\n'.join(blocks)+'\n').replace('§',chr(96)).encode('utf8')


if __name__=='__main__':
    base=Path(__file__).resolve().parent.parent.parent.parent
    cli=argparse.ArgumentParser()
    cli.add_argument('--evidence',type=Path,default=base/'evidence')
    cli.add_argument('--out',type=Path,default=base/'reports')
    args=cli.parse_args()
    r=verify(args.evidence,trial1=True)
    args.out.mkdir(parents=True,exist_ok=True)
    for ext,raw in [('md',build(r)),('svg',figure(r))]:
        path=args.out/('TokCom_stage81_trial1.'+ext)
        path.write_bytes(raw)
        if ext=='svg':ET.parse(path)
