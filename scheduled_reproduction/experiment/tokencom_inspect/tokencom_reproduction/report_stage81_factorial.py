"""Regenerate the Chinese single-seed report and SVG from verified public data."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
from verify_stage81_factorial import verify, SNR, D,C0,C1,O0,O1, NAMES
import json

CLIP=NAMES[3]
TEAL='#00786e'
NAVY='#13374b'
BLUE='#386ab1'
RUST='#b14333'
GREY='#516674'
DARK='#102c3d'


def figure(r):
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1600 940',width='1600',height='940',role='img')
    ET.SubElement(svg,'title').text='提供真实类别后，六个信噪比的 CLIP 变化与两类掩码的范围'
    ET.SubElement(svg,'desc').text='每个点代表10张图的平均配对差。左侧展示类别增益，右侧比较两种包级掩码覆盖的token数和实际错误数。'
    def el(tag,**kw):
        return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
    def text(x,y,s,size=21,color=NAVY,bold=False,align='start'):
        el('text',x=x,y=y,fill=color,font_size=size,font_family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif",
           font_weight=700 if bold else 400,text_anchor=align).text=str(s)
    def line(x,y,u,v,c='#cbd9de',w=2):
        el('line',x1=x,y1=y,x2=u,y2=v,stroke=c,stroke_width=w,stroke_linecap='round')
    el('rect',width=1600,height=940,fill='#f6f9fa')
    text(55,53,'TokCom     /     第 81 阶段     /     历史单种子分析',21,TEAL,True)
    text(55,115,'真实类别对语义恢复的帮助在低信噪比下更大',43,DARK,True)
    text(55,160,'10 张开发图   ×   5 次接收   ×   6 档信噪比      ·      固定生成种子 20261124      ·      300 份已存接收记录',22,GREY)
    for x in (45,815):
        el('rect',x=x,y=202,width=740,height=570,rx=18,fill='white',stroke='#dae5e7')
    text(75,254,'A   提供类别后 CLIP 增加多少',27,DARK,True)
    text(845,254,'B   每帧有多少个位置被标记',27,DARK,True)
    for j,(x,c,label) in enumerate([(80,TEAL,'有类别减无类别'),(360,GREY,'按图重采样的 95% 区间'),
                                     (855,BLUE,'CRC 掩码'),(1070,TEAL,'理想包掩码'),(1300,RUST,'原有错误')]):
        if j==1:line(x,301,x+30,301,c,3)
        else:el('circle',cx=x+10,cy=301,r=7,fill=c)
        text(x+40,308,label,20,GREY)
    top=362
    bot=685
    def pos(v):return 195+v*3930
    for v in [0,.03,.06,.09,.12]:
        x=pos(v)
        line(x,345,x,715,'#bcced2' if not v else '#e8eff2')
        text(x,749,f'{v:.2f}',18,GREY,False,'middle')
    for v in [0,40,80,120,160]:
        x=969+v*3.2
        line(x,345,x,715,'#e8eff2')
        text(x,749,str(v),18,GREY,False,'middle')
    for i,s in enumerate(SNR):
        y=top+i*(bot-top)/5
        b=r['by_snr'][str(s)]
        z=b['effects']['crc_cmi'][CLIP]
        m,l,h=z['mean'],*z['ci95']
        for x in (77,847):text(x,y+8,str(s)+' dB',21,DARK,s in (6,8))
        line(pos(l),y,pos(h),y,GREY,3)
        for v in [l,h]:line(pos(v),y-7,pos(v),y+7,GREY,2)
        el('circle',cx=pos(m),cy=y,r=9,fill=TEAL,stroke='white',stroke_width=2)
        text(749,y+7,f'{m:+.4f}',20,TEAL,True,'end')
        for dy,c,k in [(-9,BLUE,'crc_marked'),(5,TEAL,'oracle_marked')]:
            w=b['mask_counts'][k]/50*3.2
            el('rect',x=969,y=y+dy-4,width=w,height=10,rx=3,fill=c)
        x=969+3.2*b['mask_counts']['original_errors']/50
        el('circle',cx=x,cy=y,r=6.5,fill=RUST,stroke='white',stroke_width=2)
    text(55,830,'A   两种方法共享相同接收数据与 CRC 掩码。每张图先平均 5 次接收，再等权汇总。区间未作多重比较校正。',22,NAVY)
    text(55,880,'B   理想包掩码使用发送端真值，出错一处即标记整个四位置包。它只能用于诊断，接收端无法直接得到。',22,NAVY)
    return ET.tostring(svg,encoding='utf-8',xml_declaration=True)


def report(r):
    blocks=[]
    add=blocks.append
    def table(header,rows):
        pad=['---']+['---:']*(len(header)-1)
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in (header,pad,*rows))
    def fmt(v,metric):
        return f'{v*100:+.2f}' if metric==NAMES[0] else f'{v:+.3f}' if metric==NAMES[1] else f'{v:+.5f}'
    def ci(v,m):return '［'+'，'.join(fmt(x,m) for x in v['ci95'])+'］'
    add('# 真实类别与包级掩码怎样影响图像恢复')
    add('**单种子存档复算。** 从第 62 阶段取出 10 张 Imagenette 开发图在 6 档信噪比下的各 5 次接收。每一份接收都保留直接解码和四种生成配置。共 300 份接收、1,500 份方法评分，生成种子为 20261124。本表没有新增推理，也不计入正在运行的三种子研究。')
    add('**6 dB 的结论对真实类别很敏感。** 固定同一 CRC 掩码，给出真实类别后，10 张图的平均 CLIP 都提高。无类别生成相对直接解码的变化为 −0.01383，95% 区间包含零。有类别时为 +0.05828。两种生成之间相差 +0.07212。')
    add('**8 dB 下，补充类别信息只抵消了部分恢复代价。** 相比无类别生成，CLIP 平均提高 0.01296。相比直接解码，仅增加 0.00093，区间包含零，PSNR 下降 0.613 dB。两种比较的基准不同。')
    add('![六档信噪比的类别增益与掩码覆盖](TokCom_stage81_factorial.svg)')
    add('## 每档信噪比的类别增益')
    rows=[]
    for s,b in r['by_snr'].items():
        m=b['means']
        p=b['effects']['crc_cmi'][CLIP]
        rows.append([s+' dB',*[f'{m[a][CLIP]:.5f}' for a in [D,C0,C1]],fmt(p['mean'],CLIP),ci(p,CLIP),str(p['better_images'])+'/10'])
    add(table(['信噪比','直接 CLIP','无类别 CLIP','有类别 CLIP','有减无','逐点 95% 区间','提高图数'],rows))
    change=r['eight_minus_six']['crc_cmi'][CLIP]
    add(f"同一张图的类别增益在 8 dB 与 6 dB 之间平均相差 {fmt(change['mean'],CLIP)}，配对区间为 {ci(change,CLIP)}。跨档比较使用相同的图像，允许噪声实现不同。")
    add('## 6 dB 与 8 dB 下的配对差异')
    add('每一行取左侧方法减右侧方法。错误率用全部 256 个发送 ID 逐位置核算。PSNR 与 CLIP 越高越好，LPIPS 与残余错误率越低越好。前 3 行的生成路径均使用接收端 CRC。')
    display={'crc_unconditional_vs_direct':'无类别生成 − 直接','crc_supplied_vs_direct':'有类别生成 − 直接','crc_cmi':'有类别 − 无类别（CRC）',
             'oracle_cmi':'有类别 − 无类别（理想包）','mask_with':'理想包 − CRC（有类别）','mask_without':'理想包 − CRC（无类别）',
             'interaction':'两掩码类别增益之差'}
    rows=[]
    for s in ('6','8'):
        for k,v in display.items():
            p=r['by_snr'][s]['effects'][k]
            rows.append([s+' dB',v,*[fmt(p[m]['mean'],m) for m in NAMES],ci(p[CLIP],CLIP)])
    add(table(['信噪比','配对方法','错误率 / 百分点','PSNR / dB','LPIPS','CLIP','CLIP 逐点 95% 区间'],rows))
    add('最后一行用理想包掩码的类别增益减 CRC 掩码的类别增益。负值表示该样本中，提供真实类别对 CRC 路径帮助更大。')
    add('## 掩码的代价')
    rows=[]
    for s,b in r['by_snr'].items():
        c=b['mask_counts']
        rows.append([s+' dB',*[f'{c[k]/50:.2f}' for k in ['original_errors','crc_marked','oracle_marked','crc_only','oracle_only']],c['crc_missed_errors']])
    add(table(['信噪比','原有错误 / 帧','CRC 标记 / 帧','理想包标记 / 帧','仅 CRC / 帧','仅理想包 / 帧','CRC 未覆盖的错误总数'],rows))
    add('理想包掩码将接收包和实际发送包比较，只要 4 个位置中有 1 个不同就标记整包。它仍可能覆盖正确位置，也需要接收端缺少的发送端真值。CRC 覆盖更多位置，6 dB 下仍有 3 个错误位置没有被其标记。掩码差异描述位置覆盖，不能直接等同于校验算法的误判概率。')
    add('## 统计方法与验证')
    add('先在每图内平均 5 次接收，再对 10 张图等权平均。固定重采样种子 7906，以图像为单位整体配对抽样 20,000 次，取 2.5% 与 97.5% 分位点。区间没有多重比较校正。所有对照都来自开发集。类别与控制开销未计入，无法据此推断完整论文曲线或净传输收益。')
    add('从原始接收记录核对掩码并重新统计四条生成路径中的逐位置变化。与第 80 阶段同种子的 100 份重合接收相比，直接解码与有类别 CRC 的错误标记全部吻合，图像评分最大绝对差为 5.96 × 10⁻⁸。公开证据支持重新计算计数、配对差值和区间，不包含模型或原始图像。')
    add('在 GitHub 快照的实验目录运行 §python verify_stage81_factorial.py§ 可核验 196 组配对估计，运行 §python report_stage81_factorial.py§ 可重建本报告和图表。')
    return ('\n\n'.join(blocks)+'\n').replace('§',chr(96)).encode('utf8')


if __name__=='__main__':
    base=Path(__file__).resolve().parent.parent.parent.parent
    cli=argparse.ArgumentParser()
    cli.add_argument('--evidence',type=Path,default=base/'evidence')
    cli.add_argument('--out',type=Path,default=base/'reports')
    args=cli.parse_args()
    verify(args.evidence)
    r=json.loads((args.evidence/'stage81_factorial_summary.json').read_bytes())
    args.out.mkdir(parents=True,exist_ok=True)
    for ext,raw in [('md',report(r)),('svg',figure(r))]:
        path=args.out/('TokCom_stage81_factorial.'+ext)
        path.write_bytes(raw)
        if ext=='svg':ET.parse(path)
