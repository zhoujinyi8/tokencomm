"""Render the complete public stage72 audit with the Python standard library.

Run as python plot_stage77_transport.py [--input PATH] [--output PATH].
The output is rebuilt solely from the published audit. No cached images,
model, private paths or local fonts are required for chart construction.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'runs/stage72_policy_audit.json'
OUTPUT = ROOT.parents[2] / 'outputs/TokCom_stage77_transport.svg'
SNR = ('6.0','6.5','7.0','7.5','8.0','9.0')
POLICIES = {
    'header': ('仅报头','#255E99'),
    'header_z': ('报头 + z 流','#007867'),
    'header_front': ('报头 + 等包数前段','#A84A1C'),
}
NAVY, MUTED, RULE = '#142F46', '#4E6579', '#D7E2E9'
COST = 'mean_forward_qam_symbols'
COST_MIN, COST_MAX = 1600, 2800
FONT = "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', sans-serif"
NUM = "Consolas, 'DejaVu Sans Mono', monospace"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def require_unique(pairs):
    check(len(pairs)==len(dict(pairs)), 'Duplicate JSON keys')
    return dict(pairs)


def verify_row(row, n):
    for key in ('frames','decoded','byte_exact','erasures','decoded_corrupted'):
        check(type(row[key]) is int, 'Missing or invalid count: '+key)
    check(row['frames']==n and 0<=row['byte_exact']<=row['decoded']<=n, 'Incomplete or invalid frame counts')
    check(row['erasures']==n-row['decoded'], 'Unaccounted erasures')
    check(row['decoded_corrupted']==row['decoded']-row['byte_exact'], 'Invalid count of non-exact outputs')
    check(type(row[COST]) in (float,int) and isfinite(row[COST]) and COST_MIN<=row[COST]<=COST_MAX,
          'Forward cost absent or outside plotting range')
    check(isclose(row[COST]*n/26, round(row[COST]*n/26), abs_tol=1e-8), 'Nonintegral packet count')


def validate(data):
    check(data['stage']==72 and data['integrity_passed'] is True and data['policy_frames']==900,
          'Require a complete stage72 audit')
    check(data['quality_imputed'] is False and data['feedback_airtime_included'] is False,
          'Metric or cost convention changed')
    check(type(data['distinct_decodes']) is int and 0<data['distinct_decodes']<=900 and
          data['distinct_decodes']+data['reused_occurrences']==900, 'Decode reuse mismatch')
    policies = data['per_policy']
    check(set(policies)==set(POLICIES), 'Unexpected policies')
    for key,policy in policies.items():
        verify_row(policy,300)
        groups = policy['per_snr']
        check(set(groups)==set(SNR), 'Expected all six SNR groups for '+key)
        for row in groups.values():
            verify_row(row,50)
        for field in ('decoded','byte_exact','erasures','decoded_corrupted'):
            check(sum(r[field] for r in groups.values())==policy[field], 'Mismatched total: '+field)
        check(isclose(sum(r[COST]*r['frames'] for r in groups.values())/300,policy[COST],
                      abs_tol=1e-8,rel_tol=0), 'Mismatched pooled cost')
    return policies


def render(source=SOURCE, output=OUTPUT):
    raw = source.read_bytes()
    data = json.loads(raw, object_pairs_hook=require_unique)
    policies = validate(data)
    digest = sha256(raw).hexdigest()
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='1920', height='1080',
                     viewBox='0 0 1920 1080', role='img', **{'aria-labelledby':'title desc'})
    ET.SubElement(svg,'title',id='title').text = '三种重传方案的图像输出覆盖率、整帧字节正确率和平均前向开销'
    totals = [f"{label}输出 {policies[k]['decoded']} 帧，字节完全一致 {policies[k]['byte_exact']} 帧"
              for k,(label,_) in POLICIES.items()]
    ET.SubElement(svg,'desc',id='desc').text = '每种方案均有 300 帧。'+'。'.join(totals)+'。每档信噪比各 50 帧。'
    ET.SubElement(svg,'metadata').text = 'stage72_policy_audit.json SHA-256 '+digest

    def add(kind, **attrs):
        return ET.SubElement(svg,kind,{k.replace('_','-'):str(v) for k,v in attrs.items()})

    def text(x,y,label,size=20,color=NAVY,bold=False,anchor='start',numeric=False):
        add('text',x=x,y=y,font_size=size,fill=color,font_family=NUM if numeric else FONT,
            font_weight=700 if bold else 400,text_anchor=anchor).text = str(label)

    def line(x1,y1,x2,y2,color=RULE,width=1):
        add('line',x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,stroke_width=width)

    def cost_pos(cost):
        return round(1468 + (cost-COST_MIN)*288/(COST_MAX-COST_MIN),3)

    def draw_rate(x,y,row,field,color,summary):
        count,n = row[field],row['frames']
        rate = count/n
        line(x,y,x+280,y,'#E3EBEF',11)
        if count:
            line(x,y,round(x+280*rate,3),y,color,11)
        percent = f'{100*rate:.1f}%' if summary else f'{100*rate:.0f}%'
        text(x+360,y+7,percent,20,NAVY,True,'end',True)
        text(x+462,y+6,f'{count}/{n}',17,MUTED,False,'end',True)

    add('rect',x=0,y=0,width=1920,height=1080,fill='white')
    text(48,44,'TOKCOM     /     77      ·      CHENG     /     ARQ',21,'#007867',True)
    text(1872,44,'开发集    /    10 张图像    ×    每图 5 次接收    ×    6 档信噪比',21,MUTED,False,'end')
    text(46,102,'三种重传方案下，多少帧能输出图像，多少帧的字节完全一致？',41,NAVY,True)
    text(48,149,'每档信噪比下，同一批 50 帧分别采用三种方案。前两列均以全部接收帧为分母，解码失败的帧也计入分母。',23,MUTED)
    line(46,170,1874,170,RULE,2)
    for x,title in [(48,'信噪比'),(167,'重传保护范围'),(402,'A    图像输出覆盖率'),(928,'B    整帧字节正确率'),(1468,'C    平均前向 QAM 符号数 / 帧')]:
        text(x,207,title,23,NAVY,True)
    text(48,239,'dB',18,MUTED)
    text(167,239,'每行一种方案',18,MUTED)
    add('rect',x=40,y=819,width=1840,height=102,fill='#EFF5F7',rx=5)
    for x in (402,928):
        for i,tick in enumerate(('0%','50%','100%')):
            px = x+140*i
            text(px,239,tick,17,MUTED,False,'middle',True)
            line(px,250,px,913)
        text(x+462,239,'占比    帧数 / 总数',17,MUTED,False,'end')
    for tick in (1600,2000,2400,2800):
        px = cost_pos(tick)
        text(px,239,tick,17,MUTED,False,'middle',True)
        line(px,250,px,913)
    text(1872,239,'均值',17,MUTED,False,'end')
    for group,snr in enumerate((*SNR,None)):
        summary = snr is None
        top = 842 if summary else 273+94*group
        if not summary:
            line(46,top-20,1874,top-20)
        text(48,top+35,'全部' if summary else snr,22,NAVY,True,'start',not summary)
        for j,(key,(label,color)) in enumerate(POLICIES.items()):
            row = policies[key] if summary else policies[key]['per_snr'][snr]
            y = top+j*28
            text(167,y+7,label,20,color,summary)
            draw_rate(402,y,row,'decoded',color,summary)
            draw_rate(928,y,row,'byte_exact',color,summary)
            cx = cost_pos(row[COST])
            add('circle',cx=cx,cy=y,r=6,fill=color,stroke='white',stroke_width=1.5)
            text(1872,y+7,f'{row[COST]:,.2f}',19,NAVY,summary,'end',True)
    line(46,941,1874,941,RULE,2)
    notes = [
        ('如何读图','A 统计解码器返回有限像素值的帧。B 要求接收的完整压缩文件与发送端逐字节一致。即使图像能够显示，也可能有内容错误。'),
        ('传输开销','等包数前段方案在报头之后保护与 z 流方案相同数量的额外数据包。重传次数可能不同。C 包括重传，不含反馈信道耗时。'),
        ('样本范围',f"三种方案共 900 次帧接收记录，涉及 {data['distinct_decodes']} 份不同的接收文件。字节相同的文件复用一次解码结果，不能视作独立重复实验。"),
    ]
    for i,(name,note) in enumerate(notes):
        y = 978+i*40
        text(48,y,name,21,NAVY,True)
        text(180,y,note,21,MUTED)
    ET.indent(svg)
    result = ET.tostring(svg,encoding='utf-8',xml_declaration=True)
    tree = ET.fromstring(result)
    check(len(tree.findall('.//{http://www.w3.org/2000/svg}circle'))==21,'Missing cost points')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(result)
    print(f'Wrote {output.name}, SHA256 {sha256(result).hexdigest()}')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,default=SOURCE)
    cli.add_argument('--output',type=Path,default=OUTPUT)
    args = cli.parse_args()
    render(args.input,args.output)
