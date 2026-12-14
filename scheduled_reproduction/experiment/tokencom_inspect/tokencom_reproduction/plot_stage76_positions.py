"""Generate the public position map using equality bits only."""
import argparse
import json
from pathlib import Path
from html import escape
import xml.etree.ElementTree as ET
from verify_stage76_public import positions,NAME


def render(data):
    mask = positions(data['crc_mask'])
    before = positions(data['wrong_before'])
    wrong = positions(data['arms']['original']['wrong_after'])
    altered = positions(data['changed_with_reference'])
    seed = positions(data['changed_with_seed'])
    repaired = before-wrong
    spoiled = wrong-before
    missed = wrong&before
    quiet,flag,fail,repair,harm,drift = '#e4ebef','#aecde4','#953e30','#008477','#eea43d','#7551ad'
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1270" height="670" viewBox="0 0 1270 670" role="img" aria-labelledby="title desc">',
       '<title id="title">6 dB 样本的 256 个 token 位置变化</title>',
       f'<desc id="desc">接收错误 {len(before)} 个，修复 {len(repaired)} 个，新引入 {len(spoiled)} 个。更改参考答案时 {len(altered)} 个生成 ID 改变。更改种子时 {len(seed)} 个 ID 改变。</desc>',
       '<rect width="1270" height="670" fill="#fbfcfc"/>',
       '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif" fill="#15364a">']
    def text(x,y,t,size=20,bold=False,color='#15364a'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(str(t))}</text>')
    def tile(x,y,c,w=20):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{w}" rx="2" fill="{c}"/>')
    text(40,43,'同一帧的 256 个位置，哪些被修复，哪些被改错？',29,True)
    text(40,79,'6 dB    /    接收端 CRC 掩码    /    提供类别信息    /    每格对应一个 token，三图位置逐一对齐',19,False,'#486378')
    titles=['接收时的错误与掩码','生成后的变化','替换随机种子']
    subtitles=[f'{len(before)} 个错误，掩码覆盖 {len(mask)} 个位置',f'{len(before)} − {len(repaired)} + {len(spoiled)} = {len(wrong)} 个残余错误',f'相对原种子，{len(seed)} 个 ID 改变']
    legends=[[(fail,f'接收错误  {len(before)}'),(flag,f'原本正确但被掩码  {len(mask-before)}'),(quiet,f'未被掩码  {256-len(mask)}')],
             [(repair,f'修复  {len(repaired)}'),(harm,f'原本正确，生成后改错  {len(spoiled)}'),(fail,f'原本错误，生成后仍错  {len(missed)}')],
             [(drift,f'不同  {len(seed)}'),(quiet,f'相同  {256-len(seed)}')]]
    for j,x in enumerate([40,455,870]):
        text(x,129,titles[j],23,True)
        text(x,159,subtitles[j],18)
        for i in range(256):
            colors=[fail if i in before else flag if i in mask else quiet,
                    repair if i in repaired else harm if i in spoiled else fail if i in missed else quiet,
                    drift if i in seed else quiet]
            tile(x+22*(i%16),181+22*(i//16),colors[j])
        for k,(c,t) in enumerate(legends[j]):
            tile(x,553+k*32,c,17)
            text(x+28,568+k*32,t,18)
    text(870,632,f'仅更改参考答案，{len(altered)} 个 ID 改变',18,True,'#00665c')
    s.append('</g></svg>')
    value='\n'.join(s)
    tree=ET.fromstring(value)
    assert len(tree.findall('.//{http://www.w3.org/2000/svg}rect'))==1+768+8
    return value


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--evidence',type=Path,default=Path(__file__).resolve().parent/'runs')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    args.out.write_bytes(render(json.loads((args.evidence/NAME).read_bytes())).encode())
