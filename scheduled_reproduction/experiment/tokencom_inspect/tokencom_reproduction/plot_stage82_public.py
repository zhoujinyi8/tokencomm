"""Rebuild the stage82 packet-mask diagnostic from verified public evidence."""
import argparse
from math import ceil, floor, log10
from pathlib import Path
from xml.etree import ElementTree as ET

import verify_stage82_public as v

METRICS = (("残余 TER ↓", "百分点", 100, 3), ("PSNR ↑", "dB", 1, 3),
           ("LPIPS ↓", "差值", 1, 5), ("CLIP ↑", "差值", 1, 5))
KEYS = (("oracle_minus_crc", "真值掩码 − CRC", "#00695E"),
        ("oracle_minus_direct", "真值掩码 − 直接", "#315C98"))
INK, MUTED, GRID = "#102F40", "#496474", "#CCD9DE"


def scale(limits):
    left, right = min(0., min(limits)), max(0., max(limits))
    if left == right:
        return [-.01, 0., .01]
    unit = 10**floor(log10((right-left)/4))
    step = next(k*unit for k in (1, 2, 2.5, 5, 10, 20) if k*unit >= (right-left)/4)
    return [step*j for j in range(min(-1, floor(left/step)), max(1, ceil(right/step))+1)]


def draw(summary):
    v.check(summary["stage"] == 82 and summary["complete"] and summary["matched_pairs"] == 300
            and summary["images"] == 10 and summary["physical_receptions"] == 100, "full stage82 panel")
    groups = summary["by_snr"]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1320",
                     viewBox="0 0 1920 1320", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "真值整包掩码与接收端 CRC 掩码、直接解码的配对比较"
    ET.SubElement(svg, "desc", id="desc").text = (
        "零线左侧为负，右侧为正。每个指标分别比较真值整包掩码减 CRC 掩码和真值整包掩码减直接解码。"
        "两个生成条件均无真实类别。真值掩码使用发送端的参考 ID，无法单靠接收端获得。")
    ET.SubElement(svg, "metadata").text = summary["public_rows_sha256"]

    def node(kind, **kw):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(val) for k, val in kw.items()})

    def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
        node("text", x=x, y=y, font_size=size, fill=color, font_weight=weight, text_anchor=anchor,
             font_family="'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',Arial,sans-serif",
             style="font-variant-numeric:tabular-nums").text = value

    def line(x, y, x2, y2, stroke=GRID, width=1):
        node("line", x1=x, y1=y, x2=x2, y2=y2, stroke=stroke, stroke_width=width)

    node("rect", width=1920, height=1320, fill="#FFFFFF")
    node("rect", width=1920, height=155, fill=INK)
    text(58, 67, "知道哪些整包出错后，图像恢复有何变化？", 42, "#FFFFFF", 700)
    text(58, 118, "两条生成路径均不提供类别。真值掩码需要发送端的参考 ID，接收端无法单独获得。", 24, "#D1E9EE")
    text(1860, 65, "TokCom　 / 　第 82 阶段", 27, "#9DE2D6", 700, "end")
    text(1860, 118, "100 条接收记录　·　300 对结果", 23, "#FFFFFF", 400, "end")

    text(60, 209, "掩码覆盖的位置数", 27, INK, 700)
    text(351, 208, "每档 50 条接收记录，每条含 256 个位置。每个位置仅计一次。", 21, MUTED)
    columns = [(260, "接收端 CRC", "crc"), (520, "真值掩码", "oracle"), (762, "两者共有", "both"),
               (1004, "仅 CRC", "crc_only"), (1246, "仅真值", "oracle_only"),
               (1492, "均未覆盖", "neither"), (1828, "CRC 漏掉的错误位置", "crc_missed_errors")]
    for x, title, _ in columns:
        text(x, 262, title, 21, MUTED, 500, "end")
    line(59, 278, 1860, 278)
    for j, db in enumerate(("6", "8")):
        g = groups[db]["masks"]
        y = 317+j*52
        text(71, y, db+" dB", 24, INK, 700)
        for x, _, key in columns:
            text(x, y, f"{g[key]:,}", 24, INK, 600, "end")
        line(58, y+15, 1860, y+15)

    text(60, 446, "配对差与 95% 区间", 28, INK, 700)
    for j, (_, title, color) in enumerate(KEYS):
        x = 445+j*372
        node("circle", cx=x, cy=437, r=7, fill=color)
        text(x+22, 445, title, 23, color, 600)
    text(1858, 445, "箭头表示改善方向。各指标使用独立横轴。", 21, MUTED, 400, "end")

    for index, (metric, (title, unit, factor, digits)) in enumerate(zip(v.NAMES, METRICS)):
        left = 55+(index % 2)*930
        top = 479+(index // 2)*332
        rows = [(s, groups[s][key][metric], color, name) for s in ("6", "8") for key, name, color in KEYS]
        ticks = scale([value*factor for _, row, _, _ in rows for value in [row["mean"], *row["ci95"]]])
        x0, x1 = left+114, left+478

        def pos(value):
            return round(x0+(x1-x0)*(value-ticks[0])/(ticks[-1]-ticks[0]), 3)

        def fmt(value):
            return f"{value:+.{digits}f}" if abs(value) >= .5*10**(-digits) else f"{0:.{digits}f}"

        node("rect", x=left, y=top, width=880, height=310, rx=10, fill="#F3F7F8")
        text(left+23, top+41, f"{title}　（{unit}）", 26, INK, 700)
        text(left+853, top+40, "均值差  [区间下限, 区间上限]", 19, MUTED, 400, "end")
        for value in ticks:
            x = pos(value)
            text(x, top+83, f"{value:g}", 17, MUTED, 500, "middle")
            line(x, top+95, x, top+293, GRID if value else "#55717C", 1 if value else 2)
        line(left+15, top+193, left+861, top+193)
        for k, (s, row, color, name) in enumerate(rows):
            y = top+120+k*48
            mu, lo, hi = (x*factor for x in [row["mean"], *row["ci95"]])
            if k % 2 == 0:
                text(left+20, y+31, s+" dB", 21, INK, 600)
            line(pos(lo), y, pos(hi), y, color, 3)
            for bound in (lo, hi):
                line(pos(bound), y-7, pos(bound), y+7, color, 2)
            dot = node("circle", cx=pos(mu), cy=y, r=7, stroke="white", stroke_width=1.5, fill=color)
            ET.SubElement(dot, "title").text = f"{s} dB · {name} · {title} {fmt(mu)}"
            text(left+852, y+7, f"{fmt(mu)}   [{fmt(lo)}, {fmt(hi)}]", 20, color, 600, "end")

    node("rect", x=0, y=1147, width=1920, height=173, fill="#EAF1F3")
    notes = [("掩码", "真值掩码标出有错误的整个四位置数据包，其内也可能有正确的 ID。CRC 通过接收端校验来标记数据包。"),
             ("配对", "10 张开发图，每图每档 5 次接收，每次 3 个固定生成种子。直接解码保留接收到的 ID。同一图内的种子和接收记录共同参与比较。"),
             ("区间", "先计算每张图的平均差，再按图配对重采样 20,000 次。区间未做多重比较校正。真值掩码仅用于分析，不代表可部署的接收性能。")]
    for i, (head, note) in enumerate(notes):
        y = 1191+i*48
        text(59, y, head, 21, "#00695E", 700)
        text(148, y, note, 21, MUTED)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def render(evidence=v.DEFAULT, output="TokCom_stage82_public.svg"):
    target = Path(output)
    v.check(target.suffix.lower() == ".svg", "expected an SVG output")
    payload = draw(v.verify(Path(evidence)))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    print("Verified and regenerated", target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=v.DEFAULT)
    parser.add_argument("--output", type=Path, default=Path("TokCom_stage82_public.svg"))
    args = parser.parse_args()
    render(args.evidence, args.output)
