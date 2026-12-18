"""Regenerate the two-SNR factorial overview from verified public data."""
import argparse
from math import ceil, floor, isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import verify_stage83_public as v

INK, MUTED, GRID, FAINT = "#102F40", "#496474", "#C4D4DA", "#F1F6F7"
BLUE, GREEN, BURGUNDY = "#1B63A2", "#007363", "#983F46"
CLIP, TER = "clip_clipped", "residual_ter"
ARMS = ((v.D, "直接解码", MUTED), (v.C0, "CRC 无类别", BLUE),
        (v.C1, "CRC 给定类别", BLUE), (v.O0, "真值 无类别", GREEN), (v.O1, "真值 给定类别", GREEN))
EFFECTS = (("crc_cmi", "CRC 类别效应", BLUE), ("oracle_cmi", "真值类别效应", GREEN),
           ("interaction", "差中差", BURGUNDY))
DBS = ("6", "8")


def formatted(value, precision, signed=False):
    v.check(isfinite(value), "invalid plot value")
    value = round(value, precision)
    sign = "+" if signed and value > 0 else ""
    return sign + f"{value or 0.:.{precision}f}".replace("-", "−")


def bounds(values, resolution, absolute=False):
    lo, hi = min(values), max(values)
    if absolute:
        pad = max(resolution, .08*(hi-lo))
        return max(0., resolution*floor((lo-pad)/resolution)), resolution*ceil((hi+pad)/resolution)
    span = resolution*max(1, ceil(max(abs(lo), abs(hi))*1.05/resolution))
    return -span, span


def draw(summary):
    v.check(summary["stage"] == 83 and summary["complete"] and summary["matched_pairs"] == 300
            and summary["images"] == 10 and summary["physical_receptions"] == 100
            and summary["verified_score_receipts"] == summary["generation_outputs"] == 1200,
            "complete stage83 panel required")
    groups = summary["by_snr"]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1430",
                     viewBox="0 0 1920 1430", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "掩码与类别信息的配对比较"
    ET.SubElement(svg, "desc", id="desc").text = (
        "上方按信噪比分列，显示五条路径的平均 CLIP 与残余令牌错误率。"
        "下方按指标分列，显示给定类别减去无类别的差值，以及真值类别效应减去 CRC 类别效应的差中差。"
        "真值掩码需要发送端参考，仅用于分析。")
    ET.SubElement(svg, "metadata").text = summary["public_rows_sha256"]

    def node(kind, **kw):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(val) for k, val in kw.items()})

    def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
        node("text", x=x, y=y, font_size=size, fill=color, font_weight=weight, text_anchor=anchor,
             font_family="'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',Arial,sans-serif",
             style="font-variant-numeric:tabular-nums").text = value

    def line(x, y, x2, y2, color=GRID, thickness=1, **attrs):
        node("line", x1=x, y1=y, x2=x2, y2=y2, stroke=color, stroke_width=thickness, **attrs)

    def point(x, y, color, label, filled=True):
        mark = node("circle", cx=x, cy=y, r=7, stroke=color, stroke_width=3, fill=color if filled else "#FFFFFF")
        ET.SubElement(mark, "title").text = label

    node("rect", width=1920, height=1430, fill="#FFFFFF")
    node("rect", width=1920, height=154, fill=INK)
    text(57, 64, "掩码的选择会改变类别信息的作用吗？", 42, "#FFFFFF", 700)
    text(58, 117, "2 × 2 配对实验，比较接收端 CRC 和发送端整包真值掩码在有无类别信息时的表现。", 24, "#D1E9EE")
    text(1862, 62, "TokCom　 / 　第 83 阶段", 27, "#9DE2D6", 700, "end")
    text(1862, 116, "100 条接收记录　·　300 组配对　·　1,200 个生成结果", 21, "#FFFFFF", 500, "end")

    text(58, 208, "五条路径的平均表现", 28, INK, 700)
    text(381, 207, "同一指标在两档信噪比下使用相同的横轴。虚线标出该档直接解码的均值。", 21, MUTED)
    sections = ((CLIP, "CLIP ↑", 1., 5, .01), (TER, "残余 TER ↓", 100., 3, 1.))
    scales = {m: bounds([groups[s]["means"][arm][m]*unit for s in DBS for arm, _, _ in ARMS], resolution, True)
              for m, _, unit, _, resolution in sections}
    for j, s in enumerate(DBS):
        x = 56+j*920
        g = groups[s]
        data = g["means"]
        node("rect", x=x, y=237, width=888, height=388, fill="#FFFFFF", stroke=GRID, rx=10)
        node("rect", x=x+1, y=238, width=886, height=88, fill=FAINT, rx=9)
        text(x+21, 281, s+" dB", 30, INK, 700)
        text(x+22, 311, "每条生成路径 150 组", 17, MUTED)
        for r, (_, title, color) in enumerate(ARMS):
            text(x+22, 370+56*r, title, 21, color, 600)
        for row_y in (389, 501):
            line(x+21, row_y, x+865, row_y)
        for k, (m, title, unit, places, _) in enumerate(sections):
            left, right = x+216+k*333, x+409+k*333
            lo, hi = scales[m]

            def pos(value):
                return left+(value-lo)*(right-left)/(hi-lo)

            text((left+right)/2, 273, title, 22, INK, 700, "middle")
            suffix = "%" if m == TER else ""
            for bound in (lo, hi):
                text(pos(bound), 310, formatted(bound, 0 if m == TER else 2)+suffix, 17, MUTED, 500, "middle")
            base = pos(data[v.D][m]*unit)
            line(base, 331, base, 608, MUTED, 1.6, stroke_dasharray="5 5")
            for r, (arm, caption, color) in enumerate(ARMS):
                y = 362+56*r
                val = data[arm][m]*unit
                value = formatted(val, places)+suffix
                line(left, y, right, y, GRID, 2)
                point(pos(val), y, color, f"{s} dB · {caption} · {title} {value}", arm not in (v.C0, v.O0))
                text(right+121, y+8, value, 21, color, 600, "end")

    text(58, 694, "类别效应与差中差", 28, INK, 700)
    text(339, 693, "类别效应取给定类别减无类别。差中差取真值掩码下的类别效应减 CRC 掩码下的类别效应。", 21, MUTED)
    for k, (m, title, unit, places, _) in enumerate(sections):
        x = 56+k*920
        left, right = x+238, x+537
        node("rect", x=x, y=724, width=888, height=491, fill="#FFFFFF", stroke=GRID, rx=10)
        text(x+22, 770, "CLIP 差值" if k == 0 else "残余 TER 差值（百分点）", 24, INK, 700)
        text(x+865, 769, "均值和逐项 95% 区间", 20, MUTED, 500, "end")
        rows = []
        for s in DBS:
            for key, caption, color in EFFECTS:
                out = groups[s]["effects"][key][m]
                rows.append((s, caption, color, [a*unit for a in [out["mean"], *out["ci95"]]]))
        lo, hi = bounds([n for *_, points in rows for n in points], .001 if k == 0 else .1)

        def pos(value):
            return left+(value-lo)*(right-left)/(hi-lo)

        for y in (956, 1145):
            node("rect", x=x+6, y=y-27, width=876, height=54, fill="#FCF2F2", rx=6)
        for z in (lo, 0., hi):
            text(pos(z), 812, "0" if z == 0 else formatted(z, 3 if k == 0 else 1, True),
                 18, MUTED, 500, "middle")
            line(pos(z), 827, pos(z), 1186, MUTED if z == 0 else GRID, 1.6 if z == 0 else 1)
        line(x+20, 997, x+864, 997)
        for r, (s, caption, color, (value, a, b)) in enumerate(rows):
            y = 846+189*(r//3)+55*(r%3)
            if r % 3 == 0:
                text(x+19, y+7, s+" dB", 20, INK, 700)
            text(x+83, y+7, caption, 20, color, 600)
            line(pos(a), y, pos(b), y, color, 3)
            for end in (a, b):
                line(pos(end), y-8, pos(end), y+8, color, 2.5)
            digits = [formatted(n, places, True) for n in (value, a, b)]
            label = f"{digits[0]}  [{digits[1]}, {digits[2]}]"
            point(pos(value), y, color, f"{s} dB · {caption} · {title} {label}")
            text(x+868, y+7, label, 18, color, 600, "end")

    node("rect", y=1251, width=1920, height=179, fill="#EAF1F3")
    notes = [("指标", "CLIP 越高越好。残余 TER 是剩余错误令牌所占的比例，越低越好。差中差描述类别效应随掩码的变化，不能单独表示恢复质量。"),
             ("配对", "10 张开发图，每图每档 5 次接收，每次 3 个生成种子。直接解码每档仅 50 条记录。按图配对重采样 20,000 次，区间未做多重比较校正。"),
             ("边界", "真值掩码依据发送端参考标记含错误的整个四令牌数据包，接收端无法单独获得。本实验未计入类别传输成本。")]
    for j, (label, note) in enumerate(notes):
        y = 1298+j*47
        text(58, y, label, 21, GREEN, 700)
        text(148, y, note, 21, MUTED)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def render(evidence=v.DEFAULT, output="TokCom_stage83_public.svg"):
    path = Path(output)
    v.check(path.suffix.lower() == ".svg", "expected an SVG output")
    payload = draw(v.verify(Path(evidence)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print("Verified and regenerated", path.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=v.DEFAULT)
    cli.add_argument("--output", type=Path, default=Path("TokCom_stage83_public.svg"))
    args = cli.parse_args()
    render(args.evidence, args.output)
