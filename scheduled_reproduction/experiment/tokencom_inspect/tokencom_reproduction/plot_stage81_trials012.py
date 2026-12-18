"""Render the first three, four or five complete stage 81 reception blocks as a paired CLIP figure.

Run verify_stage81_prefix.py --evidence runs --trials 3 --write first.
Then run plot_stage81_trials012.py --evidence runs --output TokCom_stage81_trials012.svg.
"""
import argparse
import json
from math import ceil, floor, fsum, isclose, isfinite, log10
from pathlib import Path
from xml.etree import ElementTree as ET

import verify_stage81_prefix as prefix
from verify_multiseed import SEEDS, check


SUPPORTED = (3, 4, 5)
SNRS = ("6", "8")
METRIC = "clip_clipped"
COMPARISONS = (
    ("supplied_minus_absent", "有类别 − 无类别"),
    ("supplied_minus_direct", "有类别 − 直接解码"),
    ("paired_generated_minus_direct", "无类别 − 直接解码"),
)
INK, MUTED, PAPER = "#122C3C", "#486273", "#FFFFFF"
TEAL, GREY = "#00695E", "#D3E0E4"
COLORS = ("#2469AA", "#BC5B13", "#7D4AA5", "#007F76", "#B22D58", INK)


def inspect_panel(result):
    """Check the meaning and orientation of all displayed summaries."""
    n = len(result["trials"])
    check(n in SUPPORTED and result["stage"] == 81 and result["images"] == 10 and result["trials"] == list(range(n))
          and result["generation_seeds"] == SEEDS and result["physical_receptions"] == 20*n
          and result["complete_cases"] == result["generations"] == 60*n
          and set(result["by_snr"]) == set(SNRS), "invalid stage 81 panel")
    images, estimates = {}, {}

    def checked(row):
        values = row["by_image"]
        lo, hi = row["ci95"]
        check(len(values) == 10 and all(isfinite(x) for x in [*values, lo, hi]) and lo <= hi
              and isclose(fsum(values) / 10, row["mean"], abs_tol=1e-11, rel_tol=0)
              and sum(x > 0 for x in values) == row["better_images"], "invalid image summary")
        return values

    for s in SNRS:
        group = result["by_snr"][s]
        check(group["frames"] == 10*n and group["generated_rows"] == 30*n, "SNR coverage")
        trials = group["class_sensitivity"]["by_trial"]
        check(set(trials) == set(map(str, range(n))), "trial coverage")
        for key, _ in COMPARISONS:
            row = group[key][METRIC]
            checked(row)
            estimates[s, key] = row
        trial_values = [checked(trials[str(t)]["paired"][METRIC]) for t in range(n)]
        for i in range(10):
            cls, given, absent = (estimates[s, k]["by_image"][i] for k, _ in COMPARISONS)
            values = tuple(trial[i] for trial in trial_values)
            check(abs(fsum(values)/n - cls) < 1e-11, "trial means differ")
            check(abs(given - absent - cls) < 1e-11, "direct comparison inconsistent")
            images[s, i] = values + (cls,)
    return images, estimates


def scale(points):
    """A common zero-inclusive linear axis for the two SNRs."""
    points = tuple(points)
    low, high = min(0, min(points)), max(0, max(points))
    if low == high:
        return [-0.01, 0.0, 0.01]
    unit = 10 ** floor(log10((high-low)/6))
    step = next(u*unit for u in (1, 2, 2.5, 5, 10, 20) if u*unit >= (high-low)/6)
    # Keep some room on either side of zero, even with only one sign.
    return [i*step for i in range(min(-1, floor(low/step)), max(1, ceil(high/step))+1)]


def signed(value):
    return f"{value:+.5f}" if abs(value) >= .000005 else "0.00000"


def draw(result):
    images, estimates = inspect_panel(result)
    n = len(result["trials"])
    count = {3: "三", 4: "四", 5: "五"}[n]
    ticks = scale([x for row in images.values() for x in row])
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1300",
                     viewBox="0 0 1920 1300", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = f"TokCom 第 81 阶段｜{count}次接收下的 CLIP 配对差值"
    ET.SubElement(svg, "desc", id="desc").text = (
        f"每张图分别标出{count}次接收时有类别减无类别的 CLIP 差值与{count}次均值。"
        + "。".join(f"{s} dB 类别效应为 {signed(estimates[s, COMPARISONS[0][0]]['mean'])}"
                   for s in SNRS) + "。下表同时给出两条生成路径相对直接解码的配对差值及区间。")
    ET.SubElement(svg, "metadata").text = json.dumps(
        {"trials": result["trials"], "block_sha256": result["block_sha256"],
         "stage80_public_sha256": result["parent_public_sha256"]}, sort_keys=True)

    def add(tag, **attrs):
        return ET.SubElement(svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def label(x, y, value, size=21, color=INK, weight=400, anchor="start"):
        add("text", x=x, y=y, font_size=size, fill=color, font_weight=weight, text_anchor=anchor,
            font_family="'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',Arial,sans-serif",
            style="font-variant-numeric:tabular-nums").text = value

    def line(x1, y1, x2, y2, color=GREY, width=1):
        add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def mark(x, y, t):
        if t == n:
            t = -1
        props = dict(fill=COLORS[t], stroke=PAPER, stroke_width=1)
        if t == 0:
            return add("circle", cx=x, cy=y, r=4.3, **props)
        if t == 1:
            return add("rect", x=round(x-4, 3), y=y-4, width=8, height=8, **props)
        shapes = {2: "M0 -5 L5 4 L-5 4 Z", 3: "M0 5 L5 -4 L-5 -4 Z",
                  4: "M-5 -2 H-2 V-5 H2 V-2 H5 V2 H2 V5 H-2 V2 H-5 Z",
                  -1: "M0 -5 L7 0 L0 5 L-7 0 Z"}
        return add("path", transform=f"translate({x} {y})", d=shapes[t], **props)

    add("rect", width=1920, height=1300, fill=PAPER)
    add("rect", width=1920, height=154, fill=INK)
    label(60, 68, "提供真实类别后，CLIP 相似度如何变化？", 43, PAPER, 700)
    label(60, 119, f"10 张开发图  ×  2 档信噪比  ×  {n} 次接收  ×  3 个生成种子", 24, "#CCE2E8")
    label(1858, 64, "TokCom　 / 　第 81 阶段", 26, "#9DE2D6", 700, "end")
    label(1858, 118, f"{20*n} 条接收记录　·　{60*n} 对结果", 24, PAPER, 400, "end")

    label(60, 208, "逐图差值    有类别 − 无类别", 26, INK, 700)
    for t, title in enumerate([f"接收 {i}" for i in range(n)]+[count+"次均值"]):
        x = 499 + 148*t
        mark(x, 200, t)
        label(x+19, 207, title, 20, COLORS[t] if t < n else INK, 600)
    label(1858, 207, "两图共用横轴，零线右侧表示相似度提高", 21, MUTED, 400, "end")

    for index, s in enumerate(SNRS):
        left = 56 + index*928
        x0, x1 = left+103, left+733
        def pos(v):
            return round(x0 + (x1-x0)*(v-ticks[0])/(ticks[-1]-ticks[0]), 3)

        add("rect", x=left, y=237, width=880, height=638, rx=10, fill="#F3F7F8")
        all_positive = sum(min(images[s, i][:n]) > 0 for i in range(10))
        label(left+20, 282, f"{s} dB", 32, INK, 700)
        label(left+858, 281, f"{count}次均提高的图像    {all_positive} / 10", 22, MUTED, 500, "end")
        label(left+858, 329, "均值", 19, MUTED, 500, "end")
        for i in range(10):
            y = 370+i*52
            if i % 2 == 0:
                add("rect", x=left+8, y=y-26, width=864, height=52, fill=PAPER)
            label(left+20, y+7, f"图 {i}", 20, MUTED)
        for v in ticks:
            x = pos(v)
            label(x, 329, f"{v:g}", 18, INK if not v else MUTED, 600 if not v else 400, "middle")
            line(x, 344, x, 864, "#53737E" if not v else GREY, 2 if not v else 1)
        for i in range(10):
            y = 370+i*52
            values = images[s, i]
            for t in range(n+1):
                dy = round((t/n - .5) * 40)
                node = mark(pos(values[t]), y+dy, t)
                node.set("class", "trial" if t < n else "average")
                node.set("id", f"snr{s}-image{i}-point{t}")
                name = f"接收 {t}" if t < n else count+"次均值"
                ET.SubElement(node, "title").text = f"{s} dB，图 {i}，{name}，CLIP 差值 {values[t]:+.7f}"
            label(left+858, y+7, signed(values[n]), 20, INK, 600, "end")

    label(60, 927, "整体比较", 27, INK, 700)
    label(245, 927, "均值差与 95% 配对区间", 22, MUTED)
    for i, s in enumerate(SNRS):
        left = 570 + i*670
        label(left, 927, f"{s} dB", 24, INK, 700)
        label(left+589, 927, "提高图数", 20, MUTED, 500, "end")
    line(60, 948, 1860, 948, "#A4B8BE", 2)
    for j, (key, title) in enumerate(COMPARISONS):
        y = 989 + j*58
        if j == 0:
            add("rect", x=60, y=y-39, width=1800, height=56, fill="#ECF6F4")
        label(76, y, title, 23, INK, 700 if j == 0 else 500)
        for i, s in enumerate(SNRS):
            left = 570+i*670
            row = estimates[s, key]
            lo, hi = row["ci95"]
            label(left, y, signed(row["mean"]), 24, INK, 700)
            label(left+155, y, f"[{signed(lo)}, {signed(hi)}]", 23, MUTED)
            label(left+589, y, f"{row['better_images']} / 10", 22, INK, 500, "end")
        line(60, y+18, 1860, y+18)
    add("rect", x=0, y=1150, width=1920, height=150, fill="#ECF2F4")
    for i, (head, note) in enumerate((
        ("配对", f"每对共用接收记录、CRC 掩码和生成种子。每个接收点取三个种子的均值，再对{count}次接收求均值。直接解码沿用收到的 ID。"),
        ("区间", "以 10 张图为单位配对重采样 20,000 次，保留图内的全部接收、种子和信噪比。各区间未经多重比较校正。"),
        ("范围", "提高图数按未舍入的逐图均值差统计。真实类别的传输成本尚未计入，结论仅适用于这组开发图。"),
    )):
        label(60, 1190+i*43, head, 21, TEAL, 700)
        label(149, 1190+i*43, note, 21, MUTED)

    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def render(evidence=prefix.DEFAULT, output=None, trials=3):
    check(trials in SUPPORTED, "unsupported trial count")
    default = "TokCom_stage81_trials" + "".join(map(str, range(trials))) + ".svg"
    target = Path(output) if output else Path(default)
    check(target.suffix.lower() == ".svg", "output must be an SVG file")
    data = draw(prefix.verify(Path(evidence), trials))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print("Verified and regenerated", target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=prefix.DEFAULT)
    parser.add_argument("--trials", type=int, default=3, choices=SUPPORTED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.evidence, args.output, args.trials)
