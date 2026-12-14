"""Plot the frozen stage-75 contrasts without loading image caches or rerunning the bootstrap."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs/stage75_holdout_intervals.json"
OUTPUT = ROOT.parents[2] / "outputs/TokCom_stage75_holdout_intervals.svg"
NAVY, MUTED, GRID = "#142F46", "#4E6579", "#D9E3EA"
GOOD, BAD, UNCERTAIN = "#007864", "#B84916", "#5B6482"
METHODS = {"oracle": "真值掩码", "crc": "CRC 全量", "soft_gate_0.05": "门控 5%",
           "soft_gate_0.1": "门控 10%", "soft_gate_0.25": "门控 25%"}
# Native signs are preserved. Both perceptual scores use the same display multiplier.
PANELS = {
    "correct_tokens": ("A    每帧正确 token 数", 1, 1, (-31.5, 1.5), [-30, -20, -10, 0]),
    "psnr_raw": ("B    PSNR（dB）", 1, 1, (-.51, .41), [-.4, -.2, 0, .2, .4]),
    "lpips_normalized": ("C    LPIPS 差值 × 1,000", -1, 1000, (-7.5, 20), [-5, 0, 5, 10, 15, 20]),
    "clip_clipped": ("D    CLIP 差值 × 1,000", 1, 1000, (-13, 13), [-12, -6, 0, 6, 12]),
}


def read_audit(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if [data[k] for k in ("stage", "snr_db", "images", "trials_per_image", "paths_per_trial",
                          "draws", "seed")] != [75, 8, 100, 5, 6, 50000, 7501]:
        raise ValueError("Unexpected audit scope")
    audit = ROOT / "audit_stage75_holdout.py"
    if audit.exists() and sha256(audit.read_bytes()).hexdigest() != data["source_sha256"]:
        raise ValueError("Audit source has changed")
    rows = {(r["method"], r["endpoint"]): r for r in data["results"]}
    if len(data["results"]) != 20 or set(rows) != {(m, k) for k in PANELS for m in METHODS}:
        raise ValueError("Expected 5 methods x 4 outcomes")
    for (method, endpoint), row in rows.items():
        direction = PANELS[endpoint][1]
        values = row["class_means"]
        lo, hi = row["simultaneous95"]
        mean = row["paired_mean"]
        if not (len(values) == 10 and all(map(isfinite, [lo, hi, mean, *values]))
                and lo <= mean <= hi and isclose(sum(values)/10, mean, abs_tol=1e-12)
                and isclose((lo + hi)/2, mean, abs_tol=1e-12)
                and sum(v*direction > 0 for v in values) == row["improved_classes"]):
            raise ValueError((method, endpoint))
        status = UNCERTAIN if lo <= 0 <= hi else GOOD if mean * direction > 0 else BAD
        row["color"] = status
    # Guard the headline and the two explicitly discussed intervals.
    if ([sum(row["color"] == c for row in rows.values()) for c in (GOOD, BAD, UNCERTAIN)] != [11, 7, 2]
            or rows["oracle", "lpips_normalized"]["color"] != UNCERTAIN
            or rows["crc", "clip_clipped"]["color"] != UNCERTAIN
            or any(rows[m, k]["color"] != (BAD if k == "correct_tokens" else GOOD)
                   for m in METHODS if m.startswith("soft_gate") for k in PANELS)):
        raise ValueError("Review annotations for revised results")
    return rows


def render(source, output):
    rows = read_audit(source)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1080",
                     viewBox="0 0 1920 1080", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "TokCom 8 dB 留出集上五种方法与直接解码的二十项配对差值"
    ET.SubElement(svg, "desc", id="desc").text = (
        "实心圆为改善，方块为退化，空心圆为同时区间包含零。五种方法的正确 token 数均减少。"
        "三档门控的 PSNR 和 CLIP 均升高，LPIPS 均降低。末列为均值改善的类别数。")

    def add(kind, **attrs):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, s, size=20, color=NAVY, bold=False, anchor="start", numeric=False):
        font = ("Consolas, 'DejaVu Sans Mono', monospace" if numeric else
                "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', sans-serif")
        add("text", x=x, y=y, font_family=font, font_size=size, fill=color,
            font_weight=700 if bold else 400, text_anchor=anchor).text = s

    def line(x1, y1, x2, y2, color=GRID, width=1):
        add("line", x1=x1, x2=x2, y1=y1, y2=y2, stroke=color, stroke_width=width)

    def marker(x, y, color):
        if color == BAD:
            add("rect", x=x-5, y=y-5, width=10, height=10, fill=color)
        else:
            add("circle", cx=x, cy=y, r=5.5, fill="white" if color == UNCERTAIN else color,
                stroke=color, stroke_width=2.5)

    add("rect", x=0, y=0, width=1920, height=1080, fill="white")
    text(48, 45, "TOKCOM     /     75      ·      IMAGENETTE     /     8 dB", 21, GOOD, True)
    for x, color, label in [(1315, GOOD, "11 项改善"), (1488, BAD, "7 项退化"), (1647, UNCERTAIN, "2 项区间含零")]:
        marker(x, 37, color)
        text(x+18, 45, label, 21, color, True)
    text(46, 102, "三档门控均改善三项图像指标，正确 token 数均下降", 42, NAVY, True)
    text(48, 149, "8 dB 留出集    /    10 个固定类别，每类 10 张图，每图 5 次接收    /    配对均值差 = 各方法 − 直接解码    /    横线为 20 项比较的近似 95% 同时置信区间", 23, MUTED)
    line(46, 173, 1874, 173, GRID, 2)

    for j, (endpoint, (title, direction, scale, span, ticks)) in enumerate(PANELS.items()):
        x = 48 + (j % 2) * 930
        y = 216 + (j // 2) * 352
        text(x, y, title, 26, NAVY, True)
        text(x+485, y, "向右改善 →" if direction == 1 else "← 向左改善", 20, GOOD, True, "end")
        text(x+642, y, "均值差  [同时区间]", 20, MUTED, False, "middle")
        text(x+846, y, "改善类数", 20, MUTED, False, "middle")
        line(x, y+18, x+894, y+18)

        def pos(value):
            if not span[0] <= value <= span[1]:
                raise ValueError("Clipped interval")
            return round(x + 131 + (value-span[0]) * 352/(span[1]-span[0]), 3)

        for t in ticks:
            xp = pos(t)
            line(xp, y+28, xp, y+253, MUTED if t == 0 else GRID, 2.2 if t == 0 else 1)
            text(xp, y+280, f"{t:g}", 18, NAVY if t == 0 else MUTED, t == 0, "middle", True)
        for i, (method, name) in enumerate(METHODS.items()):
            row = rows[method, endpoint]
            m = scale*row["paired_mean"]
            lo, hi = [scale*t for t in row["simultaneous95"]]
            yp = y + 50 + 45*i
            color = row["color"]
            text(x, yp+7, name, 21)
            line(pos(lo), yp, pos(hi), yp, color, 3.6)
            for end in (lo, hi):
                line(pos(end), yp-7, pos(end), yp+7, color, 2.4)
            marker(pos(m), yp, color)
            text(x+642, yp+7, f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", 18, color, False, "middle", True)
            text(x+846, yp+7, f"{row['improved_classes']}/10", 20, NAVY, False, "middle", True)
    line(960, 197, 960, 853)
    line(46, 521, 1874, 521)
    add("rect", x=0, y=891, width=1920, height=189, fill="#F0F5F7")
    text(48, 938, "门控比例", 22, NAVY, True)
    text(185, 938, "每次接收只在 CRC 标记的 token 中按软信息代价从高到低排序，取前 5%、10% 或 25%（向上取整），写入 CRC 全量生成的候选值。", 22, NAVY)
    text(48, 990, "图中零线", 22, NAVY, True)
    text(185, 990, "深色竖线表示与直接解码持平。空心点的区间含零，变化方向仍不确定。改善类数按各类均值方向统计，不代表该类单独通过检验。", 22, NAVY)
    text(48, 1042, "解读范围", 22, NAVY, True)
    text(185, 1042, "生成时已知真实类别，固定生成种子。真值掩码额外使用发送端信息。类内按图像重采样 50,000 次。事后分析不可用于留出集选参。", 22, NAVY)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(svg)
    ET.ElementTree(svg).write(output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    render(args.input, args.output)
