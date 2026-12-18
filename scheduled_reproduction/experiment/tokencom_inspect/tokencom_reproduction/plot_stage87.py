"""Standalone Chinese SVG of the paired Stage 87 mask analysis, without external assets."""
import argparse
from html import escape
import math
from pathlib import Path

import analyze_stage87 as analysis

W = 1600
INK = "#142E40"
MUTED = "#466171"
RULE = "#D4DFE3"
TEAL = "#006E67"
BLUE = "#3853AC"
COLORS = {"6": TEAL, "8": BLUE}
BASE = "#E7EEF1"
WHITE = "#FFFFFF"
FONT = "Segoe UI,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,Arial,sans-serif"
METRICS = (
    ("lpips_normalized", "LPIPS", "主指标 · 越低越好", 1, 5),
    ("clip_clipped", "CLIP", "越高越好", 1, 5),
    ("residual_ter", "残余 TER", "百分点 · 越低越好", 100, 3),
)


class SVG:
    def __init__(self, height, title, description):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
            f'viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        ]
        self.rect(0, 0, W, height, WHITE)

    def rect(self, x, y, w, h, color, radius=0):
        self.items.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{radius}" fill="{color}"/>')

    def line(self, x, y, x2, y2, color=RULE, width=1):
        self.items.append(f'<line x1="{x:.2f}" y1="{y}" x2="{x2:.2f}" y2="{y2}" '
                          f'stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, r, color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{color}"/>')

    def text(self, x, y, label, size=22, color=INK, weight=400, align="start"):
        self.items.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
                          f'font-weight="{weight}" text-anchor="{align}" fill="{color}">{escape(label)}</text>')

    def section(self, x, y, number, label):
        self.text(x, y, number, 23, TEAL, 700)
        self.text(x+48, y, label, 28, INK, 700)

    def result(self):
        return ("\n".join(self.items + ["</svg>"]) + "\n").encode("utf-8")


def signed(value, places):
    # A tiny difference rounded to zero should not imply a direction.
    return f"{0.0:.{places}f}" if round(value, places) == 0 else f"{value:+.{places}f}".replace("-", "−")


def axis_limit(magnitudes, places):
    """Symmetric 1/2/2.5/5 scale with room for caps including an all-zero series."""
    target = max(10**(1-places), 1.08*max(abs(x) for x in magnitudes))
    order = 10**math.floor(math.log10(target))
    return next(mult*order for mult in (1, 2, 2.5, 5, 10) if mult*order >= target)


def heading(page, summary):
    n = summary["images"]
    count = len(summary["main_trials"])
    pairs = summary["main_pairs"]
    tag = "首轮平衡子集" if n < 40 else "追加试次完整" if count == 4 else "追加试次中期结果"
    page.rect(0, 0, W, 192, INK)
    page.rect(64, 36, 7, 22, "#56D3B9")
    page.text(86, 55, "TokCom   /   阶段 87     ·     错包定位对照", 21, "#A3E9D9", 600)
    page.text(1536, 55, tag, 21, "#D9E8F0", 500, "end")
    page.text(64, 118, "接收端 CRC 与离线真值掩码的配对比较", 44, WHITE, 700)
    page.text(64, 164, f"{n} 张开发图，10 类各 {n//10} 张     /     每图在 6 dB 和 8 dB 各追加接收 {count} 次"
              f"     /     每帧 3 个模型种子     /     {pairs//3:,} 个接收帧，{pairs:,} 组配对", 22, "#E0EEF6")


def differences(page, summary):
    n = summary["images"]
    data = summary["by_snr"]
    page.section(64, 251, "01", "更换掩码后的变化")
    note = "圆点为按图平均的配对差，横线为逐项 95% 置信区间。" if n > 10 else "每类仅一张图，仅显示按图平均的配对差。"
    page.text(1536, 250, note, 21, MUTED, 400, "end")
    page.rect(64, 279, 1472, 49, "#EEF3F5")
    for x, label, align in [(82, "指标", "start"), (292, "信噪比", "start"), (634, "离线真值 − CRC", "middle"),
                            (1042, "平均差", "end"), (1226, "95% 区间" if n > 10 else "区间", "middle"),
                            (1512, "改善图数", "end")]:
        page.text(x, 311, label, 20, MUTED, 600, align)
    for idx, (metric, label, hint, unit, decimals) in enumerate(METRICS):
        top = 328 + idx*148
        values = {db: data[db]["effects"][metric] for db in COLORS}
        extent = [unit*x for q in values.values() for x in [q["mean"], *(q["ci95"] or [])]]
        limit = axis_limit(extent, decimals)
        center, radius = 634, 230

        def xcoord(value):
            return center + radius * (unit*value/limit)

        if idx == 0:
            page.rect(64, top, 1472, 148, "#F2FAF8")
        page.text(82, top+63, label, 27, INK, 700)
        page.text(82, top+100, hint, 19, TEAL if idx == 0 else MUTED, 500)
        # Only the zero line is emphasized. Each metric has its own scale.
        for tick in (-1, 0, 1):
            x = center + radius*tick
            page.line(x, top+13, x, top+104, "#8BA2AE" if not tick else RULE, 2 if not tick else 1)
            number = f"{tick*limit:+.5f}".rstrip("0").rstrip(".").replace("-", "−") if tick else "0"
            page.text(x, top+130, number, 18, MUTED, 400, "middle")
        for rank, (db, color) in enumerate(COLORS.items()):
            y = top + 36 + 46*rank
            page.text(292, y+7, db+" dB", 22, color, 600)
            page.line(center-radius, y, center+radius, y, RULE)
            item = values[db]
            ci = item["ci95"]
            ci_text = "不估计"
            if ci is not None:
                left, right = map(xcoord, ci)
                page.line(left, y, right, y, color, 5)
                if right-left > 20:
                    for x in (left, right):
                        page.line(x, y-9, x, y+9, color, 3)
                ci_text = "[" + ", ".join(signed(unit*val, decimals) for val in ci) + "]"
            page.dot(xcoord(item["mean"]), y, 8, color)
            page.text(1042, y+8, signed(item["mean"]*unit, decimals), 23, color, 700, "end")
            page.text(1226, y+7, ci_text, 20, INK if ci else MUTED, 400, "middle")
            page.text(1512, y+8, f"{item['improved_images']}/{n}", 22, INK, 600, "end")
        page.line(64, top+148, 1536, top+148)
    page.text(64, 810, "各指标单独定标。LPIPS 与残余 TER 的负差值表示改善，CLIP 的正差值表示改善。改善图数按每张图的平均差值计算。", 20, MUTED)


def error_rates(page, summary):
    page.section(64, 881, "02", "三种解码方式的残余 TER")
    page.text(64, 921, "每张图的 256 个位置中，与发送令牌不同的比例", 20, MUTED)
    series = {}
    for db, data in summary["by_snr"].items():
        series[db] = (data["direct_residual_ter"], data["means"]["crc"]["residual_ter"],
                      data["means"]["oracle"]["residual_ter"])
    maximum = max(max(samples) for samples in series.values())*100
    quantum = 1 if maximum <= 10 else 5
    upper = min(100, max(1, math.ceil(maximum/quantum)*quantum))
    start, width = 284, 326
    for index, (db, color) in enumerate(COLORS.items()):
        top = 976 + 158*index
        page.text(64, top+51, db+" dB", 22, color, 700)
        for j, (method, share) in enumerate(zip(("直接解码", "CRC", "离线真值"), series[db])):
            y = top + 43*j
            page.text(168, y+7, method, 21)
            page.rect(start, y-9, width, 18, BASE)
            if share:
                page.rect(start, y-9, width*share*100/upper, 18, "#758993" if j == 0 else color)
            page.text(748, y+8, f"{share:.3%}", 22, INK, 600, "end")
        if index == 0:
            page.line(64, 1098, 748, 1098)
    page.text(64, 1278, f"两档共用 0 至 {upper}% 的刻度，计入所有漏检错误。", 19, MUTED)


def transitions(page, rows, summary):
    page.section(828, 881, "03", "修正与误改")
    page.text(828, 921, "前三项为每份模型输出的平均令牌数", 20, MUTED)
    for x, head in ((1062, "掩码选中"), (1180, "修正"), (1298, "误改"), (1536, "误改率")):
        page.text(x, 971, head, 20, MUTED, 600, "end")
    page.line(828, 988, 1536, 988)
    for rank, (db, color) in enumerate(COLORS.items()):
        subset = [r for r in rows if r["is_followup"] and str(r["snr_db"]) == db]
        top = 1030 + rank*115
        for j, arm in enumerate(analysis.ARMS):
            y = top + 46*j
            page.text(828, y, f"{db} dB", 21, color, 600)
            page.text(903, y, "CRC" if arm == "crc" else "真值", 21)
            block = summary["by_snr"][db]["means"][arm]
            for x, metric in ((1062, "masked"), (1180, "repaired"), (1298, "spoiled")):
                page.text(x, y, f"{block[metric]:.2f}", 21, INK, 500, "end")
            # Pool initially correct selected positions, including CRC misses in the
            # algebra. Missed erroneous IDs are outside the mask, never "intact".
            intact = sum(r[arm]["masked"]-r["before"]+r[arm]["unmasked_errors"] for r in subset)
            spoiled = sum(r[arm]["spoiled"] for r in subset)
            page.text(1536, y, f"{spoiled/intact:.2%}" if intact else "无可误改位置", 22, INK, 600, "end")
        if rank == 0:
            page.line(828, 1100, 1536, 1100)
    page.text(828, 1241, "修正为错变对，误改为对变错。", 19, MUTED)
    page.text(828, 1278, "误改率 = 误改总数 ÷ 掩码内原本正确的位置总数。", 19, MUTED)

def footer(page, summary):
    ref = summary["reference"]
    top = 1315
    if ref:
        page.rect(64, top, 1472, 138, "#EEF3F5", 8)
        page.text(86, top+44, "首次接收 · 试次 0", 22, INK, 700)
        page.text(86, top+85, "只作描述，不并入上图", 20, MUTED)
        for j, (db, color) in enumerate(COLORS.items()):
            y = top+53+48*j
            page.text(417, y, db+" dB", 22, color, 600)
            for x, (key, label, _, scale, decimals) in zip((563, 858, 1146), METRICS):
                effect = ref[db]["effects"][key]["mean"]
                delta = signed(scale*effect, decimals)
                suffix = " 个百分点" if key == "residual_ter" else ""
                page.text(x, y, f"{label}  {delta}{suffix}", 21)
        top += 168
    page.line(64, top, 1536, top, INK, 2)
    page.text(64, top+45, "两组固定接收帧、真实类别与模型种子，仅更换整包掩码。真值掩码需要发送端参考，仅用于离线诊断。", 20, MUTED)
    text = ("图内等权平均种子与试次，再按图等权汇总。每类仅一张图，无法估计类内变异。" if summary["images"] == 10 else
            "图内平均种子与试次后，按类别分层、按图配对重采样 20,000 次。区间未校正多重比较或中期查看。")
    page.text(64, top+82, text, 20, MUTED)


def render(rows, summary):
    """Return one self-contained UTF-8 SVG from analysis.load_inputs outputs."""
    page = SVG(1438 + (168 if summary["reference"] else 0), "TokCom 阶段 87 的离线掩码对照",
               "主指标为真值掩码减 CRC 的 LPIPS 差。下方比较令牌错误率与掩码内误改。")
    heading(page, summary)
    differences(page, summary)
    page.line(788, 856, 788, 1280)
    error_rates(page, summary)
    transitions(page, rows, summary)
    footer(page, summary)
    return page.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = analysis.load_inputs(args.evidence, args.through)
    raw = render(rows, summary)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/f"TokCom_stage87_n{args.through}_results.svg"
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    analysis.require(path.read_bytes() == raw, "existing SVG does not match " + str(path))
    print(f"Verified stage87 plot {path.name}: {summary['main_pairs']} follow-up pairs, "
          f"{summary['reference_pairs']} reference pairs.")


if __name__ == "__main__":
    main()
