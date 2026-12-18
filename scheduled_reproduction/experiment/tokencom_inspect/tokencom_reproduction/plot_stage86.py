"""Standalone SVG for the paired Stage 86 follow-up, using verified summary data."""
from html import escape
import math

WIDTH, HEIGHT = 1540, 1020
INK, PAPER, MUTED, GRID = "#173337", "#f0f5f3", "#516971", "#d3e0df"
COLORS = {6: "#006f63", 8: "#ac4122"}
ROWS = (
    ("class_effect", "整包恢复中加入类别"),
    ("vote_class_effect", "全票替换中加入类别"),
    ("no_class_direct", "整包无类别 − 直接"),
    ("supplied_direct", "整包有类别 − 直接"),
    ("vote_no_class_direct", "全票无类别 − 直接"),
    ("vote_supplied_direct", "全票有类别 − 直接"),
)


def _axis(values, unit):
    """Allow space on both sides of zero, even for a one-sided panel."""
    lo = math.floor(min(-unit, *values) / unit)
    hi = math.ceil(max(unit, *values) / unit)
    stride = max(1, math.ceil((hi-lo)/6))
    return lo*unit, hi*unit, [i*unit for i in range(lo, hi+1) if i % stride == 0]


def render(summary):
    """Return a UTF-8 SVG without referring to local fonts, images or scripts."""
    trials = summary["trials"]
    count = len(trials)
    status = "完整结果" if summary["complete"] else "中期结果"
    group = summary["additional"]["by_snr"]
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        f'<title id="title">TokCom 新增信道试次的{status}，6 dB 与 8 dB 配对差值</title>',
        '<desc id="desc">圆点代表 6 dB，菱形代表 8 dB。左侧为 CLIP 差值，右侧为令牌错误率差值。'
        '横线是逐项 95% 区间。下方按试次、生成种子分别列出整包恢复的 CLIP 类别效应。</desc>',
        '<g font-family="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif" '
        'style="font-variant-numeric:tabular-nums">',
    ]

    def rect(x, y, w, h, fill, radius=0):
        pieces.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                      f'fill="{fill}" rx="{radius}"/>')

    def text(x, y, title, size=18, fill=INK, weight=400, anchor="start"):
        pieces.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
                      f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(title))}</text>')

    def line(x, y, u, v, color=GRID, thickness=1):
        pieces.append(f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" fill="none" stroke="{color}" '
                      f'stroke-width="{thickness}" stroke-linecap="round"/>')

    def marker(x, y, snr):
        style = f'fill="{COLORS[snr]}" stroke="white" stroke-width="1.6"'
        if snr == 6:
            pieces.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" {style}/>')
        else:
            pieces.append(f'<path d="M{x:.2f},{y-8:.2f} l8,8 -8,8 -8,-8 Z" {style}/>')

    rect(0, 0, WIDTH, HEIGHT, PAPER)
    rect(0, 0, WIDTH, 144, "#103638")
    text(50, 40, f"TokCom   /   阶段 86    ·    {status}    ·    新增试次 {count} / 4"
                  f"    ·    40 张开发图    ·    {80*count} 帧    ·    {240*count} 对", 18, "#b4e6d6", 600)
    text(48, 102, "类别信息与全票替换如何改变图像语义和令牌错误率？", 35, "white", 700)
    for snr, x in [(6, 1210), (8, 1349)]:
        rect(x, 50, 118, 46, "#f5faf5", 22)
        marker(x+23, 73, snr)
        text(x+41, 80, f"{snr} dB", 21, COLORS[snr], 700)

    rect(36, 165, 1468, 552, "white", 17)
    text(64, 218, "比较条件", 24, INK, 700)
    text(64, 251, "前两行均为有类别减无类别。", 16, MUTED)
    text(344, 218, "CLIP 差值", 24, INK, 700)
    text(836, 217, "正值表示语义相似度更高", 17, MUTED, anchor="end")
    text(926, 218, "TER 差值（百分点）", 24, INK, 700)
    text(1472, 217, "负值表示错误更少", 17, MUTED, anchor="end")
    for j, (_, name) in enumerate(ROWS):
        y = 306+64*j
        if j % 2 == 0:
            rect(49, y-31, 1442, 62, "#f4f8f6", 9)
        text(64, y+7, name, 19, INK, 600 if j == 0 else 400)
    for metric, scale, step, x0, x1, end, digits in (
        ("clip_clipped", 1, .02, 345, 713, 836, 5),
        ("residual_ter", 100, 5, 929, 1329, 1472, 3),
    ):
        rows = {(s, j): group[str(s)]["effects"][key][metric]
                for s in COLORS for j, (key, _) in enumerate(ROWS)}
        bounds = [x*scale for rec in rows.values() for x in (*rec["ci95"], rec["mean"])]
        lo, hi, ticks = _axis(bounds, step)

        def xcoord(value):
            return x0+(value-lo)*(x1-x0)/(hi-lo)

        for v in ticks:
            x = xcoord(v)
            line(x, 275, x, 656, GRID if v else "#789995", 1 if v else 2)
            title = (f"{v:+.2f}" if scale == 1 else f"{v:+d}") if v else "0"
            text(x, 252, title, 16, MUTED, anchor="middle")
        for (s, j), rec in rows.items():
            y = 306+64*j+(-13 if s == 6 else 13)
            a, b = rec["ci95"]
            line(xcoord(a*scale), y, xcoord(b*scale), y, COLORS[s], 4)
            mean = rec["mean"]*scale
            marker(xcoord(mean), y, s)
            text(end, y+6, f"{mean:+.{digits}f}", 18, COLORS[s], 600, "end")
    text(64, 691, "点为 40 张图的平均配对差，横线为分层抽样的逐项 95% 区间。直接解码与恢复路径共用接收数据。", 17, MUTED)

    rect(36, 738, 1468, 222, "white", 17)
    text(64, 781, "整包恢复的 CLIP 类别效应", 23, INK, 700)
    text(420, 781, "左侧按信道试次，右侧按生成种子。每格均为提供真实类别减去关闭类别。", 17, MUTED)
    line(798, 804, 798, 938)
    for s, y in [(6, 866), (8, 917)]:
        marker(73, y, s)
        text(95, y+7, f"{s} dB", 19, COLORS[s], 600)
    for trial_group, ids, start, width in (
        (True, trials, 176, 599), (False, summary["seeds"], 821, 651),
    ):
        w = width / len(ids)
        for j, item in enumerate(ids):
            x = start + w*(j+.5)
            title = f"试次 {item}" if trial_group else f"种子 {item}"
            text(x, 824, title, 17, MUTED, 500, "middle")
            for s, y in [(6, 866), (8, 917)]:
                if trial_group:
                    row = summary["by_trial"][str(item)]["by_snr"][str(s)]
                    value = row["effects"]["class_effect"]["clip_clipped"]["mean"]
                else:
                    value = group[str(s)]["by_seed"][str(item)]["class_effect"]["clip_clipped"]
                rect(x-w/2+4, y-21, w-8, 42, "#e5f4f0" if s == 6 else "#fdf0e9", 7)
                text(x, y+7, f"{value:+.5f}", 19, COLORS[s], 600, "middle")

    text(48, 997, "图中不含首次接收（试次 0）。真实类别传输开销未计入。三个生成种子共用一帧，全票仅在三份预测一致时替换。", 17, INK)
    pieces.append("</g></svg>")
    return "\n".join(pieces)+"\n"
