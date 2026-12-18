"""Draw the paired stage-79 seed comparison, using only the public JSON and Python 3.9+.

python plot_stage79_multiseed.py --input runs/stage79_public_rows.json --output TokCom_stage79_multiseed.svg

The input must contain exactly one complete row per image, SNR and seed.
Only an already validated, completely constructed figure is written to disk.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ceil, floor, fsum, isclose, isfinite, log10
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs/stage79_public_rows.json"
OUT_DIR = ROOT.parent.parent.parent if ROOT.parent.name == "tokencom_inspect" else ROOT
OUTPUT = OUT_DIR / "outputs/TokCom_stage79_multiseed.svg"
SNR = (6, 8)
SEEDS = (20261124, 20261125, 20261126)
IMAGES = range(10)
N = 256
METRICS = {
    "token_error_pct": ("A    Token ID 错误率（%）", -1, 2),
    "psnr_raw": ("B    PSNR（dB）", 1, 3),
    "lpips_normalized": ("C    LPIPS 距离", -1, 5),
    "clip_clipped": ("D    CLIP 余弦相似度", 1, 5),
}
NAVY, GRAY, GRID = "#142F46", "#50687C", "#D5E1E9"
TEAL, RUST, TIE = "#007866", "#B74815", "#65748A"
FONT = "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', sans-serif"
NUM = "Consolas, 'DejaVu Sans Mono', monospace"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON keys")
    return result


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def validate(data):
    """Reject missing, repeated or unpaired observations before computing means."""
    require(isinstance(data, dict) and isinstance(data.get("rows"), list), "Missing rows")
    expected = {(s, seed, i) for s in SNR for seed in SEEDS for i in IMAGES}
    require(len(data["rows"]) == len(expected), "Require all 60 paired observations")
    rows = {}
    for r in data["rows"]:
        require(isinstance(r, dict), "Invalid observation")
        s, seed, i = key = tuple(r.get(k) for k in ("snr_db", "seed", "image_index"))
        require(finite(s) and type(seed) is int and type(i) is int and key in expected,
                f"Unexpected coordinate {key}")
        require(key not in rows, f"Duplicate coordinate {key}")
        require(type(r.get("trial")) is int and r["trial"] == 1, f"Expected frozen trial 1 at {key}")
        names = ("masked", "before", "after", "repaired", "spoiled", "masked_correct")
        require(all(type(r.get(k)) is int and 0 <= r[k] <= N for k in names), f"Invalid counts at {key}")
        m, b, a, fixed, harmed, hits = (r[k] for k in names)
        # Earlier public rows omit this count. Unmasked positions can still contain errors.
        outside = r.get("unmasked_errors", a - (m - hits))
        require(type(outside) is int and hits <= m and 0 <= outside <= N-m
                and a == m-hits+outside and a == b-fixed+harmed
                and 0 <= fixed <= b-outside and 0 <= harmed <= m-b+outside,
                f"Inconsistent token transitions at {key}")
        require(finite(r.get("ter_af")) and isclose(r["ter_af"], hits/N, abs_tol=1e-10, rel_tol=0),
                f"Incorrect masked hit fraction at {key}")
        for mode in ("direct", "generated"):
            values = r.get(mode)
            require(isinstance(values, dict) and all(finite(values.get(k)) for k in list(METRICS)[1:]),
                    f"Incomplete or non-finite {mode} scores at {key}")
        rows[key] = r
    require(rows.keys() == expected, "Incomplete coordinate grid")
    for s in SNR:
        for i in IMAGES:
            ref = rows[s, SEEDS[0], i]
            for seed in SEEDS[1:]:
                row = rows[s, seed, i]
                require(all(row[k] == ref[k] for k in ("trial", "before", "masked"))
                        and row["after"]+row["masked_correct"] == ref["after"]+ref["masked_correct"]
                        and all(row["direct"][k] == ref["direct"][k] for k in list(METRICS)[1:]),
                        f"Baseline differs across seeds at {s} dB, image {i}")
    return rows


def summarize(data):
    rows = validate(data)
    means = {}
    for s in SNR:
        for seed in (None, *SEEDS):
            # The three copies of the initial reception were checked above. Count it once.
            group = [rows[s, seed or SEEDS[0], i] for i in IMAGES]
            mode, count = ("direct", "before") if seed is None else ("generated", "after")
            means[s, seed, "token_error_pct"] = 100*sum(r[count] for r in group)/(N*len(group))
            for metric in list(METRICS)[1:]:
                means[s, seed, metric] = fsum(r[mode][metric] for r in group)/len(group)
    return means


def scale(values, metric, precision):
    """One shared axis per pair of SNR panels. Reserve space for all markers."""
    low, high = min(values), max(values)
    extent = max(high-low, 10**(1-precision))
    unit = 10**floor(log10(extent/3.5))
    step = next(v*unit for v in (1, 2, 2.5, 5, 10) if v*unit >= extent/3.5)
    left, right = floor(low/step), ceil(high/step)
    if left == right:
        left -= 1
        right += 1
    if metric == "token_error_pct":
        left, right = max(0, left), min(floor(100/step), right)
    ticks = [round(k*step, 10) for k in range(left, right+1)]
    if len(ticks) > 4:
        ticks = ticks[::2]
    lower, upper = min(low, ticks[0]), max(high, ticks[-1])
    pad = max(upper-lower, extent)*.05
    return lower-pad, upper+pad, ticks


def build_svg(data, digest):
    means = summarize(data)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1080",
                     viewBox="0 0 1920 1080", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "TokCom 第 79 阶段｜固定接收结果下的三种生成随机种子"
    ET.SubElement(svg, "desc", id="desc").text = (
        "每个信噪比均包含相同的十张开发图。每项按直接解码、20261124、20261125、20261126 的顺序给出均值。"
        + "。".join(f"{s} dB {label[5:]} " + "、".join(f"{means[s, seed, k]:.{digits}f}"
                     for seed in (None, *SEEDS)) for k, (label, _, digits) in METRICS.items() for s in SNR))
    ET.SubElement(svg, "metadata").text = "stage79_public_rows.json SHA-256 " + digest

    def add(kind, **attrs):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, label, size=20, color=NAVY, bold=False, anchor="start", numeric=False):
        add("text", x=x, y=y, font_family=NUM if numeric else FONT, font_size=size,
            font_weight=700 if bold else 400, fill=color, text_anchor=anchor).text = str(label)

    def line(x1, y1, x2, y2, color=GRID, width=1, dashed=False):
        add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width,
            stroke_dasharray="5 5" if dashed else "none")

    def marker(x, y, color):
        if color == NAVY:
            add("polygon", points=f"{x},{y-8} {x+8},{y} {x},{y+8} {x-8},{y}", fill=color)
        elif color == RUST:
            add("rect", x=x-6, y=y-6, width=12, height=12, fill=color)
        else:
            add("circle", cx=x, cy=y, r=5.8, fill="white" if color == TIE else color,
                stroke=color, stroke_width=2)

    add("rect", x=0, y=0, width=1920, height=1080, fill="white")
    text(48, 45, "TOKCOM     /     79     ·     CRC + CMI", 21, TEAL, True)
    for x, color, label in [(1160, NAVY, "直接解码"), (1354, TEAL, "均值改善"),
                            (1546, RUST, "均值退化"), (1736, TIE, "均值持平")]:
        marker(x, 37, color)
        text(x+19, 45, label, 21, color, True)
    text(46, 103, "固定接收结果，对比三种生成随机种子与直接解码", 42, NAVY, True)
    text(48, 148, "同一组 10 张开发图    /    每图每档固定使用第 2 次接收记录（trial = 1）    /    每个种子各生成 1 次    /    接收端使用 CRC 掩码，生成时提供真实类别", 23, GRAY)
    line(46, 174, 1874, 174, GRID, 2)
    for j, (k, (title, direction, precision)) in enumerate(METRICS.items()):
        x, y = 48 + (j % 2)*930, 216 + (j // 2)*350
        text(x, y, title, 27, NAVY, True)
        text(x+886, y, "向右更好 →" if direction == 1 else "← 向左更好", 20, TEAL, True, "end")
        text(x, y+41, "方法 / 种子", 19, GRAY)
        line(x, y+55, x+890, y+55)
        line(x+508, y+23, x+508, y+279)
        for i, seed in enumerate((None, *SEEDS)):
            text(x, y+89+44*i, seed or "直接解码", 21, NAVY, seed is None, "start", seed is not None)
        vals = [means[s, seed, k] for s in SNR for seed in (None, *SEEDS)]
        lo, hi, ticks = scale(vals, k, precision)
        for h, s in enumerate(SNR):
            start = x+135+389*h
            def pos(value):
                return round(start + 246*(value-lo)/(hi-lo), 3)
            text(start+123, y+41, f"{s} dB", 22, NAVY, True, "middle")
            text(start+361, y+41, "均值", 19, GRAY, False, "end")
            for t in ticks:
                xp = pos(t)
                line(xp, y+66, xp, y+234)
                text(xp, y+265, f"{t:g}", 17, GRAY, False, "middle", True)
            baseline = means[s, None, k]
            base = pos(baseline)
            line(base, y+66, base, y+234, GRAY, 1.6, True)
            for i, seed in enumerate((None, *SEEDS)):
                value = means[s, seed, k]
                yp, xp = y+82+44*i, pos(value)
                diff = direction*(value-baseline)
                color = NAVY if seed is None else TEAL if diff > 0 else RUST if diff < 0 else TIE
                if seed is not None:
                    line(base, yp, xp, yp, color, 3)
                marker(xp, yp, color)
                label = f"{value:.{precision}f}" + ("%" if k == "token_error_pct" else "")
                text(start+361, yp+7, label, 21, color, True, "end", True)

    line(960, 198, 960, 841)
    line(46, 513, 1874, 513)
    add("rect", x=0, y=870, width=1920, height=210, fill="#EFF5F7")
    notes = [
        ("比较基准", "同一指标在 6 dB 和 8 dB 下共用刻度。竖虚线为该档直接解码均值，横线连接各生成均值与基准。颜色按未舍入的均值判断。"),
        ("指标口径", "每组比较全部 2,560 个 token ID，错误率包含未掩码位置的错误。PSNR 使用原始输出，LPIPS 和 CLIP 使用裁剪至 [0, 1] 的图像。"),
        ("解读范围", "每档内三个种子复用同一批接收结果，两档之间不假定噪声相同。横线不表示置信区间。结果仅描述这 10 张开发图，不用于挑选种子。"),
    ]
    for i, (label, message) in enumerate(notes):
        text(48, 926+55*i, label, 22, NAVY, True)
        text(186, 926+55*i, message, 22, NAVY)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def render(source=SOURCE, output=OUTPUT):
    source, output = Path(source), Path(output)
    require(source.resolve() != output.resolve(), "Output must not overwrite input")
    raw = source.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_keys)
    content = build_svg(data, sha256(raw).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(content)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    render(args.input, args.output)
