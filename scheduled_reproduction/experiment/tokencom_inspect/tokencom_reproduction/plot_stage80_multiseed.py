"""Plot stage 80 from the complete public JSON using only Python 3.9+.

python plot_stage80_multiseed.py --input runs/stage80_public_rows.json --output TokCom_stage80_multiseed.svg

Each cell averages the same five receptions before comparison. The score table
then averages ten images, never counting seeds as additional independent images.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs/stage80_public_rows.json"
OUT_DIR = ROOT.parent.parent.parent if ROOT.parent.name == "tokencom_inspect" else ROOT
OUTPUT = OUT_DIR / "outputs/TokCom_stage80_multiseed.svg"
SNR, SEEDS = (6, 8), (20261124, 20261125, 20261126)
IMAGES, TRIALS, N = range(10), range(5), 256
METRICS = {
    "token_error_pct": ("A    Token ID 错误率（%）", -1, 2, "百分点"),
    "psnr_raw": ("B    PSNR（dB）", 1, 3, "dB"),
    "lpips_normalized": ("C    LPIPS 距离", -1, 5, ""),
    "clip_clipped": ("D    CLIP 余弦相似度", 1, 5, ""),
}
QUALITY = tuple(METRICS)[1:]
NAVY, GRAY, GRID = "#142F46", "#4C6479", "#D3DFE7"
GOOD, BAD, TIE = "#007866", "#B74815", "#65748A"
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
    require(isinstance(data, dict) and isinstance(data.get("rows"), list), "Missing rows")
    expected = set(product(SNR, SEEDS, IMAGES, TRIALS))
    require(len(data["rows"]) == len(expected), "Require all 300 paired observations")
    rows, direct = {}, {}
    counts = ("masked", "before", "after", "repaired", "spoiled", "masked_correct", "unmasked_errors")
    for r in data["rows"]:
        require(isinstance(r, dict), "Invalid observation")
        s, seed, i, trial = key = tuple(r.get(k) for k in ("snr_db", "seed", "image_index", "trial"))
        require(finite(s) and all(type(v) is int for v in (seed, i, trial)) and key in expected,
                f"Unexpected coordinate {key}")
        require(key not in rows, f"Duplicate coordinate {key}")
        require(all(type(r.get(k)) is int and 0 <= r[k] <= N for k in counts), f"Invalid counts at {key}")
        m, b, a, fixed, harmed, hits, outside = (r[k] for k in counts)
        require(hits <= m and outside <= N-m and a == m-hits+outside and a == b-fixed+harmed
                and fixed <= b-outside and harmed <= m-b+outside, f"Inconsistent token counts at {key}")
        require(finite(r.get("ter_af")) and isclose(r["ter_af"], hits/N, abs_tol=1e-10, rel_tol=0),
                f"Incorrect masked hit fraction at {key}")
        for mode in ("direct", "generated"):
            scores = r.get(mode)
            require(isinstance(scores, dict) and all(finite(scores.get(k)) for k in QUALITY),
                    f"Incomplete {mode} metrics at {key}")
        control = (b, m, outside, *(r["direct"][k] for k in QUALITY))
        require(direct.setdefault((s, i, trial), control) == control,
                f"Different reception or direct scores across generation seeds at {key}")
        rows[key] = r
    require(rows.keys() == expected, "Incomplete coordinate grid")
    return rows


def summarize(data):
    """Return 32 means, their per-image values and the 240 paired differences."""
    rows = validate(data)
    images, means, paired = {}, {}, {}
    for s, seed in product(SNR, (None, *SEEDS)):
        mode, count = ("direct", "before") if seed is None else ("generated", "after")
        for i in IMAGES:
            group = [rows[s, seed or SEEDS[0], i, t] for t in TRIALS]
            images[s, seed, i, "token_error_pct"] = 100*sum(r[count] for r in group)/(N*len(group))
            for k in QUALITY:
                images[s, seed, i, k] = fsum(r[mode][k] for r in group)/len(group)
        for k in METRICS:
            means[s, seed, k] = fsum(images[s, seed, i, k] for i in IMAGES)/len(IMAGES)
            if seed is not None:
                for i in IMAGES:
                    paired[s, seed, i, k] = images[s, seed, i, k]-images[s, None, i, k]
    return means, images, paired


def directions(paired, s, k):
    """Classify images by agreement across all three seed-specific paired means."""
    sign = METRICS[k][1]
    changes = [[sign*paired[s, seed, i, k] for seed in SEEDS] for i in IMAGES]
    good = sum(min(v) > 0 for v in changes)
    bad = sum(max(v) < 0 for v in changes)
    return good, bad, len(IMAGES)-good-bad


def build_svg(data, digest):
    means, images, paired = summarize(data)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1080",
                     viewBox="0 0 1920 1080", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "TokCom 第 80 阶段｜生成结果与直接解码的均值及逐图配对比较"
    ET.SubElement(svg, "desc", id="desc").text = (
        "每个信噪比的十张开发图各接收五次。圆点为改善，方块为退化，横杠为持平。"
        "各项均值依次为直接解码、20261124、20261125、20261126。"
        + "。".join(f"{s} dB {name[5:]} " + "、".join(f"{means[s, seed, k]:.{digits}f}"
                     for seed in (None, *SEEDS)) for k, (name, _, digits, _) in METRICS.items() for s in SNR))
    ET.SubElement(svg, "metadata").text = "stage80_public_rows.json SHA-256 " + digest

    def add(kind, **attrs):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, label, size=20, color=NAVY, bold=False, anchor="start", numeric=False):
        add("text", x=x, y=y, font_family=NUM if numeric else FONT, font_size=size,
            font_weight=700 if bold else 400, fill=color, text_anchor=anchor).text = str(label)

    def line(x1, y1, x2, y2, color=GRID, width=1):
        return add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def color(diff):
        return GOOD if diff > 0 else BAD if diff < 0 else TIE

    def marker(x, y, fill, detail=None):
        if fill == GOOD:
            node = add("circle", cx=x, cy=y, r=6.2, fill=fill)
        elif fill == BAD:
            node = add("rect", x=x-5.6, y=y-5.6, width=11.2, height=11.2, fill=fill)
        else:
            node = line(x-6, y, x+6, y, TIE, 3)
        if detail is not None:
            node.set("class", "paired-image")
            ET.SubElement(node, "title").text = detail

    add("rect", x=0, y=0, width=1920, height=1080, fill="white")
    text(48, 45, "TOKCOM     /     80     ·     CRC + CMI", 21, GOOD, True)
    text(1108, 45, "相对直接解码", 20, GRAY)
    for x, value, label in [(1301, GOOD, "改善"), (1470, BAD, "退化"), (1639, TIE, "持平")]:
        marker(x, 37, value)
        text(x+19, 45, label, 21, value, True)
    text(46, 103, "生成随机种子改变后，哪些图像仍有改善？", 42, NAVY, True)
    text(48, 148, "同一组 10 张开发图    /    每图每档接收 5 次，每次用 3 个种子生成    /    接收端 CRC 掩码，生成时提供真实类别    /    共 100 次接收、300 组生成结果", 23, GRAY)
    line(46, 174, 1874, 174, GRID, 2)
    for j, (k, (name, direction, digits, unit)) in enumerate(METRICS.items()):
        x, y = 48 + (j % 2)*930, 211 + (j // 2)*350
        text(x, y, name, 26, NAVY, True)
        text(x+886, y, "越高越好 ↑" if direction == 1 else "越低越好 ↓", 20, GOOD, True, "end")
        line(x+500, y+21, x+500, y+280)
        text(x, y+75, "方法 / 种子", 19, GRAY)
        line(x, y+86, x+890, y+86)
        line(x, y+245, x+890, y+245)
        for row, seed in enumerate((None, *SEEDS)):
            text(x, y+114+39*row, seed or "直接解码", 20, NAVY, seed is None, "start", seed is not None)
        for h, s in enumerate(SNR):
            g = x+115+390*h
            text(g+192, y+41, f"{s} dB", 22, NAVY, True, "middle")
            text(g+48, y+75, "均值", 18, GRAY, False, "middle")
            text(g+135, y+75, "差值", 18, GRAY, False, "middle")
            text(g+283, y+75, "图像索引", 18, GRAY, False, "middle")
            base = means[s, None, k]
            text(g+84, y+114, f"{base:.{digits}f}", 19, NAVY, True, "end", True)
            text(g+135, y+114, "—", 19, GRAY, False, "middle")
            for i in IMAGES:
                text(g+200+18.5*i, y+114, i, 17, GRAY, False, "middle", True)
            for row, seed in enumerate(SEEDS, 1):
                yp = y+114+39*row
                val = means[s, seed, k]
                diff = val-base
                text(g+84, yp, f"{val:.{digits}f}", 19, NAVY, False, "end", True)
                text(g+181, yp, f"{diff:+.{digits}f}", 19, color(diff*direction), True, "end", True)
                for i in IMAGES:
                    delta = paired[s, seed, i, k]
                    detail = (f"{s} dB · 图像 {i} · 种子 {seed} · {name[5:]} ｜ "
                              f"直接解码 {images[s, None, i, k]:.{digits+2}f}，"
                              f"生成 {images[s, seed, i, k]:.{digits+2}f}，差值 {delta:+.{digits+2}f} {unit}")
                    marker(g+200+18.5*i, yp-6, color(delta*direction), detail)
            a, b, c = directions(paired, s, k)
            text(g+192, y+274, f"均改善 {a} 张    均退化 {b} 张    其他 {c} 张", 18, GRAY, False, "middle")
    line(960, 192, 960, 846)
    line(46, 514, 1874, 514)
    add("rect", x=0, y=866, width=1920, height=214, fill="#EFF5F7")
    notes = [
        ("配对方式", "每张图先平均 5 次接收，再对 10 张图等权平均。差值为生成减直接解码。每格标记按该图未舍入的差值判断方向，不能据此推断显著性。"),
        ("逐图比较", "同一列对应同一张图。均改善或均退化要求 3 个种子方向一致，其他包括方向不一致或有持平。种子复用同一批接收记录。"),
        ("指标口径", "错误率计入未掩码位置的错误，差值单位为百分点。PSNR 使用原始输出，LPIPS 和 CLIP 使用裁剪至 [0, 1] 的图像。仅描述这 10 张开发图。"),
    ]
    for i, (label, message) in enumerate(notes):
        text(48, 922+55*i, label, 22, NAVY, True)
        text(186, 922+55*i, message, 22, NAVY)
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
