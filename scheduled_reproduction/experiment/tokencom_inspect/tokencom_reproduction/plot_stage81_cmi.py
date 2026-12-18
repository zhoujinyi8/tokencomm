"""Compare the paired w=1 and w=0 public panels. Standard library, Python 3.9+.

python plot_stage81_cmi.py --with-cmi runs/stage80_public_rows.json --without-cmi runs/stage81_public_rows.json

Bit j is position j in a 256-bit string starting at the most significant bit.
The two error masks alone cannot detect an incorrect ID changing to another
incorrect ID. The third mask records actual ID differences, not error XOR.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import ceil, floor, fsum, isclose, isfinite, log10
from pathlib import Path
import re
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
WITH = ROOT / "runs/stage80_public_rows.json"
WITHOUT = ROOT / "runs/stage81_public_rows.json"
OUT_DIR = ROOT.parent.parent.parent if ROOT.parent.name == "tokencom_inspect" else ROOT
OUTPUT = OUT_DIR / "outputs/TokCom_stage81_cmi.svg"
SNR, SEEDS = (6, 8), (20261124, 20261125, 20261126)
IMAGES, TRIALS, N = range(10), range(5), 256
GRID = set(product(SNR, IMAGES, TRIALS, SEEDS))
METHODS = ("direct", "without", "with")
METRICS = {
    "ter_pct": ("A    Token ID 错误率（%）", -1, 3, "个百分点"),
    "psnr_raw": ("B    PSNR（dB）", 1, 4, " dB"),
    "lpips_normalized": ("C    LPIPS 距离", -1, 5, ""),
    "clip_clipped": ("D    CLIP 余弦相似度", 1, 5, ""),
}
QUALITY = tuple(METRICS)[1:]
NAVY, GRAY, LINE = "#142F46", "#4D6478", "#D4E1E8"
GOOD, BAD, TIE = "#007865", "#B74717", "#65748A"
FONT = "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', sans-serif"
NUM = "Consolas, 'DejaVu Sans Mono', monospace"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    out = dict(pairs)
    check(len(out) == len(pairs), "Duplicate JSON key")
    return out


def finite(v):
    return type(v) in (float, int) and isfinite(v)


def bits(value):
    check(isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{64}", value), "Expected 256 bits in hex")
    return int(value, 16)


def count(mask):
    return bin(mask).count("1")


def index(data, stage):
    check(isinstance(data, dict) and data.get("stage", stage) == stage, "Missing or swapped source")
    check(isinstance(data.get("rows"), list) and len(data["rows"]) == len(GRID),
          f"Stage {stage} requires 300 observations")
    table = {}
    for r in data["rows"]:
        check(isinstance(r, dict), "Malformed row")
        s, i, t, seed = key = tuple(r.get(k) for k in ("snr_db", "image_index", "trial", "seed"))
        check(finite(s) and all(type(v) is int for v in (i, t, seed)) and key in GRID and key not in table,
              f"Unexpected or repeated coordinate {key}")
        for mode in ("direct", "generated"):
            scores = r.get(mode)
            check(isinstance(scores, dict) and all(finite(scores.get(k)) for k in QUALITY),
                  f"Invalid {mode} scores at {key}")
        table[key] = r
    check(table.keys() == GRID, "Unpaired panel")
    return table


def channel(signals, stem):
    check(isinstance(signals, dict) and isinstance(signals.get(stem), dict), f"Missing reception {stem}")
    return bits(signals[stem].get("mask")), bits(signals[stem].get("before"))


def verify_counts(r, mask, before, key):
    after = bits(r.get("after_bits"))
    check(not ((before ^ after) & ~mask), f"Edited correctness outside CRC mask at {key}")
    expected = dict(masked=count(mask), before=count(before), after=count(after),
                    unmasked_errors=count(before & ~mask), masked_correct=count(mask & ~after),
                    spoiled=count(after & ~before), repaired=count(before & ~after))
    check(all(type(r.get(k)) is int and r[k] == n for k, n in expected.items()),
          f"Inconsistent error masks or counts at {key}")
    check(finite(r.get("ter_af")) and isclose(r["ter_af"], expected["masked_correct"]/N,
                                              abs_tol=1e-10, rel_tol=0), f"Invalid ter_af at {key}")
    return after


def validate(with_cmi, without_cmi):
    yes, no = index(with_cmi, 80), index(without_cmi, 81)
    transitions = {s: dict(repaired=0, spoiled=0, both_wrong=0, changed=0) for s in SNR}
    for s, i, t in product(SNR, IMAGES, TRIALS):
        stem = f"snr{0 if s == 6 else 4}_image{i:02d}_trial{t}"
        mask, before = channel(with_cmi.get("signals"), stem)
        if "signals" in without_cmi:
            check(channel(without_cmi["signals"], stem) == (mask, before), f"Unmatched reception {stem}")
        base = yes[s, i, t, SEEDS[0]]["direct"]
        for seed in SEEDS:
            key = (s, i, t, seed)
            a, b = no[key], yes[key]
            check(all(r["direct"][k] == base[k] for k in QUALITY for r in (a, b)),
                  f"Unmatched direct metrics at {key}")
            off, on = (verify_counts(r, mask, before, key) for r in (a, b))
            changed = bits(a.get("changed_vs_cmi_bits"))
            check(not (changed & ~mask) and not ((off ^ on) & ~changed)
                  and not (changed & ~(off | on)), f"Impossible ID changes at {key}")
            x = transitions[s]
            x["repaired"] += count(off & ~on)
            x["spoiled"] += count(on & ~off)
            x["both_wrong"] += count(changed & off & on)
            x["changed"] += count(changed)
    return yes, no, transitions


def average(values):
    return fsum(values)/len(values)


def summarize(with_cmi, without_cmi):
    """Compute image means and paired effects. A direct reception is counted only once."""
    yes, no, transitions = validate(with_cmi, without_cmi)
    images, means, paired, effects = {}, {}, {}, {}
    for s, k in product(SNR, METRICS):
        for i in IMAGES:
            for method, rows in (("direct", yes), ("without", no), ("with", yes)):
                direct = method == "direct"
                seeds = SEEDS[:1] if direct else SEEDS
                items = [rows[s, i, t, seed] for t, seed in product(TRIALS, seeds)]
                if k == "ter_pct":
                    result = 100*sum(r["before" if direct else "after"] for r in items)/(N*len(items))
                else:
                    result = average([r["direct" if direct else "generated"][k] for r in items])
                images[s, i, method, k] = result
            # Use the unrounded matched differences; equal weighting of images follows.
            keys = [(s, i, t, seed) for t, seed in product(TRIALS, SEEDS)]
            if k == "ter_pct":
                paired[s, i, k] = 100*sum(yes[p]["after"]-no[p]["after"] for p in keys)/(N*len(keys))
            else:
                paired[s, i, k] = average([yes[p]["generated"][k]-no[p]["generated"][k] for p in keys])
        for method in METHODS:
            means[s, method, k] = average([images[s, i, method, k] for i in IMAGES])
        effects[s, k] = average([paired[s, i, k] for i in IMAGES])
        check(isclose(effects[s, k], means[s, "with", k]-means[s, "without", k], abs_tol=1e-12),
              "Unbalanced paired means")
    for s, z in transitions.items():
        check(z["changed"] == z["repaired"]+z["spoiled"]+z["both_wrong"]
              and isclose(effects[s, "ter_pct"], 100*(z["spoiled"]-z["repaired"])/(N*150), abs_tol=1e-12),
              "ID transitions do not explain the TER difference")
    return means, images, paired, effects, transitions


def axis(values, precision):
    bound = max(max(map(abs, values)), 10**(-precision))
    unit = 10**(floor(log10(bound))-1)
    return ceil(bound/unit)*unit


def build_svg(with_cmi, without_cmi, hashes):
    means, images, paired, effects, transitions = summarize(with_cmi, without_cmi)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1080",
                     viewBox="0 0 1920 1080", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "TokCom 第 81 阶段｜接收端加入真实类别后的配对变化"
    ET.SubElement(svg, "desc", id="desc").text = (
        "每项均值按直接解码、无类别生成、有类别生成排列。差值为有类别减无类别。"
        + "。".join(f"{s} dB {name[5:]} " + "、".join(f"{means[s, m, k]:.{digits}f}" for m in METHODS)
                     + f"，差值 {effects[s, k]:+.{digits}f}{unit}"
                     for k, (name, _, digits, unit) in METRICS.items() for s in SNR))
    ET.SubElement(svg, "metadata").text = json.dumps(hashes, sort_keys=True)

    def add(kind, **attrs):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, label, size=20, color=NAVY, bold=False, anchor="start", numeric=False):
        add("text", x=x, y=y, font_family=NUM if numeric else FONT, font_size=size,
            font_weight=700 if bold else 400, fill=color, text_anchor=anchor).text = str(label)

    def line(x1, y1, x2, y2, color=LINE, width=1):
        return add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def color(change):
        return GOOD if change > 0 else BAD if change < 0 else TIE

    def marker(x, y, fill):
        if fill == GOOD:
            return add("circle", cx=x, cy=y, r=5.2, fill=fill)
        if fill == BAD:
            return add("rect", x=x-5, y=y-5, width=10, height=10, fill=fill)
        return add("circle", cx=x, cy=y, r=4.6, fill="white", stroke=fill, stroke_width=2)

    add("rect", x=0, y=0, width=1920, height=1080, fill="white")
    text(48, 45, "TOKCOM     /     81     ·     CRC     /     CMI", 21, GOOD, True)
    text(1100, 45, "加入类别信息后", 20, GRAY)
    for x, value, label in [(1310, GOOD, "改善"), (1480, BAD, "退化"), (1650, TIE, "持平")]:
        marker(x, 37, value)
        text(x+18, 45, label, 21, value, True)
    text(46, 104, "提供真实类别后，哪些图像的重建质量有所改善？", 41, NAVY, True)
    text(48, 147, "同一组 10 张开发图    /    每图每档 5 次接收，每次使用相同的 3 个生成种子    /    300 对生成结果    /    差值 = 有类别（w = 1）− 无类别（w = 0）", 23, GRAY)
    line(46, 171, 1874, 171, LINE, 2)
    for j, (k, (name, direction, digits, unit)) in enumerate(METRICS.items()):
        x, y = 48 + j%2*930, 210 + j//2*306
        limit = axis([paired[s, i, k] for s, i in product(SNR, IMAGES)], digits)
        text(x, y, name, 26, NAVY, True)
        text(x+454, y, "越高越好 ↑" if direction == 1 else "越低越好 ↓", 20, GOOD, True, "end")
        text(x+881, y, f"单图差值刻度  ±{limit:.6g}{unit}", 19, GRAY, False, "end")
        text(x, y+42, "SNR", 18, GRAY, True)
        for dx, label in [(110, "直接解码"), (207, "无类别"), (304, "有类别"), (407, "差值"), (841, "改善图数")]:
            text(x+dx, y+42, label, 18, GRAY, False, "middle")
        for i in IMAGES:
            text(x+491+30*i, y+42, i, 17, GRAY, False, "middle", True)
        line(x, y+55, x+890, y+55)
        line(x, y+150, x+890, y+150)
        for h, s in enumerate(SNR):
            yp = y+102+96*h
            text(x, yp+7, f"{s} dB", 19, NAVY, True)
            for m, dx in zip(METHODS, (110, 207, 304)):
                text(x+dx, yp+7, f"{means[s, m, k]:.{digits}f}", 19, NAVY, False, "middle", True)
            diff = effects[s, k]
            text(x+407, yp+7, f"{diff:+.{digits}f}", 19, color(direction*diff), True, "middle", True)
            line(x+476, yp, x+776, yp, GRAY, 1.3)
            for i in IMAGES:
                xp, d = x+491+30*i, paired[s, i, k]
                top = round(yp - 34*d/limit, 4)
                fill = color(d*direction)
                line(xp, yp, xp, top, fill, 3)
                point = marker(xp, top, fill)
                point.set("class", "paired-image")
                ET.SubElement(point, "title").text = (
                    f"{s} dB · 图像 {i} · {name[5:]} ｜ "
                    f"无类别 {images[s, i, 'without', k]:.{digits+2}f}，"
                    f"有类别 {images[s, i, 'with', k]:.{digits+2}f}，"
                    f"差值 {d:+.{digits+2}f}{unit}，对总体均值差的贡献 {d/10:+.{digits+3}f}{unit}")
            improved = sum(direction*paired[s, i, k] > 0 for i in IMAGES)
            text(x+841, yp+7, f"{improved}/10", 21, NAVY, True, "middle", True)
    line(960, 189, 960, 760)
    line(46, 463, 1874, 463)
    add("rect", x=0, y=777, width=1920, height=82, fill="#E9F3F3")
    for j, s in enumerate(SNR):
        x = 48+930*j
        z = transitions[s]
        text(x, 828, f"{s} dB", 22, NAVY, True)
        text(x+83, 828, f"改变 {z['changed']:,} 个 ID", 21, NAVY, True)
        text(x+310, 828, f"错变对 {z['repaired']:,}", 20, GOOD, True)
        text(x+500, 828, f"对变错 {z['spoiled']:,}", 20, BAD, True)
        text(x+679, 828, f"错换错 {z['both_wrong']:,}", 20, GRAY, True)
    notes = [
        ("逐图差值", "0–9 为图像索引。横线是零，向上为正差、向下为负差。同一指标两档共用刻度。颜色和形状按未舍入差值判断，错误率差值以百分点计。"),
        ("配对方式", "两个生成条件共用接收记录、CRC 掩码和随机种子。每图先平均 15 对结果，再对 10 张图等权平均。直接解码每图只计 5 次。"),
        ("ID 变化", "每档比较 38,400 个位置。错换错表示两个 ID 不同但都错误。错误率计入掩码外的错误。结果仅描述这 10 张开发图，未检验显著性。"),
    ]
    for i, (label, message) in enumerate(notes):
        text(48, 915+56*i, label, 22, NAVY, True)
        text(187, 915+56*i, message, 22, NAVY)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def render(with_cmi=WITH, without_cmi=WITHOUT, output=OUTPUT):
    paths = (Path(with_cmi), Path(without_cmi), Path(output))
    check(len({p.resolve() for p in paths}) == 3, "Inputs and output must be distinct")
    raw = [p.read_bytes() for p in paths[:2]]
    hashes = {f"stage{s}_sha256": sha256(b).hexdigest() for s, b in zip((80, 81), raw)}
    data = [json.loads(b, object_pairs_hook=unique_keys) for b in raw]
    content = build_svg(*data, hashes)
    paths[2].parent.mkdir(parents=True, exist_ok=True)
    paths[2].write_bytes(content)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--with-cmi", type=Path, default=WITH)
    p.add_argument("--without-cmi", type=Path, default=WITHOUT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    render(args.with_cmi, args.without_cmi, args.output)
