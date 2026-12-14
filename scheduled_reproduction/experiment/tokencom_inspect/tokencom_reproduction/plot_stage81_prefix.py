"""Stage 81, reception indices 0 and 1. Standalone renderer, Python 3.9+.

python plot_stage81_prefix.py --evidence runs --output TokCom_stage81_trials01.svg

Both w=0 subpanels must refer to the exact same w=1 public archive. All
comparisons have equal weights per image. No new inference or third-party
packages are required.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import ceil, floor, fsum, isfinite, log10
from pathlib import Path
import re
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "runs"
OUTPUT = ROOT.parent.parent.parent / "outputs/TokCom_stage81_trials01.svg"
INPUTS = ("stage80_public_rows.json", "stage81_trial0_public_rows.json", "stage81_trial1_public_rows.json")
SNR = (6, 8)
IMAGES = range(10)
TRIALS = (0, 1)
SEEDS = (20261124, 20261125, 20261126)
METRICS = {
    "ter_pct": ("TER（%）", -1, 3),
    "psnr_raw": ("PSNR（dB）", 1, 4),
    "lpips_normalized": ("LPIPS", -1, 5),
    "clip_clipped": ("CLIP", 1, 5),
}
CLIP = "clip_clipped"
QUALITY = tuple(METRICS)[1:]
NAVY, GRAY, GRID = "#142F46", "#496276", "#D3DFE7"
FIRST, SECOND, GOOD, BAD = "#2469B1", "#B46B09", "#007862", "#AC401A"
FONT = "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', sans-serif"
NUMBER = "Consolas, 'DejaVu Sans Mono', monospace"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def bits(text):
    check(isinstance(text, str) and re.fullmatch(r"[0-9a-fA-F]{64}", text), "Invalid 256-bit mask")
    return int(text, 16)


def count(value):
    return bin(value).count("1")


def stem(s, i, t):
    return f"snr{0 if s == 6 else 4}_image{i:02d}_trial{t}"


def index(data, stage, trials):
    check(isinstance(data, dict) and data.get("stage") == stage and data.get("trials") == list(trials)
          and data.get("seeds") == list(SEEDS), "Unexpected study, trials or seeds")
    expected = set(product(SNR, IMAGES, trials, SEEDS))
    check(isinstance(data.get("rows"), list) and len(data["rows"]) == len(expected), "Incomplete panel")
    signals = data.get("signals")
    check(isinstance(signals, dict) and set(signals) == {stem(s, i, t) for s, i, t, _ in expected},
          "Incomplete or extra reception masks")
    table = {}
    for r in data["rows"]:
        check(isinstance(r, dict), "Expected a row object")
        s, i, t, seed = key = tuple(r.get(k) for k in ("snr_db", "image_index", "trial", "seed"))
        check(type(s) in (int, float) and all(type(v) is int for v in (i, t, seed))
              and key in expected and key not in table, f"Unexpected or duplicate observation {key}")
        tag = stem(s, i, t)
        check(r.get("key") == f"{tag}_seed{seed}", f"Inconsistent row identity {key}")
        for mode in ("direct", "generated"):
            q = r.get(mode)
            check(isinstance(q, dict) and all(type(q.get(k)) in (float, int) and isfinite(q[k]) for k in QUALITY),
                  f"Missing or invalid {mode} scores {key}")
        check(isinstance(signals[tag], dict), f"Missing signal {tag}")
        mask, before = (bits(signals[tag].get(k)) for k in ("mask", "before"))
        after = bits(r.get("after_bits"))
        totals = dict(masked=count(mask), before=count(before), after=count(after),
                      unmasked_errors=count(before & ~mask), masked_correct=count(mask & ~after),
                      repaired=count(before & ~after), spoiled=count(after & ~before))
        check(not ((before ^ after) & ~mask)
              and all(type(r.get(k)) is int and r[k] == v for k, v in totals.items())
              and type(r.get("ter_af")) in (int, float) and r["ter_af"] == totals["masked_correct"]/256,
              f"Inconsistent CRC or ID accounting {key}")
        if stage == 81:
            probe = (t, i, seed) == (1, 0, SEEDS[0])
            check(type(r.get("dummy_label")) is int and r["dummy_label"] == 0
                  and type(r.get("steps")) is int and type(r.get("dropped_steps")) is int
                  and r["steps"] == r["dropped_steps"] > 0, f"Incomplete class dropout {key}")
            check(r.get("probe_999_exact") is (True if probe else None), f"Unexpected placeholder check {key}")
        table[key] = r
    check(table.keys() == expected, "Unpaired observations")
    return table


def matched(base, trial0, trial1, base_digest):
    check(all(isinstance(x, dict) for x in (base, trial0, trial1)), "Malformed archive")
    check(isinstance(base_digest, str) and re.fullmatch("[0-9a-f]{64}", base_digest)
          and all(part.get("stage80_public_sha256") == base_digest for part in (trial0, trial1)),
          "The two trials must reference the supplied stage 80 evidence")
    plan = trial0.get("plan_sha256")
    check(isinstance(plan, str) and re.fullmatch("[0-9a-f]{64}", plan) and trial1.get("plan_sha256") == plan,
          "Class-free panels use different plans")
    yes = index(base, 80, range(5))
    no = {}
    for t, part in enumerate((trial0, trial1)):
        no.update(index(part, 81, [t]))
        for s, i in product(SNR, IMAGES):
            tag = stem(s, i, t)
            check(all(base["signals"][tag][k] == part["signals"][tag][k] for k in ("before", "mask")),
                  f"Reception mismatch {tag}")
            mask = bits(base["signals"][tag]["mask"])
            direct = yes[s, i, t, SEEDS[0]]["direct"]
            for seed in SEEDS:
                key = (s, i, t, seed)
                a, b = no[key], yes[key]
                check(a["direct"] == b["direct"] == direct, f"Unmatched direct decode {key}")
                off, on, change = bits(a["after_bits"]), bits(b["after_bits"]), bits(a.get("changed_vs_cmi_bits"))
                check(not (change & ~mask) and not ((off ^ on) & ~change) and not (change & ~(off | on)),
                      f"Impossible class-related ID changes {key}")
    return {k: yes[k] for k in no}, no


def mean(values):
    return fsum(values)/len(values)


def summarize(base, trial0, trial1, base_digest):
    """Read raw scores, pair seeds within each reception, then weight ten images equally."""
    yes, no = matched(base, trial0, trial1, base_digest)
    by_image, combined, clip = {}, {}, {}
    for s, k in product(SNR, METRICS):
        for i in IMAGES:
            direct, off, on, deltas = [], [], [], []
            for t in TRIALS:
                keys = [(s, i, t, seed) for seed in SEEDS]
                ref = yes[keys[0]]
                direct.append(100*ref["before"]/256 if k == "ter_pct" else ref["direct"][k])
                a, b = ([100*panel[key]["after"]/256 if k == "ter_pct" else panel[key]["generated"][k]
                         for key in keys] for panel in (no, yes))
                off.append(mean(a))
                on.append(mean(b))
                deltas.append(mean([y-x for x, y in zip(a, b)]))
            by_image[s, i, k] = dict(direct=mean(direct), without=mean(off), with_class=mean(on),
                                     paired=mean(deltas), trials=tuple(deltas))
        group = [by_image[s, i, k] for i in IMAGES]
        change = {field: mean([r[field] for r in group]) for field in ("direct", "without", "with_class", "paired")}
        change["improved"] = sum(v["paired"]*METRICS[k][1] > 0 for v in group)
        combined[s, k] = change
        if k == CLIP:
            clip[s] = tuple(mean([r["trials"][t] for r in group]) for t in TRIALS) + (change["paired"],)
    return by_image, combined, clip


def axis(values):
    """Same zero-inclusive scale and unrounded point coordinates for both panels."""
    low, high = min(0, min(values)), max(0, max(values))
    unit = 10**floor(log10(max(high-low, .0001)/3))
    step = next(x*unit for x in (1, 2, 2.5, 5, 10) if x*unit >= (high-low)/3)
    start, end = floor(low/step), ceil(high/step)
    if start == end:
        start, end = -1, 1
    if end-start > 4:
        step *= 2
        start, end = floor(low/step), ceil(high/step)
    return [n*step for n in range(start, end+1)]


def build_svg(base, trial0, trial1, hashes):
    images, combined, clip = summarize(base, trial0, trial1, hashes[INPUTS[0]])
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1920", height="1080",
                     viewBox="0 0 1920 1080", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "TokCom 第 81 阶段｜两次接收的类别信息配对比较"
    ET.SubElement(svg, "desc", id="desc").text = (
        "同一张开发图用相同的接收结果和生成种子比较有类别与无类别的解码结果。"
        + "。".join(f"{s} dB 首次、第二次和两次合并的 CLIP 均值差依次为 "
                     + "、".join(f"{v:+.6f}" for v in clip[s]) for s in SNR))
    ET.SubElement(svg, "metadata").text = json.dumps(hashes, sort_keys=True)

    def add(kind, **attrs):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, value, size=20, fill=NAVY, bold=False, anchor="start", num=False):
        add("text", x=x, y=y, font_family=NUMBER if num else FONT, font_size=size, text_anchor=anchor,
            fill=fill, font_weight=700 if bold else 400).text = str(value)

    def line(x1, y1, x2, y2, color=GRID, width=1):
        return add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def marker(x, y, arm):
        if arm == 0:
            return add("circle", cx=x, cy=y, r=5, fill=FIRST)
        if arm == 1:
            return add("rect", x=x-4.6, y=y-4.6, width=9.2, height=9.2, fill=SECOND)
        return add("polygon", points=f"{x},{y-7} {x+7},{y} {x},{y+7} {x-7},{y}", fill=NAVY,
                   stroke="white", stroke_width=1)

    add("rect", x=0, y=0, width=1920, height=1080, fill="white")
    text(48, 46, "TOKCOM     /     81     ·     CRC + CMI", 21, GOOD, True)
    text(1872, 46, "阶段性结果    /    每图每档已纳入 2 次接收，共计划 5 次", 21, GRAY, True, "end")
    text(46, 103, "提供真实类别后，两次接收的重建质量如何变化？", 41, NAVY, True)
    text(48, 148, "同一组 10 张开发图    /    6 dB 和 8 dB 共 40 次接收，每次配对 3 个生成种子    /    差值 = 有类别（w = 1）− 无类别（w = 0）", 23, GRAY)
    line(46, 174, 1874, 174, GRID, 2)
    line(965, 201, 965, 844)
    text(48, 219, "A    每张图的 CLIP 差值", 27, NAVY, True)
    for arm, (x, label) in enumerate(((443, "首次"), (598, "第二次"), (765, "两次合并"))):
        marker(x, 211, arm)
        text(x+17, 219, label, 20, (FIRST, SECOND, NAVY)[arm], True)
    ticks = axis([d for s, i in product(SNR, IMAGES) for d in images[s, i, CLIP]["trials"]])
    for panel, s in enumerate(SNR):
        left = 127 + 425*panel
        center = left+175
        text(center, 267, f"{s} dB", 24, NAVY, True, "middle")
        for arm, value in enumerate(clip[s]):
            text(left+43+132*arm, 307, f"{value:+.5f}", 20, (FIRST, SECOND, NAVY)[arm], True, "middle", True)
        def pos(v):
            return round(left + (v-ticks[0])/(ticks[-1]-ticks[0])*350, 3)
        for tick in ticks:
            xp = pos(tick)
            line(xp, 339, xp, 797, GRAY if tick == 0 else GRID, 1.8 if tick == 0 else 1)
            text(xp, 828, f"{tick:.6g}", 17, NAVY if tick == 0 else GRAY, tick == 0, "middle", True)
        for i in IMAGES:
            y = 361+i*46
            row = images[s, i, CLIP]
            values = (*row["trials"], row["paired"])
            points = [pos(d) for d in values]
            line(points[0], y-9, points[1], y+9, "#99ABB9", 2)
            for arm, (xp, dy) in enumerate(zip(points, (-9, 9, 0))):
                node = marker(xp, y+dy, arm)
                node.set("class", "paired-clip")
                name = ("首次", "第二次", "合并")[arm]
                ET.SubElement(node, "title").text = f"{s} dB · 图像 {i} · {name} CLIP 差值 {values[arm]:+.7f}"
    text(48, 307, "均值", 19, GRAY)
    for i in IMAGES:
        text(48, 368+46*i, f"图 {i}", 19, GRAY)
    line(48, 324, 925, 324)
    line(514, 245, 514, 798)
    text(1002, 219, "B    合并两次接收后的四项指标", 27, NAVY, True)
    text(1869, 219, "箭头表示改善方向", 19, GRAY, False, "end")
    for panel, s in enumerate(SNR):
        y = 270 + 309*panel
        text(1004, y, f"{s} dB", 24, NAVY, True)
        fields = ((1255, "direct", "直接解码"), (1393, "without", "无类别"), (1533, "with_class", "有类别"),
                  (1673, "paired", "差值"), (1817, "improved", "改善图数"))
        for x, _, label in fields:
            text(x, y, label, 19, GRAY, False, "middle")
        line(1003, y+16, 1873, y+16)
        for j, (k, (label, direction, digits)) in enumerate(METRICS.items()):
            yp = y+57+62*j
            r = combined[s, k]
            change = direction*r["paired"]
            fill = GOOD if change > 0 else BAD if change < 0 else GRAY
            if k == CLIP:
                add("rect", x=997, y=yp-34, width=883, height=55, fill="#F0F5F7")
            text(1005, yp, label + (" ↑" if direction == 1 else " ↓"), 20, NAVY, k == CLIP)
            for x, field, _ in fields:
                if field == "improved":
                    value = f"{r[field]}/10"
                elif field == "paired":
                    value = f"{r[field]:+.{digits}f}"
                else:
                    value = f"{r[field]:.{digits}f}"
                text(x, yp, value, 21, fill if field == "paired" else NAVY, field == "paired", "middle", True)
    add("rect", x=0, y=870, width=1920, height=210, fill="#EFF5F7")
    notes = [
        ("读图", "左图两档共用刻度，零线右侧表示 CLIP 提高。每行连接同一张图的首次与第二次差值，菱形表示两次均值。首次和第二次对应接收索引 0 和 1。"),
        ("配对", "每次共用接收端 CRC 掩码和生成种子。先对每图每次的 3 对结果取均值，再平均两次接收，最后对 10 张图等权平均。直接解码每图每档计 2 次。"),
        ("范围", "TER 统计全部位置的 ID 错误，差值单位为百分点。右表绿色为改善，橙色为退化。改善图数按未舍入的单图均值差统计，仅描述这 10 张图。"),
    ]
    for i, (label, detail) in enumerate(notes):
        text(48, 924+55*i, label, 22, NAVY, True)
        text(142, 924+55*i, detail, 21, NAVY)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def render(evidence=EVIDENCE, output=OUTPUT):
    folder, destination = Path(evidence), Path(output)
    check(destination.resolve() not in {(folder/name).resolve() for name in INPUTS}, "Output would replace input")
    blobs = [(folder/name).read_bytes() for name in INPUTS]
    hashes = {name: sha256(b).hexdigest() for name, b in zip(INPUTS, blobs)}
    panels = [json.loads(b, object_pairs_hook=unique) for b in blobs]
    xml = build_svg(*panels, hashes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(xml)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    render(options.evidence, options.output)
