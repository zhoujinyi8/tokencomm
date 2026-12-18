"""Describe sensitivity to matched model seeds within fixed Stage 87 receptions.

The primary paired estimate and sampling unit stay unchanged. For each received
frame and comparator, count strict wins over three matched seeds, retain ties
separately, and report the range across seeds. Never pool in the initial draw.
"""
import argparse
import csv
import io
import math
from hashlib import sha256
from itertools import product
from pathlib import Path

from verify_stage87_csv import DB, SEEDS, TRIALS, avg, bind, need, read_csv


def frame_stats(crc, oracle, direct):
    need(len(crc) == len(oracle) == len(SEEDS), "three matched seeds required")
    need(all(math.isfinite(v) for v in (*crc, *oracle, direct)), "non-finite LPIPS")
    row = {"crc_range": max(crc)-min(crc), "oracle_range": max(oracle)-min(oracle)}
    for ref, values in (("crc", crc), ("direct", [direct]*len(SEEDS))):
        delta = [o-v for o, v in zip(oracle, values)]
        key = "vs_" + ref + "_"
        row[key+"wins"] = sum(d < 0 for d in delta)
        row[key+"ties"] = sum(d == 0 for d in delta)
        row[key+"mean"] = avg(delta)
        row.update({key+str(z): d for z, d in zip(SEEDS, delta)})
    return row


def summarize(frames, ref):
    need(frames and ref in ("crc", "direct"), "expected frames and a reference")
    key = "vs_" + ref + "_"
    hist = [0]*4
    for f in frames:
        w, t = f[key+"wins"], f[key+"ties"]
        need(0 <= w <= 3 and 0 <= t <= 3-w, "invalid win or tie counts")
        hist[w] += 1
    return dict(histogram=hist, wins=sum(k*n for k, n in enumerate(hist)),
                ties=sum(f[key+"ties"] for f in frames),
                mean_wins=sum(f[key+"mean"] < 0 for f in frames))


def seed_rows(grid, direct, through):
    rows = []
    for t, i, db in product(TRIALS[:min(through, 4)], range(40), DB):
        f = [grid[t, i, db, z] for z in SEEDS]
        crc = [float(r["crc_lpips_normalized"]) for r in f]
        oracle = [float(r["oracle_lpips_normalized"]) for r in f]
        v = direct[t, i, db]
        rows.append(dict(frame=f"im{i:02d}_db{db}_t{t}", trial=t, image_index=i, snr_db=db,
                         direct_lpips=v, **frame_stats(crc, oracle, v)))
    return rows


def markdown(rows, stem, digest):
    lines = [
        "# 三个模型种子是否都能改善图像？", "",
        f"这项探索性分析使用 40 张开发图、{len(rows)//80} 次追加接收，共 {len(rows)} 帧、"
        f"{len(rows)*3} 组配对。按同一张图、同一次接收、同一信噪比固定一帧，"
        f"比较模型种子 {', '.join(map(str, SEEDS))}。每帧直接解码一次，所有种子共用这一参照。"
        "首次接收不计入。", "",
        "两种生成方法都提供真实类别。离线组借助发送端确定错包，无法直接用于普通接收机。"
        "差值等于离线组的归一化 LPIPS 减去对照值。严格小于零记为改善，按未舍入值比较。"
        "帧均改善按三个差值的平均数判断。多次接收与不同种子共享图像，独立图像仍为 40 张。", "",
        "## 每帧有几个种子改善", "",
        "| 信噪比 | 对照 | 帧数 | 3 个 | 2 个 | 1 个 | 0 个 | 帧均改善 | 配对改善 | 配对持平 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = {db: [r for r in rows if r["snr_db"] == db] for db in DB}
    refs = (("crc", "CRC"), ("direct", "直接解码"))
    for db, group in groups.items():
        for ref, title in refs:
            q = summarize(group, ref)
            hist = " | ".join(map(str, reversed(q["histogram"])))
            lines.append(f"| {db} dB | {title} | {len(group)} | {hist} | {q['mean_wins']} | "
                         f"{q['wins']}/{3*len(group)} | {q['ties']} |")
    lines += ["", "## 固定接收帧后，换种子带来的 LPIPS 波动", "",
              "逐帧计算三个种子的最大值减去最小值，再对帧等权平均。极差只描述选定种子的离散程度。"
              "直接解码没有生成随机性。", "",
              "| 信噪比 | CRC 平均极差 | 离线真值平均极差 |", "|---|---:|---:|"]
    for db, group in groups.items():
        lines.append(f"| {db} dB | {avg(r['crc_range'] for r in group):.5f} | "
                     f"{avg(r['oracle_range'] for r in group):.5f} |")
    lines += ["", "## 哪些帧最值得检查", "",
              "下表按差值从大到小选出首项。正值表示退步，若最大差值仍为负，则全部改善。"
              "图像编号从 0 开始。这些极端样本仅用于排查，主分析保留所有样本。", "",
              "| 信噪比 | 对照 | 帧均差最大 | 帧均差 | 单种子差最大 | 种子 | 单次差 |",
              "|---|---|---|---:|---|---:|---:|"]
    for db, group in groups.items():
        for ref, title in refs:
            k = "vs_"+ref+"_"
            peak = max(group, key=lambda f: f[k+"mean"])
            f, z = max(product(group, SEEDS), key=lambda p: p[0][k+str(p[1])])
            lines.append(f"| {db} dB | {title} | {peak['frame']} | {peak[k+'mean']:+.6f} | "
                         f"{f['frame']} | {z} | {f[k+str(z)]:+.6f} |")
    lines += ["", f"[逐帧差值表]({stem}seeds.csv) · [主分析]({stem}results.md) · "
              f"[直接解码对照]({stem}direct.md) · [原始配对表]({stem}pairs.csv)", "",
              "原始配对表 SHA-256 `"+digest+"`。", ""]
    return "\n".join(lines)


def build(reports, evidence, through, out):
    stem = f"TokCom_stage87_n{through}_"
    source = reports/(stem+"pairs.csv")
    grid, n, count = read_csv(source)
    need(n == 40 and count == through, "use completed draws on all 40 images")
    direct = bind(grid, evidence, count, (reports/(stem+"results.md")).read_text(encoding="utf-8-sig"),
                  (reports/(stem+"direct.md")).read_text(encoding="utf-8-sig"))
    rows = seed_rows(grid, direct, through)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    report = markdown(rows, stem, sha256(source.read_bytes()).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    (out/(stem+"seeds.csv")).write_bytes(table.getvalue().encode("utf-8"))
    (out/(stem+"seeds.md")).write_bytes(report.encode("utf-8"))
    print(f"Rebuilt seed diagnostics for {len(rows)} frames, {len(rows)*3} pairs, 40 images.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reports", "evidence", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--through", type=int, choices=range(1, 6), required=True)
    args = p.parse_args()
    build(args.reports, args.evidence, args.through, args.out)
