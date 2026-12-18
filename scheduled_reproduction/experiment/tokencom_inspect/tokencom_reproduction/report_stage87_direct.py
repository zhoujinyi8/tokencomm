"""Exploratory comparison with the same received frame decoded without repairs."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import analyze_stage87 as main
from verify_stage87_pairs import verify

REFERENCE = "c28781251f012851236bd35748259af05de8e46099b93bef074e5496d3268bea"
NAMES = {"lpips_normalized": "LPIPS ↓", "clip_clipped": "CLIP ↑", "psnr_raw": "PSNR ↑ (dB)",
         "residual_ter": "残余 TER ↓ (%)"}
SEEDS = main.SEEDS
ARMS = main.ARMS


def comparison(rows, records, trials):
    """Compute each direct score once per frame, averaging model outputs by seed first."""
    pairs = {}
    for r in rows:
        if r["trial"] == 0:
            continue
        tag = r["stem"]
        ref = records[tag]
        main.require(ref["role"] == "direct" and ref["errors"] == r["before"]
                     and all(ref[k] == r[k] for k in ("trial", "stem", "snr_db", "image_index", "phy_sha256")),
                     "direct frame identity " + tag)
        group = pairs.setdefault((r["image_index"], r["snr_db"], r["trial"]), {})
        main.require(r["seed"] not in group, "duplicate seed")
        group[r["seed"]] = r
    n, rem = divmod(len(pairs), 2*len(trials))
    main.require(n in (10, 20, 30, 40) and rem == 0 and (n == 40 or trials == (1,)), "draw coverage")
    main.require(set(pairs) == {(i, db, t) for i in range(n) for db in main.SNRS for t in trials}
                 and all(set(seeds) == set(SEEDS) for seeds in pairs.values()), "incomplete pairing")
    vals, changes, blocks = {}, {}, {}
    for db in main.SNRS:
        for metric in NAMES:
            def value(r, arm):
                if arm == "direct":
                    return r["before"]/256 if metric == "residual_ter" else records[r["stem"]]["score"][metric]
                return r[arm]["after"]/256 if metric == "residual_ter" else r[arm][metric]

            for arm in ("direct",) + ARMS:
                column = []
                for i in range(n):
                    frames = [pairs[i, db, t] for t in trials]
                    if arm == "direct":
                        column.append(main.mean(value(f[SEEDS[0]], arm) for f in frames))
                    else:
                        column.append(main.mean(main.mean(value(f[z], arm) for z in SEEDS) for f in frames))
                main.require(all(math.isfinite(v) for v in column), "non-finite value")
                vals[db, metric, arm] = column
                if arm != "direct":
                    changes[db, metric, arm] = [v-d for v,d in zip(column,vals[db,metric,"direct"])]
        for t in trials:
            for z in SEEDS:
                cell = [pairs[i,db,t][z] for i in range(n)]
                a = main.mean(r["oracle"]["lpips_normalized"] for r in cell)
                c = main.mean(r["crc"]["lpips_normalized"] for r in cell)
                d = main.mean(records[r["stem"]]["score"]["lpips_normalized"] for r in cell)
                blocks[db,t,z] = (a-c,a-d)
    return n,vals,changes,blocks


def render(rows, records, trials):
    n, values, changes, blocks = comparison(rows, records, trials)
    intervals = main.intervals(changes, n)
    lines = ["# 与同帧直接解码相比，恢复后的图像更接近原图吗？", "",
             f"补充分析覆盖 {n} 张开发图、{len(trials)} 次追加接收、{n*len(trials)*2} 帧。"
             "每帧直接解码一次。两种恢复方法都提供真实类别，每帧各运行三个种子，先取均值再与直接解码配对。"
             "首次接收未纳入。真值错包掩码依赖发送端参考，仅用于离线诊断。", "",
             "阶段 87 的预定主比较为真值掩码与 CRC 掩码的 LPIPS 差。"
             "本表增加直接解码作为探索性参照，观察改变错包定位后能否超过不作恢复的结果。"
             "两种恢复的差值都用恢复后指标减去直接解码指标，残余 TER 差以百分点表示。", ""]
    for db in main.SNRS:
        lines += [f"## {db} dB", "", "| 指标 | 直接解码 | CRC | CRC 差 | 离线真值 | 离线真值差 | 真值组优于直接解码的图 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for metric, label in NAMES.items():
            k = 100 if metric == "residual_ter" else 1
            p = 3 if metric in ("residual_ter","psnr_raw") else 5
            sequence = [label]
            for arm in ("direct",) + ARMS:
                key = (db,metric,arm)
                sequence.append(f"{main.mean(values[key])*k:.{p}f}")
                if arm == "direct":
                    continue
                diff = f"{main.mean(changes[key])*k:+.{p}f}"
                if intervals[key]:
                    diff += " [" + ", ".join(f"{x*k:+.{p}f}" for x in intervals[key]) + "]"
                sequence.append(diff)
            direction = 1 if metric in main.HIGHER else -1
            wins = sum(v*direction > 0 for v in changes[db,metric,"oracle"])
            sequence.append(f"{wins}/{n}")
            lines.append("| " + " | ".join(sequence) + " |")
        lines += [""]
    lines += ["## 每个信道试次和种子的平均 LPIPS 差", "",
              "负值代表更接近原图。每个单元格都保留相同开发图，不能将表格的行数视作独立图像数。", "",
              "| 信噪比 | 追加试次 | 模型种子 | 真值 − CRC | 真值 − 直接解码 |",
              "|---|---:|---:|---:|---:|"]
    for (db,t,z),(a,b) in blocks.items():
        lines.append(f"| {db} dB | {t} | {z} | {a:+.5f} | {b:+.5f} |")
    lines += ["", "按图像等权平均。"
              + ("方括号为分十类、按图配对重采样 20,000 次的逐项 95% 区间，未校正多重比较或中期查看。"
                 if n>10 else "每类仅一张图，未估计区间。"),
              "", "两种恢复方法均未计入类别传输成本。离线真值组也未计入真值错包位置的获取成本。"
              "各帧传输 1,664 个前向符号，沿用原有物理信道。", "", f"直接解码评分文件 SHA-256 为 `{REFERENCE}`。", ""]
    return "\n".join(lines).encode()


def build(root, through):
    raw = (root / "stage85_scores.json").read_bytes()
    main.require(sha256(raw).hexdigest() == REFERENCE, "direct score digest")
    records = json.loads(raw)["records"]
    trials = tuple(t for t in main.TRIALS[:through] if t)
    rows = [r for t in trials for r in verify(root,t)[0]["rows"]]
    return render(rows, records, trials)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--through", type=int, choices=range(1,6), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = build(args.evidence,args.through)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out/f"TokCom_stage87_n{args.through}_direct.md"
    if not target.exists():
        with target.open("xb") as f:
            f.write(data)
    main.require(target.read_bytes()==data, "report mismatch")
    print("Verified direct comparison", target.name, sha256(data).hexdigest())
