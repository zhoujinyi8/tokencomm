"""Analyze supplied-label TokCom mask contrasts in the frozen stage 87 plan.

The input is a sequence of stage87_t{trial}_paired.json documents. Input rows
must already be paired and verified against generation and score receipts.
This module validates the grid and token arithmetic before analysis. It has
no model dependency. The two output files are deterministic and immutable.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import random

PLAN = "a1e20579116eee01e3098843b195e9a3b0d9aa06e4834f6b9fd7c434f7848d3c"
TRIALS = (1, 2, 3, 4, 0)
SNRS = (6, 8)
SEEDS = (20261124, 20261125, 20261126)
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
ARMS = ("crc", "oracle")
DRAWS = 20000
BOOTSTRAP_SEED = 8406
PRIMARY = "lpips_normalized"
METRICS = (PRIMARY, "clip_clipped", "psnr_raw", "residual_ter", "ter_af",
           "masked", "repaired", "spoiled", "steps")
NAMES = ("LPIPS ↓", "CLIP ↑", "PSNR ↑ (dB)", "残余 TER ↓ (%)", "演示 TER_af (%)",
         "掩码位置数", "修正数", "误改数", "实际迭代步数")
HIGHER = ("clip_clipped", "psnr_raw")
LOWER = (PRIMARY, "residual_ter")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def integer(x, low, high):
    return type(x) is int and low <= x <= high


def mean(values):
    values = tuple(values)
    return math.fsum(values) / len(values)


def check_output(row, name):
    arm = row[name]
    key = row["key"]
    before = row["before"]
    for metric in ("after", "repaired", "spoiled", "masked"):
        require(integer(arm[metric], 0, 256), "count " + key)
    for metric in ("lpips_normalized", "clip_clipped", "psnr_raw", "ter_af"):
        value = arm[metric]
        require(type(value) in (int, float) and math.isfinite(value), "score " + key)
    after, masked, repaired, spoiled = (arm[k] for k in ("after", "masked", "repaired", "spoiled"))
    require(masked % 4 == 0 and integer(arm["steps"], 0, 32) and
            (masked == 0) == (arm["steps"] == 0), "packet mask or steps " + key)
    require(before - repaired + spoiled == after, "residual accounting " + key)
    # CRC may miss some erroneous IDs. These stay wrong outside the mask.
    hits = arm["ter_af"] * 256
    require(0 <= hits <= masked and int(hits) == hits, "TER_af numerator " + key)
    missed = after - masked + int(hits)
    require(0 <= missed <= before and missed <= 256-masked and
            0 <= repaired <= before-missed and 0 <= spoiled <= masked-before+missed,
            "mask transitions " + key)
    require(name == "crc" or missed == 0, "oracle misses an error " + key)
    require(arm.get("unmasked_errors", missed) == missed and arm.get("masked_correct", hits) == hits,
            "inconsistent masked hits " + key)
    if name == "crc":
        require(row.get("crc_missed", missed) == missed, "CRC misses " + key)
    for k in ("trial", "image_index", "snr_db", "seed", "before"):
        require(arm.get(k, row[k]) == row[k], "arm coordinate " + key)
    result = {k: arm[k] for k in METRICS if k != "residual_ter"}
    result.update(after=after, residual_ter=after/256, unmasked_errors=missed)
    return result


def normalize(documents):
    """Return normalized records in trial, image, SNR and generation seed order."""
    require(1 <= len(documents) <= 5, "trial count")
    rows = []
    for t, doc in zip(TRIALS, documents):
        require(doc["stage"] == 87 and type(doc["trial"]) is int and doc["trial"] == t, "trial order")
        size = len(doc["rows"])
        n, rem = divmod(size, len(SNRS)*len(SEEDS))
        allowed = (10, 20, 30, 40) if len(documents) == 1 else (40,)
        require(not rem and n in allowed, "incomplete or unbalanced trial")
        found, same_frame = {}, {}
        for row in doc["rows"]:
            i, db, seed = row["image_index"], row["snr_db"], row["seed"]
            require(integer(i, 0, n-1) and type(db) is int and db in SNRS and
                    type(seed) is int and seed in SEEDS and type(row["trial"]) is int and row["trial"] == t,
                    "paired coordinate")
            key = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "") + f"_seed{seed}_c1"
            require(key == row["key"] and (i, db, seed) not in found, "duplicate or incorrect key " + key)
            require(integer(row["before"], 0, 256), "direct error count " + key)
            label = LABELS[i % 10]
            for src in (row, row["crc"], row["oracle"]):
                require(src.get("class_mode", 1) == 1 and src.get("imagenet_id", label) == label and
                        src.get("provided_label", label) == label and src.get("supplied_label", label) == label,
                        "supplied class " + key)
            pair = {arm: check_output(row, arm) for arm in ARMS}
            fixed = (row["before"],) + tuple(pair[a][k] for a in ARMS for k in ("masked", "unmasked_errors"))
            require(same_frame.setdefault((i, db), fixed) == fixed, "frame changes between seeds " + key)
            found[i, db, seed] = dict(key=key, trial=t, is_followup=int(t != 0), snr_db=db,
                                      image_index=i, local_label=i % 10, imagenet_id=label,
                                      seed=seed, before=row["before"], direct_residual_ter=row["before"]/256,
                                      **pair)
        rows.extend(found[k] for k in product(range(n), SNRS, SEEDS))
    return rows


def percentile(sorted_values, p):
    rank = (len(sorted_values) - 1) * p
    lo, hi = math.floor(rank), math.ceil(rank)
    return sorted_values[lo] + (rank-lo) * (sorted_values[hi]-sorted_values[lo])


def resamples(n):
    """Row-major stratified draws. One common index vector per replicate."""
    require(n in (20, 30, 40), "at least two images per class for intervals")
    rng = random.Random(BOOTSTRAP_SEED)
    ranks = n // 10
    for _ in range(DRAWS):
        yield tuple(10*rng.randrange(ranks) + j % 10 for j in range(n))


def intervals(columns, n):
    if n == 10:
        return {key: None for key in columns}
    samples = {key: [] for key in columns}
    for indices in resamples(n):
        for key, values in columns.items():
            samples[key].append(math.fsum(values[i] for i in indices) / n)
    bounds = {}
    for key, values in samples.items():
        values.sort()
        bounds[key] = [percentile(values, p) for p in (0.025, 0.975)]
    return bounds


def aggregate(rows, n, infer):
    """All input blocks are balanced. Preserve images as independent units."""
    data = {}
    columns = {}
    for db in SNRS:
        subset = [r for r in rows if r["snr_db"] == db]
        groups = [[] for _ in range(n)]
        for r in subset:
            groups[r["image_index"]].append(r)
        require(len({len(group) for group in groups}) == 1 and len(groups[0]) >= 3, "image balance")
        effects = {}
        for metric in METRICS:
            diff = [mean(r["oracle"][metric]-r["crc"][metric] for r in group) for group in groups]
            columns[db, metric] = diff
            lower, higher = sum(x < 0 for x in diff), sum(x > 0 for x in diff)
            effects[metric] = dict(mean=mean(diff), lower_images=lower, higher_images=higher,
                                   tied_images=n-lower-higher, ci95=None,
                                   improved_images=lower if metric in LOWER else higher if metric in HIGHER else None)
        means = {a: {k: mean(mean(r[a][k] for r in g) for g in groups) for k in METRICS} for a in ARMS}
        data[str(db)] = dict(pairs=len(subset), frames=len(subset)//3, effects=effects, means=means,
                             direct_residual_ter=mean(r["direct_residual_ter"] for r in subset))
    if infer:
        for (db, metric), ci in intervals(columns, n).items():
            data[str(db)]["effects"][metric]["ci95"] = ci
    return data


def summarize(rows):
    n = len({r["image_index"] for r in rows})
    main = [r for r in rows if r["is_followup"]]
    reference = [r for r in rows if not r["is_followup"]]
    trials = sorted({r["trial"] for r in main})
    estimates = aggregate(main, n, True)
    desc = aggregate(reference, n, False) if reference else None
    # A complete grid gives each trial and each seed equal weight.
    sensitivity = {}
    for field, values in (("trial", trials), ("seed", SEEDS)):
        sensitivity[field] = {
            str(value): {str(db): mean(r["oracle"][PRIMARY]-r["crc"][PRIMARY]
                                       for r in main if r[field] == value and r["snr_db"] == db)
                         for db in SNRS} for value in values}
    return dict(images=n, main_trials=trials, main_pairs=len(main), reference_pairs=len(reference),
                by_snr=estimates, reference=desc, sensitivity=sensitivity)


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def load_inputs(directory, through):
    folder = Path(directory)
    require(integer(through, 1, 5), "through must be 1..5")
    require(sha256((folder/"stage87_analysis_plan.json").read_bytes()).hexdigest() == PLAN,
            "analysis plan differs from frozen hash")
    documents, hashes = [], {}
    for t in TRIALS[:through]:
        path = folder / f"stage87_t{t}_paired.json"
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        documents.append(json.loads(raw, object_pairs_hook=unique_object))
    rows = normalize(documents)
    summary = summarize(rows)
    summary["inputs_sha256"] = hashes
    return rows, summary


def analyze(directory, through):
    return load_inputs(directory, through)[1]

def table(rows):
    flat = []
    for row in rows:
        fields = {k: value for k, value in row.items() if k not in ARMS}
        for arm in ARMS:
            for k, value in row[arm].items():
                fields[f"{arm}_{k}"] = value
        for k in ("after", "unmasked_errors") + METRICS:
            fields[f"oracle_minus_crc_{k}"] = row["oracle"][k] - row["crc"][k]
        flat.append(fields)
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(flat[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flat)
    return buf.getvalue().encode("utf-8-sig")


def cells(data, metric):
    # Report probabilities in percent and their differences in percentage points.
    scale = 100 if metric in ("residual_ter", "ter_af") else 1
    places = 5 if metric in (PRIMARY, "clip_clipped") else 3
    values = [f"{data['means'][a][metric]*scale:.{places}f}" for a in ARMS]
    effect = data["effects"][metric]
    diff = f"{effect['mean']*scale:+.{places}f}"
    if effect["ci95"] is not None:
        diff += " [" + ", ".join(f"{v*scale:+.{places}f}" for v in effect["ci95"]) + "]"
    return " | ".join(values + [diff])


def report(summary, csv_name):
    n = summary["images"]
    draws = len(summary["main_trials"])
    pairs = summary["main_pairs"]
    status = "首轮平衡子集" if n < 40 else "追加试次完整" if draws == 4 else "中期结果"
    ci = "配对差 [95% 区间]" if n > 10 else "配对差"
    lines = [
        f"# TokCom 阶段 87 · 6 dB 与 8 dB 错包定位对照 · {status}", "",
        f"当前纳入 {n} 张 Imagenette 开发图，10 类各 {n//10} 张。"
        f"下表使用 {draws}/4 次追加接收中的 {pairs//3} 帧、{pairs:,} 组配对。"
        "每帧使用 3 个模型种子，两个方案共用同一图像、接收帧、真实类别、种子与生成配置。"
        "这些重复测量共享图像，独立图像数不随种子或接收次数增加。", "",
        "接收端依据 CRC 标记整包。离线组用发送端参考找出含错误令牌的包，再重建这些包。"
        "真值掩码不属于接收端可直接获得的信息。所有差值均为**离线真值掩码减去 CRC 掩码**。", "",
        "## 主指标 · LPIPS（AlexNet，归一化输入）", "",
        "差值为负表示离线组与原图的感知距离更小。改善图数按每张图在所有已纳入追加试次、"
        "三个种子上的平均差值判定。", "",
        f"| 信噪比 | CRC | 离线真值 | {ci} | 改善图数 | 持平 | 变差 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for db, data in summary["by_snr"].items():
        effect = data["effects"][PRIMARY]
        lines.append(f"| {db} dB | {cells(data, PRIMARY)} | {effect['improved_images']}/{n} | "
                     f"{effect['tied_images']} | {effect['higher_images']} |")
    lines += ["", "## 语义相似度、令牌错误和迭代次数", "",
              "残余 TER 是全部 256 个位置中输出与发送端不同的比例，包含 CRC 漏检。"
              "演示 TER_af 是掩码内预测正确的位置数除以 256，受掩码大小影响。"
              "两项比率以百分数列示，差值及区间单位为百分点。"
              "位置、修正、误改和步数均按每份生成取平均。", "",
              f"| 信噪比 | 指标 | CRC | 离线真值 | {ci} | 改善图数 |",
              "|---|---|---:|---:|---:|---:|"]
    for db, data in summary["by_snr"].items():
        for metric, name in zip(METRICS[1:], NAMES[1:]):
            count = data["effects"][metric]["improved_images"]
            display = f"{count}/{n}" if count is not None else "—"
            lines.append(f"| {db} dB | {name} | {cells(data, metric)} | {display} |")
    direct = "、".join(f"{db} dB 为 {data['direct_residual_ter']:.3%}" for db, data in summary["by_snr"].items())
    lines += ["", f"同一批接收帧在恢复前的 TER 分别为 {direct}。"
              "未标出优劣方向的指标只描述处理过程。CLIP 为余弦相似度。", "",
              "## 分试次与分模型种子的 LPIPS 差值", "",
              "每个试次一行时平均所有种子，每个种子一行时平均所有已纳入追加试次。", "",
              "| 分组 | 编号 | 6 dB | 8 dB |", "|---|---:|---:|---:|"]
    for field, name in (("trial", "追加接收"), ("seed", "模型种子")):
        for value, by_snr in summary["sensitivity"][field].items():
            lines.append(f"| {name} | {value} | {by_snr['6']:+.5f} | {by_snr['8']:+.5f} |")
    ref = summary["reference"]
    if ref is not None:
        lines += ["", "## 首次接收（试次 0）单独参考", "",
                  f"首次接收共 {summary['reference_pairs']//3} 帧、{summary['reference_pairs']} 组配对。"
                  "这些记录只作描述，不参与前表的点估计、区间和改善图数。", "",
                  "| 信噪比 | 指标 | CRC | 离线真值 | 配对差 |", "|---|---|---:|---:|---:|"]
        for db, data in ref.items():
            for metric, name in zip(METRICS, NAMES):
                lines.append(f"| {db} dB | {name} | {cells(data, metric)} |")
    lines += ["", "## 统计口径与复核", "",
              "按图像配对，先在图内等权平均三个种子与各追加试次，再对图像等权平均。"
              "首次接收只作参考。"
              + ("当前为探索性子集，不能代表完整 40 图结果。" if n < 40 else "")]
    if n == 10:
        lines.append("每类只有一张图，类内重采样无法估计变异，因此不报告区间。")
    else:
        lines.append(f"固定十类，每类对 {n//10} 张图有放回抽样 20,000 次。"
                     "按行依次为十类各抽一张图，随机数种子 8406。两档信噪比和全部指标共用每次抽到的图像。"
                     "区间采用差值分布的 2.5% 与 97.5% 线性插值分位数，未校正多重比较或中期查看。")
    lines += ["", "每帧沿用一次接收的 1,664 个前向符号。类别信息、包头、反馈和真值位置的传输成本均未计入。"
              "结果用于固定开发样本上的离线诊断。", "",
              f"[配对明细 CSV]({csv_name}) 的 TER 字段保留原始比例。"
              "is_followup 为 1 表示追加接收，为 0 表示首次接收。", "",
              f"- 分析计划 SHA-256 `{PLAN}`"]
    for name, digest in summary["inputs_sha256"].items():
        lines.append(f"- {name} SHA-256 `{digest}`")
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_outputs(out, through, rows, summary):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    stem = f"TokCom_stage87_n{through}_"
    md, csv_path = out / (stem+"results.md"), out / (stem+"pairs.csv")
    files = {md: report(summary, csv_path.name), csv_path: table(rows)}
    for path, raw in files.items():
        require(not path.exists() or path.read_bytes() == raw, "refusing to replace " + str(path))
    for path, raw in files.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        require(path.read_bytes() == raw, "readback failed " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--through", required=True, type=int, choices=range(1, 6),
                        help="Count of trials in order 1, 2, 3, 4, 0.")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows, summary = load_inputs(args.evidence, args.through)
    write_outputs(args.out, args.through, rows, summary)
    print("Verified stage87 analysis:", summary["images"], "images,", summary["main_pairs"],
          "follow-up pairs,", summary["reference_pairs"], "reference pairs.")
    for db, data in summary["by_snr"].items():
        delta = data["effects"][PRIMARY]
        print(db, "dB LPIPS", delta["mean"], "CI", delta["ci95"], "improved", delta["improved_images"])


if __name__ == "__main__":
    main()
