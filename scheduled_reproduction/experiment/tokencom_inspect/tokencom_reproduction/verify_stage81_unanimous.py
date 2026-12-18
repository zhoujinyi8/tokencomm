"""Verify the exploratory unanimous vote and regenerate its report without models."""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np

import verify_stage81_prefix as prefix
from verify_multiseed import NAMES, SEEDS, SNRS, check, compare, paired, values
from verify_stage81_cmi import PLAN, PUBLIC, TOL, digest, load

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "score_stage81_unanimous.py"
NAME = "TokCom_stage81_unanimous.md"
ARMS = ("absent", "supplied")
TRIALS = (0, 1)
TER, PSNR, LPIPS, CLIP = NAMES
LABELS = {TER: "残余 TER ↓", PSNR: "PSNR ↑", LPIPS: "LPIPS ↓", CLIP: "CLIP ↑"}
VOTE_KEYS = ("snr_db", "image_index", "trial", "arm", "rule",
             "masked", "before", "accepted", "repaired", "spoiled", "after")
HASH_KEYS = ("ids_sha256", "pixel_sha256", "source_sha256", "cache_sha256")


def coordinate(row):
    return row["snr_db"], row["image_index"], row["trial"], row["arm"]


def record_hash(obj):
    # Match the exact UTF-8 representation in score_stage79.save, including field order.
    return sha256(json.dumps(obj, indent=2, allow_nan=False).encode()).hexdigest()


def cache_hash(row, runner_sha):
    config = dict(rule="unanimous", trials=list(TRIALS), plan_sha256=PLAN,
                  score_lock_sha256=prefix.SCORE_LOCK, runner_sha256=runner_sha)
    receipt = dict(lock_sha256=record_hash(config), image_index=row["image_index"],
                   source_sha256=row["source_sha256"], ids_sha256=row["ids_sha256"],
                   psnr_raw=row[PSNR], lpips_normalized=row[LPIPS], clip_clipped=row[CLIP],
                   pixel_sha256=row["pixel_sha256"])
    return record_hash(receipt)


def validate_scores(document, votes, image_hashes, runner_sha):
    check(document["rule"] == "unanimous" and document["trials"] == list(TRIALS), "unanimous scope")
    check(document["plan_sha256"] == PLAN and document["score_lock_sha256"] == prefix.SCORE_LOCK
          and document["runner_sha256"] == runner_sha, "plan, scoring lock or runner changed")
    grid = set(product(SNRS, range(10), TRIALS, ARMS))
    expected = {coordinate(row): row for row in votes}
    check(set(expected) == grid and len(votes) == len(document["rows"]) == 80, "vote coverage")
    records, outputs, pixel_scores = {}, {}, {}
    for row in document["rows"]:
        key = coordinate(row)
        check(key in grid and key not in records, f"missing or duplicate score {key}")
        check(all(row[name] == expected[key][name] for name in VOTE_KEYS)
              and all(type(row[k]) is int for k in VOTE_KEYS if k not in ("snr_db", "arm", "rule")),
              f"vote mismatch {key}")
        for name in HASH_KEYS:
            check(isinstance(row[name], str) and re.fullmatch("[0-9a-f]{64}", row[name]), f"{name} {key}")
        check(row["source_sha256"] == image_hashes[key[1]], f"source {key}")
        check(all(type(row[k]) in (float, int) and math.isfinite(row[k]) for k in NAMES[1:])
              and row[LPIPS] >= 0 and abs(row[CLIP]) <= 1.00001, f"invalid score {key}")
        check(row["cache_sha256"] == cache_hash(row, runner_sha), f"score receipt {key}")
        check(outputs.setdefault(row["ids_sha256"], row["pixel_sha256"]) == row["pixel_sha256"],
              f"different output pixels for identical IDs {key}")
        old = pixel_scores.setdefault((row["source_sha256"], row["pixel_sha256"]), row)
        check(all(abs(row[k]-old[k]) <= tol for k, tol in TOL.items()), f"same pixels, different scores {key}")
        records[key] = row
    check(set(records) == grid, "incomplete unanimous scores")
    return records


def paired_stats(vote, direct, original, draws):
    """Axes are image, reception and metric, plus seed for the original generation."""
    check(vote.shape == direct.shape == (10, 2, 4) and original.shape == (10, 2, 3, 4),
          "expected ten images, two receptions, three original seeds")
    check(all(np.isfinite(x).all() for x in (vote, direct, original)), "nonfinite panel")
    generated = original.mean(axis=2)
    result = {}
    for name, data in (("unanimous", vote), ("minus_direct", vote - direct),
                       ("minus_original", vote - generated)):
        result[name] = paired(data.mean(axis=1), draws)
    return result


def summarize(result, scores, supplied, absent):
    draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
    groups = {}
    for s, arm in product(SNRS, ARMS):
        records = supplied if arm == "supplied" else absent
        rows, base, original = [], [], []
        for image, trial in product(range(10), TRIALS):
            row = scores[s, image, trial, arm]
            direct = supplied[s, image, trial, SEEDS[0]]
            check(row["before"] == direct["before"] and row["masked"] == direct["masked"], "unmatched reception")
            if row["accepted"] == 0:
                check(all(abs(row[k]-direct["direct"][k]) <= eps for k, eps in TOL.items()),
                      "no accepted IDs but image differs from direct")
            rows.append([row["after"]/256] + [row[m] for m in NAMES[1:]])
            base.append(values(direct, "direct"))
            original.append([values(records[s, image, trial, seed], "generated") for seed in SEEDS])
        vote = np.array(rows).reshape(10, 2, 4)
        direct = np.array(base).reshape(10, 2, 4)
        original = np.array(original).reshape(10, 2, 3, 4)
        group = paired_stats(vote, direct, original, draws)
        control = result["by_snr"][str(s)]
        counts = control["seed_consensus"]["summaries"][arm + "_unanimous"]
        compare(group["minus_direct"][TER], counts["minus_direct"])
        check(abs(group["unanimous"][TER]["mean"]-counts["residual_ter"]) < 1e-12, "TER recount")
        generated = control["generated" if arm == "absent" else "supplied_class"]
        for metric in NAMES:
            v = group["unanimous"][metric]["mean"]
            check(abs(v-control["direct"][metric]-group["minus_direct"][metric]["mean"]) < 1e-10 and
                  abs(v-generated[metric]-group["minus_original"][metric]["mean"]) < 1e-10, "baseline drift")
        group["counts"] = counts
        groups[s, arm] = group
    return groups


def analyze(folder):
    result = prefix.verify(folder)
    check(result["complete_cases"] == 120 and result["physical_receptions"] == 40, "two-trial prefix")
    votes = [r for s in SNRS for r in result["by_snr"][str(s)]["seed_consensus"]["rows"]
             if r["rule"] == "unanimous"]
    plan = load(folder / "stage81_plan.json", PLAN)
    image_hashes = {}
    for c in plan["cases"]:
        check(image_hashes.setdefault(c["image_index"], c["image_sha256"]) == c["image_sha256"],
              "source differs across trials")
    check(set(image_hashes) == set(range(10)), "source images")
    doc = load(folder / "stage81_unanimous_scores.json")
    scores = validate_scores(doc, votes, image_hashes, digest(RUNNER))
    supplied = prefix.validate(load(folder / "stage80_public_rows.json", PUBLIC), 80)
    absent = {}
    for trial in TRIALS:
        name = f"stage81_trial{trial}_public_rows.json"
        block = load(folder / name, result["block_sha256"][name])
        absent.update(prefix.validate(block, 81, [trial]))
    return summarize(result, scores, supplied, absent)


def interval(metric, result, signed):
    factor = 100 if metric == TER else 1
    precision = 3 if metric in (TER, PSNR) else 5
    def fmt(v):
        return format(factor * v, ("+" if signed else "") + f".{precision}f")
    lo, hi = result["ci95"]
    return f"{fmt(result['mean'])} [{fmt(lo)}, {fmt(hi)}]"


def render(groups):
    lines = [
        "# TokCom｜三个生成种子全票同意时，重建质量如何变化？",
        "",
        "**探索性分析。** 本轮先查看了残余 TER，再选出全票规则做图像评估。"
        "两种投票规则中，只有全票结果经过 VQGAN 解码和图像评分。多数票只做了 token 计数。",
        "",
        "接收端只在 CRC 标记的位置比较三个生成种子。三个 ID 完全一致时采用该值，"
        "其余位置保留原接收 ID。采用的值也可能与接收 ID 相同。"
        "无类别条件关闭类别输入，有类别条件使用真实类别。两个条件分别投票。",
        "",
        "10 张开发图在两个信噪比下各取两次接收，共 40 份接收输入。"
        "每个条件各得到 40 张全票重建图。每档、每个条件的表格汇总同一批图的 20 次接收。",
        "",
        "## 全票采用了多少位置？",
        "",
        "| 信噪比 | 类别条件 | CRC 标记 | 全票采用 | 由错变对 | 由对变错 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    names = {"absent": "无类别", "supplied": "有类别"}
    for s, arm in product(SNRS, ARMS):
        counts = groups[s, arm]["counts"]
        lines.append(f"| {s} dB | {names[arm]} | {counts['masked']} | {counts['accepted']} | "
                     f"{counts['repaired']} | {counts['spoiled']} |")
    lines += [
        "", "## 全票与两个基准的配对比较", "",
        "直接解码使用未改动的接收 ID。原生成基准为同一接收、同一类别条件下三个种子的指标均值。"
        "先计算每次接收的差值，再对每张图的两次接收取均值，最后对十张图等权平均。",
        "",
        "方括号内为按图像重采样的 95% 区间。TER 均值用 %，差值用百分点。PSNR 用 dB。"
        "向下箭头表示数值越小越好，向上箭头表示越大越好。",
    ]
    for s in SNRS:
        lines += ["", f"### {s} dB", "",
                  "| 类别条件 | 指标 | 全票均值 | 全票 − 直接 | 全票 − 原生成三种子均值 |",
                  "|---|---|---:|---:|---:|"]
        for arm, metric in product(ARMS, NAMES):
            group = groups[s, arm]
            fields = [interval(metric, group[k][metric], k != "unanimous")
                      for k in ("unanimous", "minus_direct", "minus_original")]
            lines.append(f"| {names[arm]} | {LABELS[metric]} | " + " | ".join(fields) + " |")
    lines += [
        "", "## 复核范围与局限", "",
        "- 用同一组 20,000 次配对 bootstrap 抽样计算百分位区间，随机种子为 7906。"
        "每次整组抽取十张图，保留图内全部接收、种子和条件。独立重采样单位只有十张图。",
        "- 选规则和评估使用了同一批开发图。区间没有校正事后选择和多重比较，"
        "只能用于描述当前样本，不能据此确认其他数据集或未见接收上的增益。",
        "- 全票需要对应的三次生成。计算成本和真实类别的传输开销均未纳入本次比较。",
        "- 公开记录支持核对逐位置投票计数、源图哈希、评分脚本身份、缓存记录摘要和配对统计。"
        "公开材料未提供原始 ID、像素和私有缓存，无法仅凭摘要重新计算图像分数。",
        "", "在实验目录执行 `python verify_stage81_unanimous.py --out .` 可用公开证据重新生成本报告。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=prefix.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    data = render(analyze(args.evidence)).encode("utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / NAME).write_bytes(data)
    print("Verified and regenerated", NAME)
