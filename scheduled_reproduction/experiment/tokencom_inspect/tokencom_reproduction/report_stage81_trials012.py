"""Rebuild the stage 81 multi-reception report from public evidence only."""
import argparse
from pathlib import Path

import numpy as np

import verify_stage81_prefix as prefix
from verify_multiseed import NAMES, SEEDS, SNRS, check, compare, paired

TRIAL_COUNTS = (3, 4, 5)
PRIOR = "stage81_trials01_summary.json"
PRIOR_SHA256 = "292b05ed04d0604f9b996231f8cef8116a37a131cf6fd87bca566ca901d31580"
TER, PSNR, LPIPS, CLIP = NAMES
LABELS = {TER: "TER ↓", PSNR: "PSNR ↑", LPIPS: "LPIPS ↓", CLIP: "CLIP ↑"}


def image_effects(rows):
    """Rows for each metric preserve the same ten image indices."""
    values = np.array([rows[m]["by_image"] for m in NAMES], dtype=float).T
    check(values.shape == (10, 4) and np.isfinite(values).all(), "invalid image effects")
    return values


def filename(n):
    check(n in TRIAL_COUNTS, "expected 3, 4 or 5 receptions")
    return "TokCom_stage81_trials" + "".join(map(str, range(n)))


def check_panels(prior, current, n):
    check(n in TRIAL_COUNTS, "unexpected block count")
    for result, count in ((prior, 2), (current, n)):
        check(result["stage"] == 81 and result["images"] == 10 and result["generation_seeds"] == SEEDS
              and result["trials"] == list(range(count)) and result["physical_receptions"] == 20 * count
              and result["generations"] == result["complete_cases"] == 60 * count
              and result["pending_cases"] == 300 - 60 * count, "incomplete trial panel")
        check(set(result["by_snr"]) == {"6", "8"} and all(
            g["frames"] == 10 * count and g["generated_rows"] == 30 * count
            for g in result["by_snr"].values()), "unbalanced SNR")
    pins = prior["block_sha256"]
    check(len(pins) == 6 and len(current["block_sha256"]) == 3 * n
          and all(current["block_sha256"].get(k) == h for k, h in pins.items())
          and current["parent_public_sha256"] == prior["parent_public_sha256"], "prior evidence changed")


def check_pool(previous, new, pooled, n):
    # The first two receptions contribute 2/n to the overall estimate for each image.
    expected = (2 * previous + (n - 2) * new) / n
    check(np.allclose(expected, pooled, rtol=0, atol=1e-12), "trial weighting")


def additional_effects(old, group, n):
    by_trial = group["class_sensitivity"]["by_trial"]
    for t in ("0", "1"):
        compare(old["class_sensitivity"]["by_trial"][t], by_trial[t])
    previous = image_effects(old["supplied_minus_absent"])
    new = np.mean([image_effects(by_trial[str(t)]["paired"]) for t in range(2, n)], axis=0)
    check_pool(previous, new, image_effects(group["supplied_minus_absent"]), n)
    return new, new - previous


def contrasts(prior, current, n):
    """Compute differences of paired image means, never differences of CI endpoints."""
    check_panels(prior, current, n)
    draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
    new, estimates, change = {}, {}, {}
    for s in ("6", "8"):
        new[s], diff = additional_effects(prior["by_snr"][s], current["by_snr"][s], n)
        estimates[s] = paired(new[s], draws)
        change[s] = paired(diff, draws)
    interaction = paired(new["8"] - new["6"], draws)
    check_pool(image_effects(prior["class_effect_8_minus_6"]), image_effects(interaction),
               image_effects(current["class_effect_8_minus_6"]), n)
    return estimates, change, interaction


def fmt(metric, value, signed=True):
    factor = 100 if metric == TER else 1
    precision = 3 if metric in (TER, PSNR) else 5
    sign = "+" if signed else ""
    return format(value * factor, f"{sign}.{precision}f")


def interval(metric, row):
    lo, hi = row["ci95"]
    return f"{fmt(metric, row['mean'])} [{fmt(metric, lo)}, {fmt(metric, hi)}]"


def direction(row):
    lo, hi = row["ci95"]
    if lo > 0:
        return "区间全为正"
    if hi < 0:
        return "区间全为负"
    return "区间包含零，方向仍不确定"


def finding(row):
    lo, hi = row["ci95"]
    if lo > 0:
        return "提供类别后 CLIP 提高"
    if hi < 0:
        return "提供类别后 CLIP 降低"
    return "类别对 CLIP 的影响方向尚不确定"


def render(prior, current, n):
    estimates, change, interaction = contrasts(prior, current, n)
    groups = current["by_snr"]
    name = filename(n)
    new_ids = "、".join(map(str, range(2, n)))
    progress = f"第 81 阶段已核验 **{n * 60} / 300 对（{n * 20}%）**。"
    progress += f"新增接收序号 {new_ids} 的 {60 * (n - 2)} 对，序号 0、1 的 120 对各计一次。"
    if n < 5:
        progress += f"余下序号 {'、'.join(map(str, range(n, 5)))} 未纳入本报告。"
    else:
        progress += "本阶段计划的五次接收均已覆盖。"
    lines = [
        f"# TokCom｜{n} 次接收后，真实类别对图像恢复的影响",
        "",
        progress,
        "",
        "按全部接收合并的 95% 区间判断，"
        + "。".join(f"**{s} dB** 下，{finding(groups[s]['supplied_minus_absent'][CLIP])}" for s in ("6", "8"))
        + "。",
        "",
        f"## 新增 {60 * (n - 2)} 对与之前 120 对比较",
        "",
        "类别效应为 **提供真实类别 − 不提供类别**。每对使用同一条接收记录、同一 CRC 掩码和同一生成种子。"
        "下表比较 CLIP，正值表示提供类别后与原图的语义相似度更高。方括号为按图像配对的 95% 区间。",
        "",
        f"| 信噪比 | 序号 0、1 合并 | 新增序号 {new_ids} | 全部 {n} 次合并 |",
        "|---|---:|---:|---:|",
    ]
    for s in ("6", "8"):
        old = prior["by_snr"][s]["supplied_minus_absent"][CLIP]
        total = groups[s]["supplied_minus_absent"][CLIP]
        lines.append(f"| {s} dB | {interval(CLIP, old)} | {interval(CLIP, estimates[s][CLIP])} | "
                     f"{interval(CLIP, total)} |")
    lines += [
        "",
        "先在每张图上计算新增接收的平均类别效应，减去序号 0、1 的平均类别效应，再对 10 张图取均值。",
        "",
    ]
    for s in ("6", "8"):
        sensitivity = groups[s]["class_sensitivity"]
        total = groups[s]["supplied_minus_absent"][CLIP]
        consistent = int(sensitivity["positive_every_trial"][CLIP])
        delta = change[s][CLIP]
        lines.append(f"- **{s} dB** 的变化为 {interval(CLIP, delta)}，{direction(delta)}。"
                     f"在新增接收中，{estimates[s][CLIP]['better_images']}/10 张图的平均 CLIP 因提供类别而提高。"
                     f"全部接收合并后，{total['better_images']}/10 张图提高，其中 {consistent} 张每次均提高。")
    combined = current["class_effect_8_minus_6"][CLIP]
    lines += [
        "",
        "**两档信噪比的差异**按同一张图的 8 dB 类别效应减去 6 dB 类别效应计算。"
        f"新增接收的差异为 {interval(CLIP, interaction[CLIP])}，全部接收合并为 **{interval(CLIP, combined)}**，"
        f"合并{direction(combined)}。负值表示 6 dB 的类别效应更大。",
        "",
        f"![逐图比较各次接收的 CLIP 类别效应]({name}.svg)",
        "",
        "## 新增接收的三个种子",
        "",
        "每一行比较同一批 10 张图。三个种子列分别给出对应的平均 CLIP 类别效应，末列为三种子平均值及其区间。",
        "",
        "| 信噪比 | 接收序号 | " + " | ".join(map(str, SEEDS)) + " | 三种子合并 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in ("6", "8"):
        for t in range(2, n):
            trial = groups[s]["class_sensitivity"]["by_trial"][str(t)]
            data = " | ".join(fmt(CLIP, trial["by_seed"][str(z)][CLIP]) for z in SEEDS)
            lines.append(f"| {s} dB | {t} | {data} | {interval(CLIP, trial['paired'][CLIP])} |")
    lines += [
        "",
        "## 全部接收合并后与直接解码比较",
        "",
        "直接解码保留接收端的 token。两条生成路径均用 MaskGIT 恢复掩码内的位置，无类别组关闭类别条件，"
        f"有类别组使用真实类别。每档有 {10 * n} 条直接解码记录和 {30 * n} 对生成结果。"
        "比较生成是否优于直接解码时，请看最后两列。",
        "",
        "TER 按全部 256 个位置与发送端 ID 核对，均值用 %，差值用百分点。PSNR 用 dB。"
        "箭头表示改善方向。三项均值从左到右依次为直接解码、无类别生成和有类别生成。",
        "",
        "| 信噪比 | 指标 | 直接 / 无类别 / 有类别 | 无类别 − 直接 | 有类别 − 直接 |",
        "|---|---|---:|---:|---:|",
    ]
    for s in ("6", "8"):
        group = groups[s]
        for m in NAMES:
            means = " / ".join(fmt(m, group[k][m], False) for k in ("direct", "generated", "supplied_class"))
            absent = interval(m, group["paired_generated_minus_direct"][m])
            supplied = interval(m, group["supplied_minus_direct"][m])
            lines.append(f"| {s} dB | {LABELS[m]} | {means} | {absent} | {supplied} |")
    lines += [
        "",
        "## 复核范围",
        "",
        f"- 10 张 Imagenette 开发图各有 2 档信噪比、{n} 次接收和 3 个固定生成种子。"
        f"每张图内先平均种子及对应接收，再对图像等权平均。{60 * n} 对结果共享 {20 * n} 条已保存的接收记录。",
        "- 以 10 张图为重采样单位，配对抽样 20,000 次（种子 7906），保留图内所有接收、种子、"
        "信噪比及恢复路径。区间取第 2.5 和 97.5 百分位，未校正多重比较。相同接收序号不保证两档噪声相同。",
        f"- 对照既有 120 对摘要和各批文件哈希，复核了历史参考种子的 {current['matched_historical_ids']:,} 个 token。"
        "本报告只比较主实验，未计入其他接收策略的输出。",
        "- 本次沿用同一批图和历史信道数据，未验证独立图像集。真实类别和反馈的传输开销尚未计入，"
        "这些结果不能直接说明论文端到端性能已经复现。",
        "",
        f"[{n * 60} 对实验明细]({name}_{n * 60}_pairs.csv) · [查看矢量图]({name}.svg)",
        "",
        f"在 GitHub 实验目录执行 `python report_stage81_trials012.py --trials {n} --evidence ../../../evidence "
        "--out ../../../reports` 可复核两个摘要并重建报告。",
    ]
    return "\n".join(lines) + "\n"


def generate(folder, destination, n=3):
    name = filename(n)
    check(prefix.digest(folder / PRIOR) == PRIOR_SHA256, "published 120-pair summary changed")
    prior = prefix.verify(folder, 2)
    current = prefix.verify(folder, n)
    data = render(prior, current, n).encode("utf-8")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / (name + ".md")
    target.write_bytes(data)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3, choices=TRIAL_COUNTS)
    parser.add_argument("--evidence", type=Path, default=prefix.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print("Regenerated", generate(args.evidence, args.out, args.trials).name)
