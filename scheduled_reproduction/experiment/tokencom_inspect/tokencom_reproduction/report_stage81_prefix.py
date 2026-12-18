"""Render the audited, two-reception class comparison from public scores only."""
import argparse
from pathlib import Path
from verify_stage81_prefix import DEFAULT, NAMES, verify

TER, PSNR, LPIPS, CLIP = NAMES
LABELS = {TER: "残余 TER ↓", PSNR: "PSNR ↑", LPIPS: "LPIPS ↓", CLIP: "CLIP ↑"}
NAME = "TokCom_stage81_trials01"


def fmt(metric, value, signed=True):
    factor = 100 if metric == TER else 1
    precision = 3 if metric in (TER, PSNR) else 5
    sign = "+" if signed else ""
    return format(value * factor, f"{sign}.{precision}f")


def interval(metric, row):
    lo, hi = row["ci95"]
    return f"{fmt(metric, row['mean'])} [{fmt(metric, lo)}, {fmt(metric, hi)}]"


def describe(metric, row):
    lo, hi = row["ci95"]
    if lo <= 0 <= hi:
        return "区间包含零，方向尚不确定"
    return "区间全为正" if lo > 0 else "区间全为负"


def render(result):
    assert result["complete_cases"] == 120 and result["physical_receptions"] == 40
    groups = result["by_snr"]
    lines = [
        "# TokCom｜6 dB 与 8 dB 下，提供真实类别有多大帮助？",
        "",
        "本次新增接收序号 0 的 60 对结果，与此前接收序号 1 的 60 对合并。"
        "第 81 阶段已完成 **120 / 300 对（40%）**，剩余序号 2、3、4 共 180 对。"
        "两批沿用同一组 10 张 Imagenette 开发图、40 条已保存的信道接收记录和 3 个生成种子。",
        "",
        "## 真实类别对 CLIP 的影响",
        "",
        "先在同一接收、同一随机种子下计算「有类别 − 无类别」，再对每张图等权平均。"
        "数值为平均差，方括号内为按图配对重采样的 95% 区间。",
        "",
        "| 信噪比 | 本次序号 0 | 上次序号 1 | 两次合并 | 合并后提高的图数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        by_trial = g["class_sensitivity"]["by_trial"]
        total = g["supplied_minus_absent"][CLIP]
        row = [interval(CLIP, by_trial[t]["paired"][CLIP]) for t in ("0", "1")]
        lines.append(f"| {s} dB | {row[0]} | {row[1]} | {interval(CLIP, total)} | {total['better_images']}/10 |")
    lines.append("")
    for s, g in groups.items():
        variation = g["class_sensitivity"]
        total = g["supplied_minus_absent"][CLIP]
        count = int(variation["positive_every_trial"][CLIP])
        unanimous = int(variation["improved_at_every_trial_seed"][CLIP])
        lines.append(f"- **{s} dB** 的合并{describe(CLIP, total)}。"
                     f"按每次接收的三个种子均值判断，{count} 张图在两次接收中都提高，"
                     f"其中 {unanimous} 张图在全部六个组合中都提高。")
    diff = result["class_effect_8_minus_6"][CLIP]
    lines += [
        f"- 8 dB 的类别增益减去 6 dB 的类别增益为 **{interval(CLIP, diff)}**，{describe(CLIP, diff)}。"
        "该差值使用同一批图的配对结果，不能从两个单独区间是否重叠直接推断。",
        "",
        f"![逐图比较两次接收下的类别影响]({NAME}.svg)",
        "",
        "## 与直接解码比较",
        "",
        "直接解码沿用接收到的 token。另两条路径使用同一 CRC 掩码和 MaskGIT 进行恢复，"
        "无类别路径关闭类别条件（w=0），有类别路径使用真实类别（w=1）。"
        "表中 TER 为相对发送端 256 个原始 token 的错误率，单位为 %。PSNR 单位为 dB。",
        "",
        "| 信噪比 | 接收端处理 | 残余 TER ↓ | PSNR ↑ | LPIPS ↓ | CLIP ↑ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        for field, name in (("direct", "直接解码"), ("generated", "生成，无类别"), ("supplied_class", "生成，有类别")):
            data = " | ".join(fmt(m, g[field][m], False) for m in NAMES)
            lines.append(f"| {s} dB | {name} | {data} |")
    lines += [
        "",
        "下表按列标题的顺序相减，TER 差值为百分点。TER 和 LPIPS 降低表示改善，PSNR 和 CLIP 升高表示改善。"
        "类别有帮助与生成优于直接解码是两个不同的问题。",
        "",
        "| 信噪比 | 指标 | 无类别 − 直接 | 有类别 − 直接 | 有类别 − 无类别 |",
        "|---|---|---:|---:|---:|",
    ]
    for s, g in groups.items():
        for m in NAMES:
            data = " | ".join(interval(m, g[key][m]) for key in (
                "paired_generated_minus_direct", "supplied_minus_direct", "supplied_minus_absent"))
            lines.append(f"| {s} dB | {LABELS[m]} | {data} |")
    lines += [
        "",
        "## 逐个种子和逐次接收复核",
        "",
        "每格为相同的 10 张图上「有类别 − 无类别」的 CLIP 均值。接收间差值为序号 0 减序号 1。"
        "删去一张图的范围取十次留一计算的最小值与最大值，反映结果对单张图的敏感程度。",
        "",
        "| 信噪比 | 接收序号 | 20261124 | 20261125 | 20261126 |",
        "|---|---|---:|---:|---:|",
    ]
    for s, g in groups.items():
        for t in ("0", "1"):
            per_seed = g["class_sensitivity"]["by_trial"][t]["by_seed"]
            data = " | ".join(fmt(CLIP, per_seed[str(k)][CLIP]) for k in result["generation_seeds"])
            lines.append(f"| {s} dB | {t} | {data} |")
    lines.append("")
    for s, g in groups.items():
        sens = g["class_sensitivity"]
        low, high = [fmt(CLIP, sens[f"leave_one_image_{end}"][CLIP]) for end in ("low", "high")]
        delta = interval(CLIP, sens["trial0_minus_trial1"][CLIP])
        lines.append(f"- {s} dB 的接收间差值为 {delta}，合并后每次去掉一张图的均值范围为 {low} 至 {high}。")
    lines += [
        "",
        "## 提供类别后哪些 token 发生了改变？",
        "",
        "每个信噪比共 60 对输出，每对 256 个位置。相同掩码按生成种子重复计入分母。"
        "只有前两类变化会影响 TER，错换为另一个错误 token 也可能改变视觉效果。",
        "",
        "| 信噪比 | 错变对 | 对变错 | 换成另一错误值 | 总改动 | 占掩码位置 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        c = g["class_changes"]
        lines.append(f"| {s} dB | {c['fixed']} | {c['spoiled']} | {c['changed_both_wrong']} | "
                     f"{c['changed']} | {100 * g['changed_fraction_in_mask']:.2f}% |")
    lines += [
        "",
        "## 只换种子或切换类别，能把 token 错误率降到直接解码的水平吗？",
        "",
        "每个位置都有六个生成候选，来自两个类别条件和三个种子。假设知道发送端的正确 ID，"
        "并允许逐位置选出任一正确候选，六个候选都错的位置仍无法修复。"
        "下表按每档 20 次接收的 5,120 个位置各计一次，直接接收的 ID 不参加候选选择。",
        "",
        "| 信噪比 | 原有错误 | 掩码内原本正确 | 原本正确但六路全错 | 原本错误且六路全错 | 六路可达的最低 TER | 相对直接解码（百分点） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        v = g["candidate_coverage"]
        rate = 100 * v["generated_oracle_errors"] / v["positions"]
        lines.append(f"| {s} dB | {v['before']} | {v['masked_intact']} | {v['intact_lost_by_all']} | "
                     f"{v['original_still_wrong_in_all']} | {rate:.3f}% | {v['oracle_minus_direct_pp']:+.3f} |")
    if all(g["candidate_coverage"]["oracle_minus_direct_pp"] > 0 for g in groups.values()):
        lines += ["", "在这两档信噪比下，即使逐位置事后挑选最佳生成结果，错误率仍高于保留接收 ID。"
                  "后续值得检验接收端能否识别并保留可靠位置。"]
    lines += [
        "",
        "这是已生成六个候选的事后下界。它需要发送端真值，不能作为可部署方法，"
        "也无法推断增加其他种子、使用不同掩码或改变模型后的表现。",
        "",
        "每条路径实际的变化如下，单位为每次生成的平均 token 数。原有错误减去修复再加上新增错误等于最终错误，数值分别取整到小数点后两位。",
        "",
        "| 信噪比 | 类别 | 原有错误 | 修复 | 新增错误 | 最终错误 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        v = g["candidate_coverage"]
        for arm, label in (("absent", "无"), ("supplied", "有")):
            cells = " | ".join(f"{v[arm + '_' + key]/g['generated_rows']:.2f}" for key in ("repairs", "damage", "after"))
            lines.append(f"| {s} dB | {label} | {v['before'] / g['frames']:.2f} | {cells} |")
    lines += [
        "",
        "## 三个种子按多数或全票决定是否替换，能降低错误率吗？",
        "",
        "这里单独检验一项探索性接收规则。对每个 CRC 掩码位置，只比较同一类别条件下三个种子的 ID。"
        "多数决要求至少两个相同，全票要求三个都相同。达不到门槛就保留收到的 ID。"
        "投票只看候选 ID 是否相同，计分时才与发送端 token 真值比较。有类别组仍使用真实类别。"
        "由于可以保留接收值，上面六个生成候选的下界不适用于这两条规则。",
        "",
        "| 信噪比 | 类别 | 规则 | 接受位置 / 掩码位置 | 修复 | 新增错误 | TER | 相对直接解码（百分点，95% 区间） |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        for arm, label in (("absent", "无"), ("supplied", "有")):
            for rule, rule_label in (("majority", "多数"), ("unanimous", "全票")):
                r = g["seed_consensus"]["summaries"][arm + "_" + rule]
                lines.append(f"| {s} dB | {label} | {rule_label} | {r['accepted']} / {r['masked']} | "
                             f"{r['repaired']} | {r['spoiled']} | {100*r['residual_ter']:.3f}% | "
                             f"{interval(TER, r['minus_direct'])} |")
    lines += [
        "",
        "每条规则在每档只产生 20 次接收结果。接受位置包含候选恰好等于收到的 ID 的情况。"
        "此处复用三个种子的输出，未计入三次生成的推理成本。此表仅评估 token 错误率，不能据此判断投票后的图像质量。"
        "这是额外的接收端实验，不属于原论文方法的复现指标。",
    ]
    lines += [
        "",
        "## 实验范围和复核方法",
        "",
        f"- 无类别路径累计核验 {result['classes_dropped_steps']:,} 个生成步骤，未掩码位置改动为 0。"
        f"历史参考种子的 {result['matched_historical_ids']:,} 个 token 与既有记录逐一一致。"
        "另有两次替换占位类别的检查，均来自接收序号 1，不计入 120 对。",
        "- 使用 VQGAN 解码。PSNR 采用未裁剪输出，LPIPS 使用裁剪并归一化的图像，CLIP 使用裁剪图像。"
        "固定种子的历史结果仅用于一致性检查。",
        "- 区间来自 20,000 次配对 bootstrap（种子 7906），每次重抽 10 张图，整组保留接收、种子、信噪比与路径。"
        "有效图像样本量为 10。区间未做多重比较校正，接收与种子敏感性属于探索性分析。",
        "- 本轮复用已存信道输出，未新增独立信道样本、训练或留出集测试。真实类别及反馈的传输开销尚未纳入。"
        "结果仅描述当前开发集与配置，不能据此宣称已复现论文的端到端增益。",
        "",
        f"[下载 120 对明细]({NAME}_120_pairs.csv) · [查看矢量图]({NAME}.svg)",
        "",
        "在 GitHub 实验目录运行 `python verify_stage81_prefix.py` 可从公开记录复算。"
        "运行 `python report_stage81_prefix.py --out ../../../reports` 可重新生成本报告。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    raw = render(verify(args.evidence)).encode("utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / (NAME + ".md")
    target.write_bytes(raw)
    print("Regenerated", target.name)
