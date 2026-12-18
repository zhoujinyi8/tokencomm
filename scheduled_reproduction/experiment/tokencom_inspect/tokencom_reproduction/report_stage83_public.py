"""Rebuild the matched factorial report and its ten-image sensitivity checks."""
import argparse
from itertools import product
from math import fsum, isfinite
from pathlib import Path

from verify_multiseed import NAMES, check
from verify_stage83_public import D, C0, C1, O0, O1, DEFAULT, verify

CLIP = NAMES[-1]
ARMS = {D: "直接解码", C0: "CRC，无类别", C1: "CRC，有类别",
        O0: "真值整包，无类别", O1: "真值整包，有类别"}
EFFECTS = {
    "crc_cmi": "CRC 下加类别",
    "oracle_cmi": "真值整包下加类别",
    "mask_without": "无类别时换掩码",
    "mask_with": "有类别时换掩码",
    "interaction": "类别与掩码的交互",
    "crc_supplied_vs_direct": "CRC 有类别 − 直接",
    "oracle_supplied_vs_direct": "真值整包有类别 − 直接",
}


def sensitivity(delta):
    """Exhaustive two-sided sign flips of image means, with ties included."""
    check(len(delta) == 10 and all(map(isfinite, delta)), "ten finite image differences")
    total = fsum(delta)
    magnitudes = (abs(fsum(s * v for s, v in zip(signs, delta)))
                  for signs in product((-1, 1), repeat=len(delta)))
    p = sum(x >= abs(total) - 1e-12 for x in magnitudes) / (2 ** len(delta))
    leave_one_out = [fsum(delta[:i]+delta[i+1:]) / (len(delta)-1) for i in range(len(delta))]
    return min(leave_one_out), max(leave_one_out), p


def holm(pvalues):
    """Holm adjusted p values over all CLIP contrasts and both SNRs."""
    check(pvalues and all(0 <= p <= 1 for p in pvalues.values()), "invalid p")
    out, previous = {}, 0.
    for j, key in enumerate(sorted(pvalues, key=pvalues.get)):
        previous = min(1., max(previous, (len(pvalues)-j) * pvalues[key]))
        out[key] = previous
    return out


def ci(record, scale=1., digits=5):
    v = [f"{n * scale:+.{digits}f}" for n in (record["mean"], *record["ci95"])]
    return f"{v[0]} [{v[1]}, {v[2]}]"


def render(data):
    groups = data["by_snr"]
    check(data["complete"] and data["verified_score_receipts"] == 1200
          and set(groups) == {"6", "8"}, "incomplete comparison")
    sensitivity_rows = {(s, k): sensitivity(g["effects"][k][CLIP]["by_image"])
                        for s, g in groups.items() for k in EFFECTS}
    adjusted = holm({key: v[2] for key, v in sensitivity_rows.items()})
    lines = ["# TokCom 在 6 dB 和 8 dB 下的类别与整包掩码实验", "",
             "10 张 Imagenette 开发图，每档信噪比各接收 5 次，每次固定 3 个生成种子。"
             "每个坐标组合了两种掩码与两种类别条件，共 300 组、1,200 次生成。"
             "100 条直接解码结果作为共同基线，同一次接收的三个种子共享一个基线。", "",
             "## 类别信息的作用是否取决于掩码", "",
             "交互量取真值整包掩码下的类别增益，减去接收端 CRC 掩码下的类别增益。"
             "正值表示在真值整包条件下，加类别带来的 CLIP 增益更大。", ""]
    for s, g in groups.items():
        effects = g["effects"]
        lines.append(f"- **{s} dB** 下，CRC 的类别增益为 {effects['crc_cmi'][CLIP]['mean']:+.5f}，"
                     f"真值整包为 {effects['oracle_cmi'][CLIP]['mean']:+.5f}，"
                     f"交互量为 **{ci(effects['interaction'][CLIP])}**。")
    lines += ["", "![两档信噪比下的四种生成条件与交互量](TokCom_stage83_public.svg)"]
    lines += ["", "8 dB 交互量减去 6 dB 交互量为 " + ci(data["eight_minus_six"]["interaction"][CLIP]) + "。"
              "方括号为逐项 95% 配对区间。", "",
              "## 四种恢复条件与直接解码", "",
              "| 信噪比 | 条件 | 残余 TER ↓ | PSNR ↑ (dB) | LPIPS ↓ | CLIP ↑ |",
              "|---|---|---:|---:|---:|---:|"]
    for s, g in groups.items():
        for a, name in ARMS.items():
            ter, psnr, lpips, clip = (g["means"][a][m] for m in NAMES)
            lines.append(f"| {s} dB | {name} | {ter:.3%} | {psnr:.3f} | {lpips:.5f} | {clip:.5f} |")
    lines += ["", "掩码差值均取真值整包减 CRC，类别差值均取有类别减无类别。"
              "TER 差值以百分点计。CLIP 比较图像特征，TER 比较离散 ID，二者可能指向不同的选择。", ""]
    for s, g in groups.items():
        lines += [f"### {s} dB 的配对差值", "",
                  "| 对比 | TER (百分点) | PSNR (dB) | LPIPS | CLIP |",
                  "|---|---:|---:|---:|---:|"]
        for k, name in EFFECTS.items():
            t, p, l, c = (g["effects"][k][m] for m in NAMES)
            lines.append(f"| {name} | {ci(t,100,3)} | {ci(p,1,3)} | {ci(l)} | {ci(c)} |")
        lines.append("")
    lines += ["## 为什么掩码内命中和残余错误率不同", "",
              "每行有 150 个输出，共 38,400 个位置，同一接收结果随三个种子各计一次。"
              "令 N 为总位置数、M 为掩码位置数、C 为掩码内最终正确的位置数、U 为掩码外错误数。"
              "沿用代码字段 `TER_af` 的定义 C/N。C 包含原本正确且仍正确的位置。"
              "按发送 ID 逐位比对的残余错误率为 (M − C + U)/N。表中两项均使用同一分母。", "",
              "| 信噪比 | 条件 | 掩码 M | 掩码外错 U | 命中 C | 错变对 | 对变错 | `TER_af` | 残余 TER ↓ |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, g in groups.items():
        for arm, r in g["token_balance"].items():
            lines.append(f"| {s} dB | {ARMS[arm]} | {r['masked']} | {r['unmasked_errors']} | "
                         f"{r['masked_correct']} | {r['repaired']} | {r['spoiled']} | "
                         f"{r['ter_af']:.3%} | {r['residual_ter']:.3%} |")
    lines += ["", "净减少的错误数等于「错变对」减去「对变错」。"
              "改变掩码会改变可命中的位置数，仅凭 C/N 不能判定哪组最终错误更少。", ""]
    lines += ["## 三个种子与五次接收的稳定性", "",
              "每个种子列都包含 50 次接收。末列先在每个接收序号内平均所有图和种子，再取五个均值的范围。", "",
              "| 信噪比 | CLIP 差值 | " + " | ".join(map(str, data["generation_seeds"])) + " | 接收序号 0–4 |",
              "|---|---|---:|---:|---:|---:|"]
    for s, g in groups.items():
        for k, name in EFFECTS.items():
            seed_values = " | ".join(f"{g['by_seed'][str(z)][k][CLIP]:+.5f}" for z in data["generation_seeds"])
            trials = [v[k][CLIP] for v in g["by_trial"].values()]
            lines.append(f"| {s} dB | {name} | {seed_values} | {min(trials):+.5f} 至 {max(trials):+.5f} |")
    lines += ["", "## 样本少时，结论对单张图有多敏感", "",
              "下面是探索性复核。每次去掉一张图，重新计算其余 9 张图的平均差值。"
              "另在零假设下各图差值独立且对称的前提下，枚举 1,024 种逐图符号翻转，"
              "以均值的绝对值计算双侧 p 值，计入平局。Holm 校正覆盖表内两档信噪比的 14 项 CLIP 比较。"
              "这些计算沿用同一组开发图，无法消除选择偏差。", "",
              "| 信噪比 | CLIP 差值 | 正差图数 | 每次去掉一张图后的均值范围 | 双侧 p | Holm 校正 p |",
              "|---|---|---:|---:|---:|---:|"]
    for (s, k), (lo, hi, p) in sensitivity_rows.items():
        positive = groups[s]["effects"][k][CLIP]["better_images"]
        lines.append(f"| {s} dB | {EFFECTS[k]} | {positive}/10 | {lo:+.5f} 至 {hi:+.5f} | "
                     f"{p:.5f} | {adjusted[s,k]:.5f} |")
    lines += ["", "## 核验方法与适用范围", "",
              "- 每张图内部先对五次接收和三个种子求均值，再对十张图等权平均。"
              "使用种子 7906 按图有放回抽样 20,000 次，每次保留同一图的全部配对条件。"
              "百分位区间未校正多重比较。两个信噪比共享原图，各自使用相应的接收记录。",
              "- 真值整包掩码需要发送端原始 ID。一个包的四个 ID 中只要有一个错，整包都参与重建。"
              "因此它仍会覆盖正确位置。类别直接给定，未核算其传输开销。两项条件都不能直接作为实际链路收益。",
              "- 阶段 80 至 83 各提供 300 个生成输出。本阶段增加真值整包且有类别的一组，"
              "逐项复核 1,200 条评分回执。新增条件在历史种子上匹配全部 25,600 个参考 ID。"
              "公开数据可重算表格与统计量。神经网络推理使用本机数据和权重。",
              "- 所有结果限于这十张开发图，本实验未增加训练、独立测试图或无线信道实测。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    cli.add_argument("--out", type=Path, default=Path.cwd())
    args = cli.parse_args()
    md = render(verify(args.evidence))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "TokCom_stage83_public.md").write_bytes(md.encode("utf8"))
    print("Regenerated TokCom_stage83_public.md")
