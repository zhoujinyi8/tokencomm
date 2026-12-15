"""Render the paired packet-mask comparison after a successful data-only audit."""
from pathlib import Path
import argparse
from verify_multiseed import NAMES
from verify_stage82_public import verify, DEFAULT

TER, PSNR, LPIPS, CLIP = NAMES
LABELS = ("残余 TER ↓", "PSNR ↑", "LPIPS ↓", "CLIP ↑")


def number(metric, value, delta=False):
    fmt = ("+" if delta else "") + (".3f" if metric in (TER, PSNR) else ".5f")
    return format(value * (100 if metric == TER else 1), fmt)


def ci(metric, record):
    lo, hi = record["ci95"]
    return f"{number(metric, record['mean'], True)} [{number(metric, lo, True)}, {number(metric, hi, True)}]"


def render(data):
    assert data["matched_pairs"] == 300 and data["physical_receptions"] == 100
    groups = data["by_snr"]
    lines = [
        "# TokCom｜知道哪些数据包出错，图像能恢复得更好吗？", "",
        "本轮固定信道输出、图像和生成随机种子，关闭类别条件，只改变送入 MaskGIT 的掩码。"
        "接收端依靠 CRC 标出可疑包。参考组通过比较发送和接收 ID 确定实际出错的包。"
        "两条路径均以四个 token 为一包，任一位置触发时整包参与恢复。"
        "参考组需要发送端真值，不能由常规接收端直接实现，也不保证各项指标都更优。",
        "", "## 参考掩码相对 CRC 的变化", "",
        "差值按「真值整包掩码 − CRC 掩码」计算，负的 TER 或 LPIPS 差值、正的 PSNR 或 CLIP 差值表示改善。"
        "TER 均值单位为 %，差值单位为百分点，PSNR 单位为 dB。", "",
        "| 信噪比 | 指标 | 直接解码 | CRC | 真值整包 | 真值整包 − CRC [95% 区间] | 改善图数 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s, g in groups.items():
        for key, label in zip(NAMES, LABELS):
            v = g["oracle_minus_crc"][key]
            means = " | ".join(number(key, g[arm][key]) for arm in ("direct", "crc", "oracle"))
            lines.append(f"| {s} dB | {label} | {means} | {ci(key, v)} | {v['better_images']}/10 |")
    lines += ["", "![接收端与真值整包掩码对比](TokCom_stage82_public.svg)", "",
              "## 哪些位置被选中？", "",
              "以下按实际接收去重，每档 50 帧、12,800 个位置。仅 CRC 选中的位置属于原本无误的包。"
              "仅真值组选中的位置属于 CRC 未标记的错误包。错误包中仍可能含有正确的 token。", "",
              "| 信噪比 | 原始错位 | CRC 选中 | 真值选中 | 仅 CRC | 仅真值 | CRC 未覆盖的错误 ID |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s, g in groups.items():
        m = g["masks"]
        lines.append(f"| {s} dB | {m['before']} | {m['crc']} | {m['oracle']} | {m['crc_only']} | "
                     f"{m['oracle_only']} | {m['crc_missed_errors']} |")
    lines += ["", "## 更换掩码后，token 从错变对还是从对变错？", "",
              "下表从 CRC 输出到参考组输出逐位置比较，每档 150 对，包含三个生成种子。"
              "换成另一个错误 ID 可能改变图像，但不改变 TER。", "",
              "| 信噪比 | 两组 ID 不同 | 错变对 | 对变错 | 两者均错但值不同 |",
              "|---|---:|---:|---:|---:|"]
    for s, g in groups.items():
        v = g["transitions"]
        lines.append(f"| {s} dB | {v['changed_ids']} | {v['newly_correct']} | {v['newly_wrong']} | "
                     f"{v['both_wrong_different']} |")
    lines += ["", "## 与保留接收 ID 的直接解码相比", "",
              "| 信噪比 | 指标 | CRC − 直接 | 真值整包 − 直接 |",
              "|---|---|---:|---:|"]
    for s, g in groups.items():
        for key, label in zip(NAMES, LABELS):
            lines.append(f"| {s} dB | {label} | {ci(key, g['crc_minus_direct'][key])} | "
                         f"{ci(key, g['oracle_minus_direct'][key])} |")
    lines += ["", "## 改变信噪比与生成种子", "",
              "每个种子的列为该种子单独计算的 CLIP 差值，末列给出五次接收各自三种子均值的范围。", "",
              "| 信噪比 | 20261124 | 20261125 | 20261126 | 五次接收范围 |", "|---|---:|---:|---:|---:|"]
    for s, g in groups.items():
        cells = " | ".join(number(CLIP, g["oracle_minus_crc_by_seed"][str(z)][CLIP], True)
                           for z in (20261124, 20261125, 20261126))
        by_t = [r[CLIP] for r in g["oracle_minus_crc_by_trial"].values()]
        lines.append(f"| {s} dB | {cells} | {min(by_t):+.5f} 至 {max(by_t):+.5f} |")
    lines += ["", "8 dB 的 CLIP 差值减去 6 dB 的差值为 " + ci(CLIP, data["oracle_effect_8_minus_6"][CLIP]) + "。",
              "", "## 结论适用范围", "",
              "两档信噪比共用十张 Imagenette 开发图和 100 条历史接收记录。对应接收序号不代表两档噪声相同。"
              "先对每张图的五次接收和三个种子求均值，再对图像等权平均。按图成组配对重采样 20,000 次，"
              "种子为 7906。区间未校正多重比较。这里没有新增训练或独立测试图。"
              "公开证据可用于复算统计，神经网络推理仍需本机原图与权重。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    cli.add_argument("--out", type=Path, default=Path.cwd())
    args = cli.parse_args()
    data = render(verify(args.evidence)).encode("utf8")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"TokCom_stage82_public.md").write_bytes(data)
    print("Regenerated TokCom_stage82_public.md")
