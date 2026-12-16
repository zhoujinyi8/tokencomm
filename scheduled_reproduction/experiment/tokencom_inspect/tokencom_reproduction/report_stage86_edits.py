"""Describe CRC-selected position transitions on the completed follow-up draws."""
import argparse
import json
from collections import Counter
from pathlib import Path

import verify_stage86_receipts as audit
from verify_stage86_panel import publish, tally

LABELS = {"no_class": "整包无类别", "supplied": "整包有类别",
          "vote_no_class": "全票无类别", "vote_supplied": "全票有类别"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def split(r):
    # Wrong received positions outside the CRC mask stay in the final TER.
    wrong = r["before"] - r["unmasked_errors"]
    correct = r["masked"] - wrong
    check(0 <= r["repaired"] <= wrong and 0 <= r["spoiled"] <= correct,
          "Impossible masked repair or spoil count")
    check(r["after"] == r["before"] - r["repaired"] + r["spoiled"],
          "Unbalanced before/after counts")
    check(r["after"] >= r["unmasked_errors"] and
          r["repaired"] + r["spoiled"] <= r["changed"] <= r["selected"] <= r["masked"] <= r["positions"],
          "Impossible changed or selected count")
    return wrong, correct


def rates(a, b):
    return f"{a:,} / {b:,} ({a/b:.2%})" if b else "无可用位置"


def render(data, n):
    lines = ["# 6 dB 与 8 dB 下，整包恢复改对和改错了多少令牌？", "",
             f"统计追加试次 1 至 {n}，共 {80*n} 帧，沿用 40 张开发图。首次接收未计入。"
             "发送端令牌只在复核时用于判定正误。每个接收位置均计入直接解码和恢复后的令牌错误率（TER）。", "",
             "## 被 CRC 标记的位置", "",
             "每个接收位置仅计一次。包被标记时，包内原本正确的位置也进入整包恢复范围。", "",
             "| 信噪比 | 总位置 | 接收错误 | CRC 漏检 | 标记位置 | 其中原本错误 | 其中原本正确 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    sections = []
    for s in ("6", "8"):
        merged = {key: Counter() for key in LABELS}
        for t in range(1, n+1):
            for key in LABELS:
                merged[key].update(data["per_trial_counts"][str(t)][s][key])
        frame = merged["vote_supplied"]
        wrong, correct = split(frame)
        pos, before, mask = frame["positions"], frame["before"], frame["masked"]
        check(pos == n*40*256 and frame["outputs"] == 40*n, "frame denominator")
        lines.append(f"| {s} dB | {pos:,} | {before:,} | {frame['unmasked_errors']:,} | "
                     f"{mask:,} | {wrong:,} | {rates(correct, mask)} |")
        means = data["additional"]["by_snr"][s]["means"]
        check(abs(means["direct"]["residual_ter"] - before/pos) < 1e-10, "direct TER")
        sections.extend(["", f"## {s} dB 的修正与误改", "",
                         f"直接解码 TER 为 {before/pos:.3%}。", "",
                         "| 方法 | 错变对 / 标记内错误 | 对变错 / 标记内正确 | 每帧净增错误数 | 恢复后 TER |",
                         "|---|---:|---:|---:|---:|"])
        for key, title in LABELS.items():
            a = merged[key]
            mult = 1 if key.startswith("vote_") else 3
            check(all(a[k] == frame[k]*mult for k in
                      ("before", "masked", "unmasked_errors", "positions", "outputs")), "seed weighting")
            bad, good = split(a)
            net = (a["spoiled"]-a["repaired"])/a["outputs"]
            ter = a["after"]/a["positions"]
            check(abs(means[key]["residual_ter"]-ter) < 1e-10 and
                  abs((ter-before/pos)*256-net) < 1e-10, "residual TER mismatch")
            sections.append(f"| {title} | {rates(a['repaired'],bad)} | {rates(a['spoiled'],good)} | "
                            f"{net:+.3f} | {ter:.3%} |")
    lines += sections + ["", "## 读表说明", "",
             "- 整包每帧独立计算三个生成种子，分子和分母都累计三次。全票把三份预测合成一次决策，每帧只计一次。"
             "同一帧上的三次生成共享接收数据。",
             "- 修正率与误改率分别以 CRC 标记内原本错误和原本正确的位置为分母。全票未采用的预测也保留在相应分母中。",
             "- 每帧净增错误数等于误改数减修正数，再除以该方法的输出帧数。换成另一个错误令牌不会改变错误数。"
             "漏检错误不参与掩码内修正率计算，仍计入最终 TER。",
             "- 这是对已完成试次的描述性分解。错变对与对变错以令牌 ID 为准，不能直接代表图像语义质量。",
             "", f"[返回图像质量与按图配对的区间估计](TokCom_stage86_t{n}_results.md)"]
    return ("\n".join(lines)+"\n").encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", required=True, type=Path)
    cli.add_argument("--through-trial", required=True, type=int, choices=range(1,5))
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    n, folder = args.through_trial, args.evidence
    data = json.loads((folder/f"stage86_t{n}_paired_summary.json").read_bytes())
    check(data["trials"] == list(range(1,n+1)) and data["stage"] == 86, "wrong trials")
    for t in data["trials"]:
        verified = audit.verify(folder, t)
        check(verified["digests"] == data["inputs"][str(t)], "source mismatch")
        for s in (6, 8):
            observed = tally(verified["grids"][s], verified["changes"][s])
            check(observed == data["per_trial_counts"][str(t)][str(s)], "transition mismatch")
    path = args.out/f"TokCom_stage86_t{n}_edits.md"
    publish({path:render(data,n)}, True)
    print("Verified CRC transition accounting for", 80*n, "follow-up frames.")


if __name__ == "__main__":
    main()
