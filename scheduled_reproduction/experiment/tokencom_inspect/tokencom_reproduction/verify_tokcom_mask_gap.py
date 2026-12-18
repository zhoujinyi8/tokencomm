"""Compare the two packet masks on the 400 frozen frames without model inference."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

import verify_stage84_phy as first
import verify_stage85_phy as extra

DEMO = "47e2cd9aed662c3016817e9de21737513eab46480eab6f8dc7518bea2a678925"
SEEDS = (20261124, 20261125, 20261126)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_demo(path):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == DEMO, "Different local demonstration notebook")
    cells = json.loads(raw)["cells"]
    sim, use = ("".join(cells[i]["source"]) for i in (10, 14))
    require("tx_ids != rx_ids" in sim and "rx_bits, crc_status" in sim and
            "self.calculate_errors(tx_ids, rx_ids)" in sim and
            "mask[error_mask_tok] = 1" in use, "Check packet selection in the source notebook")


def compare(row):
    trial, s, i = (row[k] for k in ("trial", "snr_db", "image_index"))
    require(type(trial) is int and 0 <= trial < 5 and type(s) is int and s in (6,8)
            and type(i) is int and 0 <= i < 40, "frame coordinate")
    name = f"im{i:02d}_db{s}" + (f"_t{trial}" if trial else "")
    require(row["stem"] == name, "frame name")
    order = np.random.Generator(np.random.PCG64(first.PERMUTATIONS+i)).permutation(256)
    require(sha256(order.astype("<i8").tobytes()).hexdigest()==row["perm_sha256"], "packet permutation")
    errors, crc, truth = [first.bits(row[k])[order].reshape(4,64)
                          for k in ("before_bits","crc_bits","oracle_bits")]
    bad = errors.any(axis=0)
    flagged = crc[0]
    require((truth == bad).all(), "wrong true packet mask")
    require((crc == flagged).all(), "partial CRC packet")
    require(row["before"] == int(errors.sum()) and row["crc_masked"] == int(crc.sum())
            and row["oracle_masked"] == int(truth.sum()) and
            row["crc_missed"] == int((errors & ~crc).sum()), "inconsistent mask counts")
    counts = dict(both=int((bad & flagged).sum()), crc_only=int((~bad & flagged).sum()),
                  truth_only=int((bad & ~flagged).sum()), neither=int((~bad & ~flagged).sum()),
                  wrong_tokens=row["before"], missed_tokens=row["crc_missed"],
                  crc_intact=int((crc & ~errors).sum()), truth_intact=int((truth & ~errors).sum()))
    require(sum(counts[k] for k in ("both","crc_only","truth_only","neither")) == 64,
            "packet count")
    require(counts["crc_intact"] - counts["truth_intact"] ==
            4*(counts["crc_only"] - counts["truth_only"]) + counts["missed_tokens"],
            "intact token accounting")
    return dict(trial=trial, snr_db=s, image_index=i, frame=name, **counts)


def summarize(rows):
    expected = {(t,s,i) for t in range(5) for s in (6,8) for i in range(40)}
    keys = [(r["trial"],r["snr_db"],r["image_index"]) for r in rows]
    require(len(keys)==len(set(keys)) and set(keys)==expected, "frame coverage")
    by_snr = {}
    for s in (6,8):
        subset = [r for r in rows if r["snr_db"]==s]
        totals = Counter()
        for r in subset:
            totals.update({k:v for k,v in r.items() if k not in ("trial","snr_db","image_index","frame")})
        by_snr[str(s)] = dict(totals, frames=len(subset), packets=len(subset)*64,
                             different_frames=sum(r["crc_only"]+r["truth_only"]>0 for r in subset),
                             nonempty_true_frames=sum(r["both"]+r["truth_only"]>0 for r in subset))
    return by_snr


def render(rows):
    summary = summarize(rows)
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf-8-sig")
    note = ["# 同一帧的两种错包判定相差多少？", "",
            "本表对照 40 张开发图在 6 dB、8 dB 下各五次接收的 400 帧。每帧含 64 包，每包 4 个令牌。"
            "仅比较进入恢复模型前的掩码，每个接收帧只计一次。", "",
            "本地作者演示代码计算了 CRC 状态，随后按发送与接收令牌的实际差异标记整包。"
            "阶段 86 使用接收端 CRC 判定。下表将含有至少一个错误令牌的包称为“真值错包”。"
            "真值判定需要发送端参考，仅可用作离线对照。", "",
            "| 信噪比 | 总包数 | 两者均标记 | 仅 CRC 标记 | 仅真值标记 | 均未标记 | 掩码不同的帧 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    lines = []
    for s, q in summary.items():
        note.append(f"| {s} dB | {q['packets']:,} | {q['both']:,} | {q['crc_only']:,} | "
                    f"{q['truth_only']:,} | {q['neither']:,} | {q['different_frames']}/{q['frames']} |")
        lines.append(f"| {s} dB | {q['wrong_tokens']:,} | {q['missed_tokens']:,} | "
                     f"{q['crc_intact']:,} | {q['truth_intact']:,} | {q['crc_intact']-q['truth_intact']:+,} |")
    note += ["", "## 已经正确的令牌也会被选中", "",
             "仅 CRC 标记的包中，四个接收令牌都正确。真值错包中也可能有正确令牌。"
             "两种方法均按整包选中位置，下表报告选中的正确令牌数。被选中后模型仍可能预测出原值。", "",
             "| 信噪比 | 接收错误令牌 | CRC 漏检令牌 | CRC 选中的正确令牌 | 真值掩码选中的正确令牌 | CRC 多选的正确令牌净数 |",
             "|---|---:|---:|---:|---:|---:|", *lines,
             "", "## 后续模型对照的范围", "",
             "若在同一帧、同一真实类别和同一种子下仅更换掩码，每帧的三个种子可形成三组对照。"
             f"五次接收共 {len(rows)*len(SEEDS):,} 组潜在配对。种子为 20261124、20261125 和 20261126。"
             "这里没有生成真值掩码组的模型输出，也不能由掩码差异直接推断图像质量增益。", "",
             "[逐帧计数](TokCom_mask_gap.csv) 中 trial 0 表示首次接收，1 至 4 为追加接收。"
             "both、crc_only、truth_only、neither 统计包数。其余四项为令牌数。", "",
             "公开记录可复算全部掩码计数。演示代码的调用路径可用本地 TokCom_Demo.ipynb 中"
             "的 calculate_errors、simulate_transmission 和 GenDecoding 复核。"
             f"对应笔记本 SHA-256 为 `{DEMO}`。"]
    return {"TokCom_mask_gap.csv":data,"TokCom_mask_gap.md":("\n".join(note)+"\n").encode()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--demo",type=Path,help="Optional original notebook for local source verification")
    args = cli.parse_args()
    if args.demo:
        check_demo(args.demo)
    first.verify(args.evidence,require_sionna=True)
    extra.verify(args.evidence,require_sionna=True)
    records = []
    for name, digest in (("stage84_phy",first.PANEL),("stage85_phy",extra.PANEL)):
        records.extend(first.read(args.evidence/(name+".json"),digest)["rows"])
    rows = sorted(map(compare,records),key=lambda r:(r["trial"],r["snr_db"],r["image_index"]))
    result = render(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name, raw in result.items():
        path = args.out/name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(raw)
        require(path.read_bytes()==raw, "output mismatch "+name)
    print("Verified packet mask comparison on 400 frames and 25600 packets.")


if __name__ == "__main__":
    main()
