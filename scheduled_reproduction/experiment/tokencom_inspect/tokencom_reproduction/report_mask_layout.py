"""Verify the public packet-layout grid and estimate paired channel differences."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

from analyze_stage87 import intervals, mean, require

PLAN = "4bb8b00b341b19074c34f2dc53504be061544a31f752feeec12de175856a5ed2"
ROWS = "6a410c6e35af70b7eb21e4ba8529f58eb84eb83923275977f218456368360095"
PHYS = {84:"dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8",85:"4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"}
ARMS = ("shuffled_padded","fixed_padded","shuffled_continuous","fixed_continuous")
NAMES = ("置乱、逐包补位", "固定、逐包补位", "置乱、连续映射", "固定、连续映射")
TRIALS = (1,2,3,4,0)
DB = (6,8)


def read(root,name,pin):
    b=(root/name).read_bytes()
    require(sha256(b).hexdigest()==pin,"input hash "+name)
    return json.loads(b)


def counts(row):
    require(row["layout"] in ARMS, "layout")
    expected = 1632 if row["layout"].endswith("continuous") else 1664
    require(row["symbols"]==expected, "padding")
    for key in ("rx_sha256","before_bits","crc_bits","oracle_bits"):
        require(re.fullmatch("[0-9a-f]{64}",row[key]), "invalid digest or bitmap")
    err, flagged, damaged = (int(row[k],16) for k in ("before_bits","crc_bits","oracle_bits"))
    require(not err & ~damaged, "uncovered payload error")
    for bits in (damaged,flagged,damaged & flagged):
        require(bits.bit_count()%4==0, "partial packet")
    if row["layout"].startswith("fixed"):
        mask=(1<<64)-1
        damaged_packet_bits=0
        for part in range(4):
            damaged_packet_bits |= (err >> (64*part)) & mask
        require(damaged == sum(damaged_packet_bits << (64*j) for j in range(4)), "fixed grouping")
        require(flagged == sum((flagged & mask) << (64*j) for j in range(4)), "CRC grouping")
    e=err.bit_count()
    p=damaged.bit_count()//4
    b=row["bit_errors"]
    require(type(b) is int and e<=b<=10*e and p<=e<=4*p, "error bounds")
    return (e,b,p,(flagged & ~damaged).bit_count()//4,(damaged & ~flagged).bit_count()//4)


def load_data(root):
    plan=read(root,"stage87_layout_plan.json",PLAN)
    receipt=read(root,"stage87_layout_crosscheck.json","5e4ce0bd04894abd81431096584669766d12f0e1bca6d9f59e0d5d8961218740")
    require(receipt["confirmed_crc_roundoff"] and receipt["aligned_matched_rows"]==1600 and
            len(receipt["layout_differences"])==1 and not receipt["all_checks_passed"], "crosscheck")
    require(tuple(plan["layouts"])==ARMS and tuple(plan["trials"])==TRIALS, "plan")
    base={(r["trial"],r["snr_db"],r["image_index"]):r for stage in PHYS
          for r in read(root,f"stage{stage}_phy.json",PHYS[stage])["rows"]}
    data=read(root,"stage87_layout_rows.json",ROWS)
    require(len(data["rows"])==1600 and data["plan_sha256"]==PLAN,"receipts")
    grid={}
    for r in data["rows"]:
        k=(r["trial"],r["snr_db"],r["image_index"],ARMS.index(r["layout"]))
        require(k not in grid,"duplicate pairing")
        grid[k]=counts(r)
        if k[3]==0:
            require(all(r[f]==base[k[:3]][f] for f in ("rx_sha256","before_bits","crc_bits","oracle_bits","symbols")),
                    "archive mismatch")
    require(set(grid)==set(product(TRIALS,DB,range(40),range(4))),"coverage")
    return grid


def columns(grid):
    # Contrast only the four additional channel draws, one estimate per image.
    cols={}
    for db in DB:
        for a,b in ((3,0),(2,0),(1,0),(3,1),(3,2)):
            cols[db,a,b]=[mean((grid[t,db,i,a][0]-grid[t,db,i,b][0])*100/256
                                for t in TRIALS[:4]) for i in range(40)]
    return cols


def render(grid):
    lines=["# 交织方式和逐包补位会怎样影响 6 dB、8 dB 接收结果？", "",
           "在 40 张固定开发图上，分别改变令牌分包前是否置乱，以及 16-QAM 映射前是否逐包补位。每张图在两档信噪比下各接收五次，"
           "得到 400 个信道条件和 1,600 条记录。其中 400 条原方案记录与之前归档的接收 ID 哈希、错误位置和两种掩码完全一致。"
           "另 1,200 条是信道计算，没有调用图像生成模型。", "",
           "作者[演示程序](https://github.com/liqiao19/TokenCom_Code/blob/0422ed32dcde3347e0bb6697f343f7a9ff7b3214/TokCom_Demo.ipynb)的 WirelessSimulation 按固定跨距分包，"
           "第 j 包含 j、j+64、j+128、j+192 四个位置。已有实验先按图置乱再按该跨距分包。每包 40 位负载加 CRC11，再以 1/2 码率编码成 102 位。"
           "逐包补两位后共有 64 × 26 = 1,664 个符号。按演示方式连续映射则为 64 × 102 ÷ 4 = 1,632 个符号，32 个符号跨包。", "",
           "同一信道条件下共享原高斯噪声序列。连续映射取前 1,632 项，补位方案取全部 1,664 项。固定的是每符号信噪比，"
           "没有把两种方案调成相同总能量。比特边界变化后，同一噪声样本可能落在不同的负载位上。", ""]
    for trials,title in ((TRIALS[:4],"四次追加接收"),((0,),"首次接收（描述参考）")):
        f=40*len(trials)
        lines += [f"## {title}，每档每种布局 {f} 帧", "",
                  "| 信噪比 | 布局 | 接收 TER | 负载 BER | 真错包率 | 正确包被标记 | 错包漏检 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for db,a in product(DB,range(4)):
            e,b,p,fp,fn=[sum(v) for v in zip(*(grid[t,db,i,a] for t in trials for i in range(40)))]
            lines.append(f"| {db} dB | {NAMES[a]} | {e/(256*f):.3%} | {b/(2560*f):.3%} | "
                         f"{p/(64*f):.3%} | {fp:,} | {fn:,} |")
        lines.append("")
    cols=columns(grid)
    bounds=intervals(cols,40)
    lines += ["## 追加接收的配对比较", "",
              "表中以第一种布局的接收 TER 减去第二种布局，差值单位为百分点。负值表示第一种布局错误更少。"
              "先对每张图的四次追加接收取平均，再按图等权平均。在十个固定类别内按图配对重采样 20,000 次，"
              "给出逐项 95% 区间，未校正多重比较。", "",
              "| 信噪比 | 第一种布局 | 第二种布局 | TER 差 | 95% 区间 |", "|---|---|---|---:|---:|"]
    for k,column in cols.items():
        db,a,b=k
        lo,hi=bounds[k]
        lines.append(f"| {db} dB | {NAMES[a]} | {NAMES[b]} | {mean(column):+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines+=["", "四种布局均使用相同的令牌、CRC11、卷积编码、16-QAM 和逐包 Viterbi 解码。"
            "主表取原有 NumPy 参考链路的单精度判决。当前研究只核对物理层，无法据此推断恢复图像的 LPIPS 或 CLIP。"
            "实际类别、反馈或额外掩码开销没有纳入。", "","## 独立解码校验\n\n第二套实现采用双精度路径代价。全部 1,600 条记录中的接收令牌、负载错误位数、错误位置和真值掩码都一致，1,599 条的 CRC 掩码也完全一致。\n\n例外出现在第 3 次追加接收、图像索引 7、8 dB 的置乱补位方案。一个包的两条候选解码路径代价接近，改变累加精度后优先顺序反转。两条路径只在 CRC 尾部有差异，该包的 40 个负载位一致。按历史实现的单精度计算，1,600 条记录均匹配。严格的双精度全字段比较保留失败状态，不能将其报告为全部相同。本表沿用原始单精度记录，未修改旧帧或生成结果。\n\n公开记录支持核对位图和汇总。完整解调重放还需要本地的原始令牌归档。", "",f"原始布局记录 SHA-256 为 `{ROWS}`。",""]
    return "\n".join(lines).encode()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=render(load_data(args.evidence))
    args.out.mkdir(exist_ok=True,parents=True)
    target=args.out/"TokCom_stage87_layout.md"
    if not target.exists():
        with target.open("xb") as f:f.write(result)
    require(target.read_bytes()==result, "report changed")
    print("Verified 1600 channel layout decisions, 400 baseline frames and 1200 alternative transmissions.")
