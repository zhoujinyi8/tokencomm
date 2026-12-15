"""Publish the 40-image extension as two checked CSV tables and a compact Chinese report."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from verify_stage84_public import ARMS, DIFFS, NAMES, SNRS, SEEDS, DEFAULT, verify, keys, check
from verify_stage84_controls import read

TITLES = dict(zip(ARMS,("仅 VQGAN","直接解码","整包，无类别","整包，有类别","全票，无类别","全票，有类别")))
PAIRS = {
    "class_effect":"整包加类别",
    "no_class_direct":"整包无类别 − 直接",
    "supplied_direct":"整包有类别 − 直接",
    "vote_no_class_direct":"全票无类别 − 直接",
    "vote_supplied_direct":"全票有类别 − 直接",
    "vote_no_class_full":"无类别，全票 − 整包",
    "vote_supplied_full":"有类别，全票 − 整包",
    "vote_class_effect":"全票加类别",
}
CLIP = NAMES[-1]


def ci(record,scale=1.,digits=5):
    a,b,c=(f"{value*scale:+.{digits}f}" for value in [record["mean"],*record["ci95"]])
    return a+" ["+b+", "+c+"]"


def quality(item):
    return [item["errors"]/256]+[item["score"][m] for m in NAMES[1:]]


def tabulate(folder,summary,document):
    images = read(folder,"images")[0]["rows"]
    controls = read(folder,"controls")[0]["records"]
    data = {**controls,**document["scores"]}
    meta = ["snr_db","image_index","local_label","imagenet_id"]
    primary = ["direct","no_class","supplied"]
    pcols = meta+["seed"]+[a+"_"+m for a in primary for m in NAMES]
    icols = meta+[a+"_"+m for a in ARMS for m in NAMES]
    comparisons = ["class_effect","vote_no_class_direct","vote_supplied_direct","supplied_direct"]
    icols += ["clip_"+k for k in comparisons]
    pairs,means = [],[]
    for s in SNRS:
        samples = []
        for i,r in enumerate(images):
            ids = [s,i,r["label"],r["imagenet_id"]]
            grid = np.array([quality(data[key]) for key in keys(i,s)])
            for j,seed in enumerate(SEEDS):
                pairs.append(ids+[seed]+grid[[1,2+j,5+j]].ravel().tolist())
            values = np.array([grid[0],grid[1],grid[2:5].mean(axis=0),
                               grid[5:8].mean(axis=0),grid[8],grid[9]])
            clip = dict(zip(ARMS,values[:,3]))
            delta = [float(clip[DIFFS[k][0]]-clip[DIFFS[k][1]]) for k in comparisons]
            for name,d in zip(comparisons,delta):
                check(abs(d-summary["by_snr"][str(s)]["effects"][name][CLIP]["by_image"][i])<1e-12,
                      "CSV image difference "+name)
            means.append(ids+values.ravel().tolist()+delta)
            samples.append(values)
        expected = summary["by_snr"][str(s)]["means"]
        for j,arm in enumerate(ARMS):
            observed = np.array(samples)[:,j].mean(axis=0)
            check(np.allclose(observed,[expected[arm][m] for m in NAMES],rtol=0,atol=1e-12),"CSV arm mean "+arm)
    check(len({tuple(r[:5]) for r in pairs})==len(pairs)==240,"pair table")
    check(len({tuple(r[:4]) for r in means})==len(means)==80,"image table")
    return (pcols,pairs),(icols,means)


def write_csv(path,fields,rows):
    stream = io.StringIO()
    writer = csv.writer(stream,lineterminator="\n")
    writer.writerow(fields)
    for row in rows:
        check(len(row)==len(fields) and np.isfinite(row).all(),"CSV shape or range")
        writer.writerow(row)
    path.write_bytes(stream.getvalue().encode("utf-8-sig"))


def render(summary,earlier):
    groups=summary["by_snr"]
    lines=["# TokCom 在另 40 张开发图上的配对复现", "",
           "每类增加 4 张图，排除上一轮 10 张。每张图在 6 dB 和 8 dB 各传一次，"
           "两种类别条件在相同接收数据上各使用三个相同的随机种子。共 80 帧、240 对、480 份生成输出。"
           "另有 160 份全票结果、80 份直接解码和 40 份无信道 VQGAN 对照，合计复核 760 条评分记录。", "",
           "## 提供类别信息的效果", "",
           "固定接收端 CRC 掩码，比较提供真实类别与关闭类别时整包恢复的 CLIP 差值。"
           "每张图先对三组配对差值取均值。括号内是按类别分层、以图为单位的逐项 95% 区间。", "",
           "| 信噪比 | 整包加类别 | 提高的图 | 加类别后相对直接解码 | 上轮 10 张图的类别效应 |",
           "|---|---:|---:|---:|---:|"]
    for db,g in groups.items():
        effect=g["effects"]["class_effect"][CLIP]
        direct=g["effects"]["supplied_direct"][CLIP]
        old=earlier["by_snr"][db]["effects"]["crc_cmi"][CLIP]
        lines.append(f"| {db} dB | {ci(effect)} | {effect['improved_images']}/40 | {ci(direct)} | {old['mean']:+.5f} |")
    lines+=["", "8 dB 的类别效应减去 6 dB 的类别效应为 **"+ci(summary["eight_minus_six"]["class_effect"][CLIP])+
            "**。两批都来自同一开发划分。上轮每图每档接收五次，本轮一次。两批结果分列展示，不合并计算。",
            "", "![按图配对的 CLIP 差值、全票与整包的错误率](TokCom_stage84_results.svg)",
            "", "## 恢复质量与实际错误率", "",
            "整包恢复会按接收端 CRC 掩码重建所有选中位置。全票替换要求三个种子在同一掩码位置给出相同 ID，否则保留接收值。"
            "该判定只使用接收端信息。两种有类别条件仍额外提供真实标签。", "",
            "| 信噪比 | 条件 | 残余 TER ↓ | PSNR ↑ (dB) | LPIPS ↓ | CLIP ↑ |","|---|---|---:|---:|---:|---:|"]
    for s,g in groups.items():
        for a in ARMS:
            t,p,l,c=(g["means"][a][m] for m in NAMES)
            lines.append(f"| {s} dB | {TITLES[a]} | {t:.3%} | {p:.3f} | {l:.5f} | {c:.5f} |")
    lines+=["", "无信道对照的 TER 为零，衡量的是 ID 传输损失。VQGAN 的图像量化损失仍然存在。"
            "PSNR 使用未裁剪的 VQGAN 输出，LPIPS 使用裁剪后的 AlexNet 距离，CLIP 使用 ViT-B/32 特征余弦。", "",
            "## 全票规则能否减少误改", "",
            "以下差值均以同一帧直接解码为基线，TER 差值单位为百分点。改为其他错误 ID 仍算错误。", "",
            "| 信噪比 | 条件 | TER 差值 | PSNR 差值 (dB) | LPIPS 差值 | CLIP 差值 |",
            "|---|---|---:|---:|---:|---:|"]
    for s,g in groups.items():
        for a in ARMS[2:]:
            t,p,l,c=(g["effects"][a+"_direct"][m] for m in NAMES)
            lines.append(f"| {s} dB | {TITLES[a]} | {ci(t,100,3)} | {ci(p,1,3)} | {ci(l)} | {ci(c)} |")
    lines+=["", "整包组每档含 120 张生成图，全票组每档 40 张。下面给出每张图平均改写的位置数，"
            "以及改写产生的得失。净新增错误等于对变错减去错变对，负值表示错误减少。", "",
            "| 信噪比 | 条件 | 改写数 | 错变对 | 对变错 | 净新增错误 | 原本错误 ID 数 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for s,g in groups.items():
        for a,tok in g["token_counts"].items():
            n=tok["outputs"]
            moved,good,bad,raw=(tok[k]/n for k in ("changed","repaired","spoiled","before"))
            lines.append(f"| {s} dB | {TITLES[a]} | {moved:.2f} | {good:.2f} | {bad:.2f} | {bad-good:+.2f} | {raw:.2f} |")
    lines+=["", "## 随机种子与类别的敏感性", "",
            "对每个种子单独计算整包恢复的平均 CLIP 类别效应。再保留三个种子，依次去掉一个类别，"
            "用剩余九类的均值观察敏感性。去掉一类的范围与抽样区间含义不同。", "",
            "| 信噪比 | 20261124 | 20261125 | 20261126 | 每次去掉一类后的均值范围 |",
            "|---|---:|---:|---:|---:|"]
    for s,g in groups.items():
        cells=" | ".join(f"{g['by_seed'][str(z)]['class_effect'][CLIP]:+.5f}" for z in SEEDS)
        lo,hi=g["effects"]["class_effect"][CLIP]["leave_one_class_out"]
        lines.append(f"| {s} dB | {cells} | {lo:+.5f} 至 {hi:+.5f} |")
    lines+=["", "## 复算与限制", "",
            "- [逐种子 240 对](TokCom_stage84_240_pairs.csv) 与 [逐图 80 行](TokCom_stage84_images.csv) 使用 0 到 1 的 TER 比例。"
            "前者为每个种子的整包输出及共同基线，后者另含 3 种子均值和全票输出。",
            "- [信道基线与符号预算](TokCom_stage84_baseline.md)记录每帧 1,664 个前向符号。"
            "三个种子复用接收结果，不增加发射次数。全票需要三份生成候选，计算成本高于单次恢复。"
            "未计类别传输、报头和反馈开销。",
            "- 十类固定，每类从四张图中有放回抽四张，两个信噪比和所有方法同步抽样。"
            "使用种子 8406，共 20,000 次。区间只覆盖样本内各图的变化，未校正多重比较。"
            "每图每档仅一次接收，无法单独估计信道重复波动。",
            "- 新图继续使用 Imagenette 开发划分。未用封存测试数据选方法，未新增训练。"
            "这些结果不直接代表论文完整数据集或未知类别的性能。",
            "- 逐位置相等关系用于检查未掩码位置、投票和错误转换。"
            "公开复算可从已发布的神经网络评分重建统计表和图，重新推理仍需要原始图像和权重。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=DEFAULT)
    p.add_argument("--out",type=Path,default=Path.cwd())
    a=p.parse_args()
    result,doc=verify(a.evidence)
    previous=json.loads((a.evidence/"stage83_paired_summary.json").read_bytes())
    a.out.mkdir(exist_ok=True,parents=True)
    pairs,means=tabulate(a.evidence,result,doc)
    write_csv(a.out/"TokCom_stage84_240_pairs.csv",*pairs)
    write_csv(a.out/"TokCom_stage84_images.csv",*means)
    (a.out/"TokCom_stage84_results.md").write_bytes(render(result,previous).encode("utf8"))
    print("Rebuilt stage84 report and 240 paired / 80 image rows")
