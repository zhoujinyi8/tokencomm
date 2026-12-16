"""Create the Stage 86 Chinese report, complete numeric CSV and paired SVG.

artifacts(summary, grids) returns filename -> bytes. It accepts the exact
aggregate(grids) result plus optional, verified execution records per trial.
No models or image assets are needed to render a previously audited panel.
"""
import csv
import io

from analyze_stage86 import ARMS, NAMES, SEEDS, SNRS, aggregate
from plot_stage86 import render as figure
from verify_stage84_generation import LABELS

TITLES = {
    "vq_only": "仅 VQGAN", "direct": "直接解码",
    "no_class": "整包无类别", "supplied": "整包有类别",
    "vote_no_class": "全票无类别", "vote_supplied": "全票有类别",
}
TER, PSNR, LPIPS, CLIP = NAMES


def _ci(item, scale=1, digits=5):
    a, b, c = (f"{x*scale:+.{digits}f}" for x in (item["mean"], *item["ci95"]))
    return f"{a} [{b}, {c}]"


def _row(lines, *values):
    lines.append("| " + " | ".join(map(str, values)) + " |")


def _tbl(lines, *headers):
    lines.append("")
    _row(lines, *headers)
    _row(lines, "---", *(["---:"]*(len(headers)-1)))


def _csv(grids):
    """Include each seed exactly once per frame. Frame-level votes repeat."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    cols = ["trial", "is_followup", "snr_db", "image_index", "local_label", "imagenet_id", "seed"]
    writer.writerow(cols + [f"{arm}_{m}" for arm in ARMS for m in NAMES] + ["clip_class_effect"])
    for trial in range(len(grids)):
        for s in SNRS:
            for i, grid in enumerate(grids[trial][s]):
                for j, seed in enumerate(SEEDS):
                    columns = [0, 1, 2+j, 5+j, 8, 9]
                    values = [float(x) for idx in columns for x in grid[idx]]
                    effect = float(grid[5+j, 3])-float(grid[2+j, 3])
                    writer.writerow([trial, int(trial != 0), s, i, i % 10, LABELS[i % 10], seed,
                                     *values, effect])
    return buf.getvalue().encode("utf-8-sig")


def _primary(lines, summary, prefix):
    add = summary["additional"]
    lines.extend(["", "## 加入真实类别后，图像语义相似度改变多少？", "",
                  "同一帧、同一种子下，用有类别恢复的 CLIP 减去无类别恢复的 CLIP。"
                  "先在每张图内平均三个种子与各新增试次，再对 40 张图等权平均。"
                  "方括号为按图配对的逐项 95% 区间。"])
    _tbl(lines, "信噪比", "整包恢复的类别效应", "整包加类别后提高的图", "全票替换的类别效应")
    for s in SNRS:
        effects = add["by_snr"][str(s)]["effects"]
        full = effects["class_effect"][CLIP]
        _row(lines, f"{s} dB", _ci(full), f"{full['improved_images']}/40", _ci(effects["vote_class_effect"][CLIP]))
    inter = add["eight_minus_six"]
    lines.extend(["", f"8 dB 的整包类别效应减去 6 dB 的整包类别效应为 **{_ci(inter['class_effect'][CLIP])}**。"
                  f"全票替换对应的差值为 {_ci(inter['vote_class_effect'][CLIP])}。"
                  "差值为负表示 8 dB 的类别效应更小。",
                  "", f"![新增试次的 CLIP、令牌错误率配对差值与各试次、种子的类别效应]({prefix}_results.svg)"])


def _quality(lines, groups):
    lines.extend(["", "## 与同一帧直接解码相比", "",
                  "整包恢复重建 CRC 标记包中的全部位置。全票替换只在标记范围内且三个种子预测同一 ID 时替换，"
                  "其余位置保留接收值。提供类别的两条路径使用真实标签。"])
    _tbl(lines, "信噪比", "路径", "残余 TER ↓", "PSNR ↑ (dB)", "LPIPS ↓", "CLIP ↑")
    for s in SNRS:
        means = groups[str(s)]["means"]
        for arm in ARMS:
            t, p, l, c = (means[arm][k] for k in NAMES)
            _row(lines, f"{s} dB", TITLES[arm], f"{t:.3%}", f"{p:.3f}", f"{l:.5f}", f"{c:.5f}")
    lines.extend(["", "TER 统计每图 256 个位置中与发送 ID 不同的比例。仅 VQGAN 保留全部发送 ID，仍有量化损失。"
                  "PSNR 使用未裁剪输出，LPIPS 使用 AlexNet，CLIP 使用 ViT-B/32 特征余弦。", "",
                  "下表逐帧减去直接解码。TER、LPIPS 的负差值代表改善，PSNR、CLIP 的正差值代表改善。"])
    _tbl(lines, "信噪比", "路径", "TER 差（百分点）", "PSNR 差 (dB)", "LPIPS 差", "CLIP 差")
    for s in SNRS:
        effects = groups[str(s)]["effects"]
        for arm in ARMS[2:]:
            metrics = effects[arm+"_direct"]
            _row(lines, f"{s} dB", TITLES[arm], _ci(metrics[TER], 100, 3),
                 _ci(metrics[PSNR], 1, 3), _ci(metrics[LPIPS]), _ci(metrics[CLIP]))


def _variation(lines, summary):
    groups = summary["additional"]["by_snr"]
    lines.extend(["", "## 区分信道重复与生成种子", "",
                  "试次改变信道噪声，图像和包顺序固定。每个试次内，三个生成种子共用同一条接收记录。"
                  "以下按试次列出整包恢复的 CLIP 类别效应和有类别路径的基线差值。"])
    _tbl(lines, "试次", "信噪比", "整包类别效应", "整包有类别 − 直接", "全票有类别 − 直接")
    for t in summary["trials"]:
        for s in SNRS:
            effects = summary["by_trial"][str(t)]["by_snr"][str(s)]["effects"]
            _row(lines, t, f"{s} dB", *(f"{effects[k][CLIP]['mean']:+.5f}" for k in
                                       ("class_effect", "supplied_direct", "vote_supplied_direct")))
    lines.extend(["", "按生成种子拆分整包类别效应。最后一列保留全体种子，依次剔除各类别并重算其余九类均值。"])
    _tbl(lines, "信噪比", *[f"种子 {z}" for z in SEEDS], "剔除一类后的范围")
    for s in SNRS:
        g = groups[str(s)]
        a, b = g["effects"]["class_effect"][CLIP]["leave_one_class_out"]
        _row(lines, f"{s} dB", *(f"{g['by_seed'][str(z)]['class_effect'][CLIP]:+.5f}" for z in SEEDS),
             f"{a:+.5f} 至 {b:+.5f}")
    lines.extend(["", "信道波动先在同一图的各试次间计算样本标准差，再对图取平均，"
                  "其中类别效应先对该帧的三个种子取均值。种子波动先在每帧内计算三个配对差的样本标准差，再对帧取平均。"
                  "两项均为描述性统计。"])
    _tbl(lines, "信噪比", "整包类别效应的种子波动", "整包类别效应的信道波动", "直接 TER 的信道波动（百分点）")
    for s in SNRS:
        v = groups[str(s)]["variability"]
        effect = v["class_effect"][CLIP]
        direct = v["direct"][TER]["channel_sd"]
        _row(lines, f"{s} dB", f"{effect['seed_sd']:.5f}",
             "暂不可估" if effect["channel_sd"] is None else f"{effect['channel_sd']:.5f}",
             "暂不可估" if direct is None else f"{direct*100:.3f}")
    if len(summary["trials"]) == 1:
        lines.extend(["", "本次只纳入一个新增试次，无法单独估计跨信道试次的波动。"])


def _reference(lines, summary):
    n = len(summary["trials"])
    lines.extend(["", "## 首次接收与描述性合并", "",
                  "试次 0 来自阶段 84。拟定本轮方案时已看过首次接收结果、信道错误汇总和部分直接解码对照。"
                  f"下表在同图上比较整包恢复的 CLIP 类别效应，最后一列合并首次和新增的全部 {n+1} 次接收，仅供描述。"])
    _tbl(lines, "信噪比", "试次 0", "新增试次均值", "新增均值 − 首次", "含首次的均值")
    for s in SNRS:
        def effect(panel):
            return panel["by_snr"][str(s)]["effects"]["class_effect"][CLIP]
        _row(lines, f"{s} dB", f"{effect(summary['by_trial']['0'])['mean']:+.5f}",
             f"{effect(summary['additional'])['mean']:+.5f}", _ci(effect(summary["additional_minus_trial0"])),
             f"{effect(summary['combined'])['mean']:+.5f}")


def _execution(lines, summary):
    execution = summary.get("execution")
    if execution is None:
        return
    trials = summary["trials"]
    if set(execution) != {str(t) for t in trials}:
        raise ValueError("Expected one execution record per follow-up trial")
    lines.extend(["", "## 模型调用与漏检核验", "",
                  "在每个试次、每档信噪比的首个非空掩码上，用占位标签 0 与 999 核验关闭类别时输出一致。"
                  "调用总数和前向总步数均含额外探针。空掩码直接保留接收结果。"])
    _tbl(lines, "试次", "恢复调用", "直接保留", "探针调用", "调用总数", "无类别步数",
         "有类别步数", "探针步数", "前向总步数", "漏检 ID 数")
    misses = 0
    for t in trials:
        r = execution[str(t)]
        fields = ("fresh_cases", "empty_crc_passthrough", "probe_999_exact", "decoding_calls",
                  "reported_dropped_steps", "reported_conditioned_steps", "probe_steps",
                  "transformer_calls", "crc_missed_input_ids")
        vals = [r[k] for k in fields]
        fresh, empty, probes, calls, a, b, extra, steps, missed = vals
        if (not all(type(z) is int and z >= 0 for z in vals)
                or fresh+empty != 480 or probes != 2 or calls != fresh+probes
                or a != b or steps != a+b+extra or r["retained_unmasked_errors"] != 6*missed):
            raise ValueError(f"Inconsistent generation totals for trial {t}")
        misses += missed
        _row(lines, t, *(f"{z:,}" for z in vals))
    lines.extend(["", f"新增接收帧中，CRC 未标记的错误共 {misses} 个 ID。"
                  "每个漏检位置在六份整包输出及相应的全票结果中均保留原值，并计入 TER。"
                  "发送端参考值仅用于离线核验。"])


def render(summary, prefix):
    n = len(summary["trials"])
    status = "完整结果" if summary["complete"] else "中期结果"
    label = "试次 1" if n == 1 else f"试次 1 至 {n}"
    lines = [f"# TokCom 在 6 和 8 dB 下的配对复现 · 阶段 86 {status}", "",
             f"本报告纳入 **{label}，共 {n}/4 个新增信道试次**。沿用阶段 84 的 40 张 Imagenette 开发图，"
             "每类 4 张，独立图像数保持为 40。以下主分析只使用新增试次，首次接收单独列在后文。", "",
             f"已核验阶段 85 中的 {80*n}/320 帧新增接收记录对应的 {240*n}/960 组生成配对，"
             f"共 {480*n:,}/1,920 份整包输出和 {160*n}/640 份全票结果。全票复用三个种子的预测。"]
    if summary["complete"]:
        lines.extend(["", "## 五次接收的核验范围", "",
                      "同一组图分别在 6 dB、8 dB 下传输五次。每帧使用三个模型种子，"
                      "在相同种子下比较提供和关闭真实类别信息两种条件。全票结果由三份预测合成。"])
        _tbl(lines, "范围", "接收帧", "同种子配对", "模型生成", "全票结果")
        for name, draws in (("首次接收（参考）",1),("四次追加接收（主分析）",4),("合计",5)):
            _row(lines, name, *(f"{draws*k:,}" for k in (80,240,480,160)))
        lines += ["", "图像、信道和模型随机性的统计单位不同。每档信噪比有 200 帧，"
                  "每个种子在该档参与 200 组配对。所有统计均保留原有 40 张开发图的配对关系。"]
    _primary(lines, summary, prefix)
    _quality(lines, summary["additional"]["by_snr"])
    _variation(lines, summary)
    _reference(lines, summary)
    _execution(lines, summary)
    lines += ["", "## 复算范围", "",
              f"- [配对数据]({prefix}_pairs.csv) 含 {240*(n+1):,} 行。筛选 `is_followup=1` 后保留 {240*n} 组新增配对。"
              "试次 0 为首次接收。TER 用 0 到 1 的比例。每帧占三行，直接解码和两条全票路径在三行中重复，"
              "其样本数按试次、图号和信噪比去重。仅 VQGAN 对照按图号去重。",
              "- 在固定的十类中，每类有放回抽四张图，同步保留每张图的全部方法、信噪比、试次及种子。"
              "采用 PCG64，种子 8406，共 20,000 次重采样，取 2.5% 和 97.5% 分位数。区间未经多重比较校正。",
              f"- 复用存储的接收记录，单帧使用 1,664 个前向符号，本次纳入的新增帧共 {80*n*1664:,} 个符号。"
              "未重传，未计真实类别、报头和反馈的开销。",
              "- 本阶段沿用预训练模型，未训练新权重或使用独立测试集。"
              "公开文件可复算已发布评分的统计结果，重新推理仍需原始图像与权重。"]
    return "\n".join(lines)+"\n"


def artifacts(summary, grids):
    """Bind tables and charts to the exact trial, seed and metric grid used in the analysis."""
    expected = aggregate(grids)
    for key, value in expected.items():
        if key not in summary or summary[key] != value:
            raise ValueError("Inconsistent Stage 86 summary field "+key)
    prefix = f"TokCom_stage86_t{len(summary['trials'])}"
    return {
        prefix+"_results.md": render(summary, prefix).encode("utf-8"),
        prefix+"_pairs.csv": _csv(grids),
        prefix+"_results.svg": figure(summary).encode("utf-8"),
    }
