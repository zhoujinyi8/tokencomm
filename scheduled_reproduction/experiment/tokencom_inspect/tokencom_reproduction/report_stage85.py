"""Stage 85: compare five direct receptions per image with no new generation.

The public replay checks two complete Sionna receipts. It does not import the
neural networks, run the radio simulator or need the private token arrays.
"""
import argparse
from collections import Counter
import csv
from io import StringIO
from itertools import product
import json
from pathlib import Path

import numpy as np

import verify_stage84_controls as ctrl
import verify_stage84_phy as radio84
import verify_stage85_scores as direct85

NAMES, SNRS, DEFAULT = ctrl.NAMES, ctrl.SNRS, ctrl.DEFAULT
TRIALS = (0, 1, 2, 3, 4)
IMAGES = 40
CONTROLS = "45ee45430e3a5b7aba6d958a1c70b9c3a59cb4b84641aa6e80b513a326121279"
FIELDS = ("frames", "positions", "packets", "symbols", "payload_bits", "crc_bits",
          "encoded_bits", "padding_bits", "wire_bits", "before", "crc_masked", "oracle_masked",
          "crc_missed", "crc_intact_positions", "flagged_damaged", "flagged_clean",
          "passed_damaged", "passed_clean")
PARTITION = ("flagged_damaged", "flagged_clean", "passed_damaged", "passed_clean")
METRIC_LABELS = ("残余 TER", "PSNR", "LPIPS", "CLIP")
SUMMARY = "stage85_paired_summary.json"
REPORT = "TokCom_stage85_direct.md"
TABLE = "TokCom_stage85_400_frames.csv"


def require(ok, msg):
    if not ok:
        raise ValueError("Stage85 report: " + msg)


def packet_counts(row):
    """Recount position maps only after the radio audits verify whole packets."""
    err, crc, oracle = (int(direct85.pin(row[k]), 16) for k in ("before_bits", "crc_bits", "oracle_bits"))
    require(row["symbols"] == 1664 and not err & ~oracle, "budget or damaged-packet coverage")
    counts = dict(before=err.bit_count(), crc_masked=crc.bit_count(), oracle_masked=oracle.bit_count(),
                  crc_missed=(err & ~crc).bit_count())
    require(all(type(row[k]) is int and row[k] == v for k, v in counts.items()), "position totals")
    cells = [(crc & oracle).bit_count(), (crc & ~oracle).bit_count(),
             (oracle & ~crc).bit_count(), 256-(crc | oracle).bit_count()]
    require(sum(cells) == 256 and all(n % 4 == 0 for n in cells), "non-packet mask")
    return dict(frames=1, positions=256, packets=64, symbols=row["symbols"], payload_bits=2560,
                crc_bits=704, encoded_bits=6528, padding_bits=128, wire_bits=6656, **counts,
                crc_intact_positions=(crc & ~err).bit_count(), **dict(zip(PARTITION, [v//4 for v in cells])))


def missed_locations(row):
    """Indices in original 16-by-16 order and in the permuted 64-packet send order."""
    i = row["image_index"]
    order = np.random.Generator(np.random.PCG64(radio84.PERMUTATIONS+i)).permutation(256)
    require(ctrl.sha(order.astype("<i8").tobytes()) == row["perm_sha256"], "permutation hash")
    err, crc, oracle = (ctrl.bits(row[k]) for k in ("before_bits","crc_bits","oracle_bits"))
    packet = order.reshape(4, 64)
    damaged = err[packet].any(axis=0)
    flags = crc[packet][0]
    require((crc[packet]==flags).all() and (oracle[packet]==damaged).all(), "whole-packet masks")
    positions = np.flatnonzero(err & ~crc).tolist()
    packets = np.flatnonzero(damaged & ~flags).tolist()
    require(len(positions)==row["crc_missed"], "missed ID count")
    return dict(missed_packet_indices=packets, missed_token_indices=positions)


def check_replay(summary, stage, digest, frames):
    require(summary["stage"] == stage and summary["sionna_receipt_verified"] is True and
            summary["source_phy_sha256"] == digest and summary["frames"] == frames and
            summary["per_packet_seeds"] == frames*64 and summary["symbols"] == frames*1664,
            "verified Sionna replay required for stage "+str(stage))


def noise_seeds(protocol):
    """Independently check all 400 × 64 channel draws and the 40 shuffle seeds."""
    start, spacing, perm = (protocol[k] for k in ("noise_base", "noise_trial_stride", "perm_base"))
    require(start == radio84.NOISE and perm == radio84.PERMUTATIONS and type(spacing) is int and spacing > 0,
            "noise protocol")
    first = {(i,s,t): start+spacing*t+10**6*i+10**4*radio84.SNR_INDEX[s]+1
             for i,s,t in product(range(IMAGES), SNRS, TRIALS)}
    seeds = {n+100*j for n in first.values() for j in range(64)}
    require(len(seeds) == 25600 and seeds.isdisjoint(range(perm, perm+IMAGES)), "seed collision")
    return first


def index(rows):
    expected = set(product(range(IMAGES), SNRS, TRIALS))
    indexed = {}
    for r in rows:
        coord = i,s,t = r["image_index"], r["snr_db"], r["trial"]
        require(all(type(v) is int for v in coord) and coord in expected and coord not in indexed,
                "unexpected or repeated frame")
        require(r["source_stage"] == (84 if t == 0 else 85) and
                r["stem"] == f"im{i:02d}_db{s}" + ("" if t == 0 else f"_t{t}"), "frame origin")
        indexed[coord] = r
    require(set(indexed) == expected, "incomplete five-reception grid")
    return indexed


def totals(rows):
    values = {k: sum(r[k] for r in rows) for k in FIELDS}
    n = len(rows)
    require(n == values["frames"] and n*256 == values["positions"]
            and sum(values[k] for k in PARTITION) == values["packets"] == n*64
            and values["wire_bits"] == 4*values["symbols"] == n*6656
            and values["wire_bits"] == values["encoded_bits"]+values["padding_bits"]
            and values["encoded_bits"] == 2*(values["payload_bits"]+values["crc_bits"]),
            "packet or symbol totals")
    distinct = len({r["rx_sha256"] for r in rows})
    grouped = {}
    for r in rows:
        grouped.setdefault((r["image_index"],r["snr_db"]), set()).add(r["rx_sha256"])
    histogram = Counter(map(len, grouped.values()))
    values.update(distinct_rx_vectors=distinct,
                  distinct_image_rx_pairs=len({(r["image_index"],r["rx_sha256"]) for r in rows}),
                  distinct_phy_archives=len({r["phy_sha256"] for r in rows}),
                  exact_frames=sum(r["before"] == 0 for r in rows),
                  frames_with_missed_damage=sum(r["passed_damaged"] > 0 for r in rows),
                  distinct_rx_per_image_snr={str(k): histogram[k] for k in range(1,6)})
    return values


def crosscheck(rows, replays):
    for stage, result in replays.items():
        for snr in SNRS:
            block = [r for r in rows if r["source_stage"] == stage and r["snr_db"] == snr]
            values = totals(block)
            expected = result["by_snr"][str(snr)]
            require(all(values[k] == expected[k] for k in FIELDS), "radio and score panels differ")


def collect(folder):
    import verify_stage85_phy as radio85
    packet = ctrl.verify(folder)
    require(packet["controls_sha256"] == CONTROLS, "original scores changed")
    baseline = radio84.verify(folder, require_sionna=True)
    added = radio85.verify(folder, require_sionna=True)
    scores = direct85.check(folder)
    panel, panel_pin = direct85.read(folder, "stage85_phy")
    receipt, score_pin = direct85.read(folder, "stage85_scores")
    _, replay_pin = direct85.read(folder, "stage85_sionna_check")
    check_replay(baseline, 84, ctrl.PINS["phy"], 80)
    check_replay(added, 85, panel_pin, 320)
    require(panel["stage84_phy_sha256"] == ctrl.PINS["phy"]
            and panel["stage84_sionna_sha256"] == ctrl.PINS["sionna_check"]
            and receipt["lock"]["phy_manifest_sha256"] == panel_pin, "trial zero ancestry")
    pins = {"stage84_"+name: v for name,v in ctrl.PINS.items()}
    pins.update(stage84_controls=CONTROLS, stage85_phy=panel_pin, stage85_scores=score_pin,
                stage85_sionna_check=replay_pin)
    protocol = panel["protocol"]
    noise = noise_seeds(protocol)
    vq = np.array([packet["scores"][f"im{i:02d}_vq"] for i in range(IMAGES)])
    rows, same_input = [], {}
    for stage, frames in ((84, packet["phy"].values()), (85, panel["rows"])):
        for r in frames:
            i, s, t = r["image_index"], r["snr_db"], r["trial"]
            stem = r["stem"]
            src = packet["images"][i]
            old = packet["phy"][f"im{i:02d}_db{s}"]
            require(all(r[k] == old[k] for k in ("image_sha256","tx_sha256","perm_sha256")),
                    "source or permutation drift "+stem)
            if stage == 84:
                key = stem+"_direct"
                values = dict(zip(NAMES,packet["scores"][key]))
                rec = packet["controls"]["records"][key]
                score_hash = packet["controls"]["case_sha256"][key]
            else:
                values = scores[stem]
                rec = receipt["records"][stem]
                score_hash = receipt["case_sha256"][stem]
            counts = packet_counts(r)
            require(values["residual_ter"]*256 == counts["before"] == rec["errors"], "wrong TER "+stem)
            identity = i, r["rx_sha256"]
            decoded = (rec["score"]["pixel_sha256"], *[values[k] for k in NAMES])
            require(same_input.setdefault(identity, decoded) == decoded, "repeat has different metrics "+stem)
            rows.append(dict(source_stage=stage, stem=stem, image_index=i, label=src["label"],
                             imagenet_id=src["imagenet_id"], snr_db=s, trial=t, perm_seed=protocol["perm_base"]+i,
                             first_packet_noise_seed=noise[i,s,t], **counts, **missed_locations(r), **values,
                             image_sha256=src["image_sha256"], tx_sha256=r["tx_sha256"],
                             rx_sha256=r["rx_sha256"], phy_sha256=r["phy_sha256"], score_receipt_sha256=score_hash))
    grid = index(rows)
    ordered = [grid[c] for c in sorted(grid)]
    crosscheck(ordered, {84:baseline,85:added})
    return ordered, vq, pins, protocol["noise_trial_stride"]


def variability(grid):
    """Within-image sample SD along the five noise draws, separately per metric."""
    require(grid.shape == (IMAGES,5,4) and np.isfinite(grid).all(), "40 by 5 by 4 direct grid")
    sd = grid.std(axis=1, ddof=1)
    spans = grid.max(axis=1)-grid.min(axis=1)
    means = grid.mean(axis=1)
    return {k: dict(mean_sd=float(sd[:,j].mean()), rms_sd=float(np.sqrt((sd[:,j]**2).mean())),
                    median_sd=float(np.median(sd[:,j])), mean_range=float(spans[:,j].mean()),
                    between_image_sd=float(means[:,j].std(ddof=1)), by_image_sd=sd[:,j].tolist())
            for j,k in enumerate(NAMES)}


def aggregate(grid, vq, sample):
    within = variability(grid)
    require(vq.shape == (IMAGES,4) and np.isfinite(vq).all() and np.all(vq[:,0]==0), "VQ grid")
    means = grid.mean(axis=1)
    absolute = ctrl.paired(means,sample)
    for item in absolute.values():
        # Positive or negative against zero is not the relevant performance comparison.
        del item["improved_images"]
    later = grid[:,1:].mean(axis=1)
    return dict(direct=ctrl.labelled(means.mean(axis=0)), direct_estimates=absolute,
                by_trial={str(t):ctrl.labelled(grid[:,t].mean(axis=0)) for t in TRIALS},
                later=ctrl.labelled(later.mean(axis=0)), later_minus_trial0=ctrl.paired(later-grid[:,0],sample),
                direct_minus_vq=ctrl.paired(means-vq,sample), within_image=within), means


def summarize(rows, vq, pins, stride):
    indexed = index(rows)
    full = totals(rows)
    require(full["positions"] == 102400 and full["symbols"] == 665600 and full["packets"] == 25600,
            "full sample budget")
    sample = ctrl.draws()
    groups, per_image = {}, {}
    for s in SNRS:
        group = [r for r in rows if r["snr_db"] == s]
        grid = np.array([[[indexed[i,s,t][k] for k in NAMES] for t in TRIALS] for i in range(IMAGES)])
        stats, per_image[s] = aggregate(grid,vq,sample)
        link = totals(group)
        require(abs(stats["direct"]["residual_ter"]-link["before"]/link["positions"]) < 1e-12,
                "weighted TER")
        stats["link"] = link
        stats["link_by_trial"] = {str(t):totals([r for r in group if r["trial"]==t]) for t in TRIALS}
        groups[str(s)] = stats
    by_stage = {str(stage):totals([r for r in rows if r["source_stage"] == stage]) for stage in (84,85)}
    missed = [{k:r[k] for k in ("stem","snr_db","image_index","trial","before","passed_damaged","crc_missed",
                                "missed_packet_indices","missed_token_indices")} for r in rows if r["crc_missed"]]
    require(len(missed)==full["frames_with_missed_damage"] and
            sum(len(v["missed_packet_indices"]) for v in missed)==full["passed_damaged"] and
            sum(len(v["missed_token_indices"]) for v in missed)==full["crc_missed"], "missed packet accounting")
    return dict(stage=85, complete=True, images=40, classes=10, snr_db=list(SNRS), trials=list(TRIALS),
                physical_receptions=400, reused_receptions=80, new_receptions=320,
                direct_scores=400, new_generations=0, verified_sionna_frames=400, noise_trial_stride=stride,
                input_sha256=pins, totals=full, by_stage=by_stage, by_snr=groups, missed_frames=missed,
                eight_minus_six=ctrl.paired(per_image[8]-per_image[6],sample),
                estimator="Average five receptions per image, then weight 40 images equally. "
                          "20000 paired bootstrap draws stratified by the ten fixed classes, seed 8406. "
                          "Sample SD uses four degrees of freedom within image. Pointwise intervals.",
                limits="Same 40 development images. Channel repetitions are not independent source images "
                       "or generation seeds. No retransmission or new MaskGIT outputs.")


def csv_bytes(rows):
    indexed = index(rows)
    ordered = [indexed[k] for k in sorted(indexed)]
    columns = list(ordered[0])
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in ordered:
        require(set(row) == set(columns), "CSV schema drift")
        writer.writerow({k: json.dumps(v,separators=(",",":")) if isinstance(v,list) else v for k,v in row.items()})
    return buf.getvalue().encode("utf-8-sig")


def number(key, v, signed=False):
    factor = 100 if key == NAMES[0] else 1
    digits = 3 if key in NAMES[:2] else 5
    return format(v*factor, ("+" if signed else "")+"."+str(digits)+"f")


def ci(key, item, delta=True):
    mean, low, high = [number(key,v,delta) for v in [item["mean"],*item["ci95"]]]
    return f"{mean} [{low}, {high}]"


def render(d):
    g = d["by_snr"]
    t = d["totals"]
    delta = d["eight_minus_six"]
    lines = [
        "# TokCom 在 6 dB 与 8 dB 下的五次接收与直接解码", "",
        f"40 张开发图在每档信噪比下各传输 5 次，8 dB 减 6 dB 的平均残余 TER 差为 **{ci(NAMES[0],delta[NAMES[0]])} 个百分点**，"
        f"CLIP 差为 **{ci(NAMES[3],delta[NAMES[3]])}**。方括号表示按图像分层配对抽样的逐项 95% 区间。", "",
        "每次都直接解码收到的 256 个 ID。接收序号 trial 0 沿用阶段 84 的 80 次首传，"
        "trial 1–4 新增 320 次首传。两档合计 400 帧、400 份直接解码评分。"
        "本阶段没有重传，也没有新增 MaskGIT 生成或全票替换。", "",
        "## 按图像合并五次接收", "",
        "| 指标 | 6 dB 均值及区间 | 8 dB 均值及区间 | 8 dB − 6 dB | 改善图数 |",
        "|---|---:|---:|---:|---:|"]
    for k,label in zip(NAMES,METRIC_LABELS):
        a,b = [g[s]["direct_estimates"][k] for s in ("6","8")]
        lines.append(f"| {label} | {ci(k,a,False)} | {ci(k,b,False)} | {ci(k,delta[k])} | "
                     f"{delta[k]['improved_images']}/40 |")
    lines += ["", "TER 均值以百分数表示，所有 TER 差值和标准差以百分点表示。PSNR 单位为 dB。"
              "TER 与 LPIPS 越低越好，PSNR 与 CLIP 越高越好。改善图数按各图五次接收的均值比较，相等不计。"
              "PSNR 使用未裁剪的解码张量，LPIPS 与 CLIP 使用裁剪至 [0, 1] 的图像。", "",
              "## 同一张图换一组信道噪声，结果波动多少", "",
              "同图标准差按五次观测计算，分母为 4。下表对 40 个标准差分别取平均与均方根。"
              "同图极差先逐图取最大值减最小值，再求平均。图间标准差按 40 个五次均值计算，仍含有限次接收的影响。", "",
              "| 信噪比 | 指标 | 同图标准差均值 | 同图标准差均方根 | 同图极差均值 | 图间标准差 | 后四次均值 − 首次 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s,block in g.items():
        for k,label in zip(NAMES,METRIC_LABELS):
            v = block["within_image"][k]
            vals = " | ".join(number(k,v[key]) for key in ("mean_sd","rms_sd","mean_range","between_image_sd"))
            lines.append(f"| {s} dB | {label} | {vals} | {ci(k,block['later_minus_trial0'][k])} |")
    lines += ["", "## 各次接收的直接解码结果", "",
              "| 信噪比 | trial | 残余 TER (%) | PSNR | LPIPS | CLIP | 有错帧 | 漏检包数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s,block in g.items():
        for trial, values in block["by_trial"].items():
            v = block["link_by_trial"][trial]
            vals = " | ".join(number(k,values[k]) for k in NAMES)
            lines.append(f"| {s} dB | {trial} | {vals} | {v['frames']-v['exact_frames']}/40 | {v['passed_damaged']} |")
    lines += ["", "## CRC 标记与实际负载错误", "",
              "每个包有 4 个 ID，任一 ID 与发送端不一致就记为负载有错。"
              "负载正确但被标记的包仍可能有校验位错误。每档统计 200 帧、12,800 包、51,200 个 ID。", "",
              "| 信噪比 | 错 ID | CRC 标记位置 | 标记且负载错 | 标记但负载对 | 通过但负载错 | 通过且负载对 | 漏检 ID |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, block in g.items():
        r = block["link"]
        vals = " | ".join(str(r[k]) for k in ("before","crc_masked",*PARTITION,"crc_missed"))
        lines.append(f"| {s} dB | {vals} |")
    lines += ["", "### 漏检帧明细", "",
              f"共 {t['frames_with_missed_damage']} 帧含漏检，涉及 {t['passed_damaged']} 个包和 {t['crc_missed']} 个错误 ID。"
              "图号、包号及原图 token 位置均从 0 开始编号。包号按发送顺序，位置按还原置乱后的原始顺序。", ""]
    for row in d["missed_frames"]:
        packets = "、".join(map(str,row["missed_packet_indices"]))
        places = "、".join(map(str,row["missed_token_indices"]))
        lines.append(f"- `{row['stem']}` 在 {row['snr_db']} dB 下对应图 {row['image_index']}、trial {row['trial']}。"
                     f"全帧 {row['before']} 个错误 ID，其中 CRC 漏过 {row['passed_damaged']} 个包（包号 {packets}），"
                     f"有 {row['crc_missed']} 个错误 ID 不在标记内（位置 {places}）。")
    lines += ["", "这些漏检只能通过与发送端原始 ID 离线比对确认。接收端仅凭 CRC 标记看不到该包的负载错误。"
              "仅允许修改 CRC 标记位置的恢复算法也无法改动这些位置。"
              "样本中未观察到漏检的条件仍有可能发生漏检。", "",
              "## 帧数、不同向量与符号预算", "",
              "| 来源 | 传输帧 | 不同接收 ID 向量 | 完全正确帧 | 包数 | 前向符号 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, rec in (("阶段 84", d["by_stage"]["84"]), ("阶段 85 新增", d["by_stage"]["85"]),
                       ("6 dB 合并", g["6"]["link"]), ("8 dB 合并", g["8"]["link"]), ("总计", t)):
        lines.append(f"| {label} | {rec['frames']} | {rec['distinct_rx_vectors']} | {rec['exact_frames']} | "
                     f"{rec['packets']:,} | {rec['symbols']:,} |")
    lines += ["", "按整帧收到的 256 个 ID 的哈希去重。不同噪声仍可能得到相同输出，"
              "因此去重计数按各行单独计算。计算统计量时保留所有预定接收次数。"
              f"同一原图和信噪比的 80 组五次接收中，{t['distinct_rx_per_image_snr']['5']} 组得到五个不同向量。", "",
              "每包 40 位负载加 11 位 CRC，卷积编码得到 102 位，补齐 2 位后映射为 26 个 16-QAM 符号。"
              "每帧 64 包，共 1,664 个前向符号。400 帧共 665,600 个符号。"
              "未计报头、反馈、类别信息或额外重传。", "",
              "## 配对方式与适用范围", "",
              "- trial 表示独立设定噪声的接收序号。一张图的发送 ID 和分包置乱固定，每次改变各包的噪声种子。"
              "两档信噪比共享图像，使用不同噪声。阶段 84 的三个生成种子只用于已有的生成比较，未参与本表计数。",
              f"- 噪声种子共有 25,600 个，trial 每增加 1，种子增加 {d['noise_trial_stride']:,}。"
              "逐帧 CSV 记录每帧首包的噪声种子，后续包依次加 100。置乱种子与信道噪声种子互不重叠。",
              "- 先对同图同档五次接收等权平均，再对 40 张图等权平均。每次从 10 个固定类别中分别有放回抽 4 张，"
              "保留同图所有接收与信噪比配对。固定抽样种子 8406，重复 20,000 次，取 2.5% 与 97.5% 分位。"
              "区间未校正多重比较。",
              "- 信道使用 AWGN 仿真。公开复核检查了两个阶段共 400 帧的 Sionna 对照回执、接收 ID 与掩码摘要。"
              "本批仍为同一组 Imagenette 开发图，未增加独立测试图或训练。", "",
              "[查看 400 帧明细 CSV]("+TABLE+")。按 `stem` 查找漏检帧，包号和位置见 "
              "`missed_packet_indices` 与 `missed_token_indices`。"]
    return "\n".join(lines)+"\n"


def stable(value):
    """Record estimates at 12 decimal places to ignore platform-level ULP differences."""
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, float):
        return round(value, 12) or 0.0
    return value


def verify(folder=DEFAULT, write=False):
    folder = Path(folder)
    rows, vq, pins, stride = collect(folder)
    summary = stable(summarize(rows, vq, pins, stride))
    artifacts = {TABLE: csv_bytes(rows), REPORT: render(summary).encode("utf-8")}
    summary["artifacts_sha256"] = {k: ctrl.sha(v) for k, v in artifacts.items()}
    target = folder / SUMMARY
    if write:
        ctrl.write_once(target, summary)
    require(target.read_bytes() == (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode(),
            "paired summary or artifact digests changed")
    return summary, artifacts


def export(out, artifacts):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in artifacts if (out / name).exists()]
    for name in existing:
        require((out / name).read_bytes() == artifacts[name], "refusing to replace " + name)
    for name, payload in artifacts.items():
        target = out / name
        if name not in existing:
            with target.open("xb") as stream:
                stream.write(payload)
        require(target.read_bytes() == payload, "export changed " + name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    cli.add_argument("--write", action="store_true", help="Create the canonical summary if missing.")
    cli.add_argument("--out", type=Path, help="Export verified Markdown and CSV reports.")
    args = cli.parse_args()
    summary, reports = verify(args.evidence, args.write)
    if args.out is not None:
        export(args.out, reports)
    print("Verified stage85 paired summary: 400 direct frames (80 reused, 320 new), 665600 forward symbols")
    print(json.dumps({s: v["direct"] for s,v in summary["by_snr"].items()}, indent=2))
    print(json.dumps(summary["missed_frames"], indent=2))
