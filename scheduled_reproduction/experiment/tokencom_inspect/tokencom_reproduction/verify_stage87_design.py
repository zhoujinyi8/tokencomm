"""Reconstruct the Stage 87 control index and quantify the mask-only contrast.

Uses only the Python standard library and immutable public evidence. This is
an offline workload and token-accounting audit. It neither generates token IDs
nor estimates image quality. See verify_tokcom_mask_gap for the complementary
packet permutation and damaged-packet membership checks on the same PHY inputs.
"""
import argparse
from bisect import bisect_left
import csv
from hashlib import sha256
from io import StringIO
from itertools import accumulate, product
import json
import math
from pathlib import Path
import re

TRIALS = (1, 2, 3, 4, 0)
SNRS = (6, 8)
SEEDS = (20261124, 20261125, 20261126)
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
INDEX_HASH = "b3b41586ecca31c54160598674969b96e75ca38dbd66d2f260f94d80fbd41dfc"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def steps(masked):
    """Offline copy of the 32-step allocation from verify_stage84_generation."""
    require(type(masked) is int and 0 <= masked <= 256, "mask size")
    weights = [math.acos(1-i/31) for i in range(32)]
    sizes = [max(1, round(256*x/sum(weights))) for x in weights]
    sizes[-1] += 256 - sum(sizes)
    return bisect_left(tuple(accumulate(sizes)), masked) + 1 if masked else 0


def masks(row):
    for name in ("before_bits", "crc_bits", "oracle_bits"):
        require(re.fullmatch("[0-9a-f]{64}", row[name]), "invalid 256-position bitmap")
    errors, crc, oracle = [int(row[k + "_bits"], 16) for k in ("before", "crc", "oracle")]
    c, o, b = crc.bit_count(), oracle.bit_count(), errors.bit_count()
    require(c == row["crc_masked"] and o == row["oracle_masked"] and b == row["before"]
            and (errors & ~crc).bit_count() == row["crc_missed"], "mask counts")
    require(not errors & ~oracle and c > 0 and o > 0 and crc != oracle, "wrong offline mask")
    require(all(bits.bit_count() % 4 == 0 for bits in (crc, oracle, crc & oracle)),
            "wrong packet size")
    return dict(before=b, crc_missed=row["crc_missed"], crc_tokens=c, oracle_tokens=o,
                removed=(crc & ~oracle).bit_count(), added=(oracle & ~crc).bit_count(),
                crc_selected_intact=(crc & ~errors).bit_count(),
                oracle_selected_intact=(oracle & ~errors).bit_count(),
                oracle_steps_projected=steps(o))


def check_case(frame, gen, score, seed, lock, counts):
    t, db, i = (frame[k] for k in ("trial", "snr_db", "image_index"))
    stem = frame["stem"]
    key = f"{stem}_seed{seed}_c1"
    label = LABELS[i % 10]
    meta = score if t else score["score"]
    require(key == gen["key"] == score["key"] and gen["seed"] == seed and
            gen["class_mode"] == 1 and gen["provided_label"] == label == gen["imagenet_id"] and
            gen["path"] == "receiver_crc_with_cmi" and gen["stem"] == stem and
            gen.get("trial", 0) == t and gen["snr_db"] == db and gen["image_index"] == i,
            "wrong pairing " + key)
    require(gen["phy_sha256"] == frame["phy_sha256"] and gen["image_sha256"] ==
            meta["source_sha256"] == frame["image_sha256"] and score["role"] == "generated" and
            meta["lock_sha256"] == lock and meta["ids_sha256"] == gen["ids_sha256"] and
            score["errors"] == gen["after"], "score lineage " + key)
    require(counts["crc_tokens"] == gen["masked"] and counts["before"] == gen["before"]
            and steps(gen["masked"]) == gen["steps"] and gen["unmasked_errors"] == counts["crc_missed"]
            and gen["before"] - gen["repaired"] + gen["spoiled"] == gen["after"]
            and 0 <= gen["repaired"] <= counts["before"] - counts["crc_missed"]
            and 0 <= gen["spoiled"] <= counts["crc_selected_intact"], "CRC receipt " + key)
    return dict(stem=stem, image_index=i, trial=t, snr_db=db, seed=seed, supplied_label=label,
                phy_sha256=frame["phy_sha256"], crc_ids_sha256=gen["ids_sha256"],
                crc_steps=gen["steps"], crc_tokens=counts["crc_tokens"],
                oracle_tokens=counts["oracle_tokens"])


def reconstruct(root):
    """Rebuild the original local control index byte-for-byte from its public inputs."""
    pins, frames, images, controls, records = {}, {}, {}, {}, []

    def read(name):
        path = Path(root) / (name + ".json")
        raw = path.read_bytes()
        pins[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)

    for name, count in (("stage84_phy", 80), ("stage85_phy", 320)):
        phy = read(name)
        require(phy["complete"] and phy["all_checks_passed"] and len(phy["rows"]) == count, name)
        for frame in phy["rows"]:
            stem = frame["stem"]
            require(stem not in frames and (count == 80) == (frame["trial"] == 0), "duplicate or misplaced frame")
            frames[stem] = frame
    for t in TRIALS:
        run = f"stage86_t{t}" if t else "stage84"
        public = read(run + "_public_rows")
        scores = read(run + "_score_rows")["scores"]
        lock = run[:7] + "_score_lock"
        if lock + ".json" not in pins:
            read(lock)
        require(len(public["frames"]) == 80 and
                public["score_rows_sha256"] == pins[run + "_score_rows.json"], "score document")
        for i, db in product(range(40), SNRS):
            stem = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "")
            frame = frames[stem]
            identity = (frame["image_sha256"], frame["tx_sha256"])
            require((frame["trial"], frame["image_index"], frame["snr_db"]) == (t, i, db) and
                    images.setdefault(i, identity) == identity, "cross-trial image mismatch")
            counts = masks(frame)
            for seed in SEEDS:
                key = f"{stem}_seed{seed}_c1"
                gen = public["frames"][stem]["generated"][key]
                controls[key] = check_case(frame, gen, scores[key], seed, pins[lock + ".json"], counts)
                records.append(dict(key=key, trial=t, is_followup=int(t != 0), image_index=i, snr_db=db,
                                    seed=seed, supplied_label=gen["provided_label"], **counts,
                                    crc_steps_observed=gen["steps"], crc_after_observed=gen["after"],
                                    crc_ids_sha256=gen["ids_sha256"], phy_sha256=frame["phy_sha256"]))
    require(len({x[0] for x in images.values()}) == 40 and len(controls) == 1200, "coverage")
    index = dict(purpose="CRC controls only. No alternate-mask inferences or scores.",
                 inputs_sha256=pins, count=len(controls), controls=controls)
    raw = (json.dumps(index, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
    require(sha256(raw).hexdigest() == INDEX_HASH, "CRC control index differs from frozen digest")
    return raw, records


def rebuild_index(root):
    return reconstruct(root)[0]


def summarize(rows):
    """Each reception has three CRC controls but a single physical token mask."""
    groups = {}
    for row in rows:
        group = groups.setdefault((row["trial"], row["image_index"], row["snr_db"]), {})
        require(row["seed"] in SEEDS and row["seed"] not in group, "duplicate or unknown seed")
        group[row["seed"]] = row
    frames = []
    for group in groups.values():
        require(len(group) == 3, "incomplete triplet")
        ref = group[SEEDS[0]]
        for r in group.values():
            require(all(r[k] == ref[k] for k in ("before", "crc_missed", "crc_tokens", "oracle_tokens",
                    "removed", "added", "oracle_selected_intact", "crc_selected_intact",
                    "crc_steps_observed", "oracle_steps_projected", "phy_sha256")), "seed mismatch")
        frames.append(ref)
    require(frames, "no frames")
    summary = {k: sum(r[k] for r in frames) for k in ("before", "crc_missed", "crc_tokens", "oracle_tokens",
               "removed", "added", "oracle_selected_intact", "crc_selected_intact")}
    summary.update(frames=len(frames), pairs=len(rows), crc_steps=sum(r["crc_steps_observed"] for r in rows),
                   projected_steps=sum(r["oracle_steps_projected"] for r in rows),
                   fewer=sum(r["oracle_steps_projected"] < r["crc_steps_observed"] for r in frames),
                   equal=sum(r["oracle_steps_projected"] == r["crc_steps_observed"] for r in frames))
    return summary

def render(rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    total = summarize(rows)

    def sample(trials, db):
        return summarize([r for r in rows if r["trial"] in trials and r["snr_db"] == db])

    note = [
        "# 阶段 87 · 更换错包定位后，模型需要处理多少位置？", "",
        "本次从公开记录重建 40 张 Imagenette 开发图的配对清单。每张图在 6 dB 和 8 dB 下各接收 5 次，"
        "每帧保留 3 个有真实类别标签的模型种子（20261124、20261125、20261126）。"
        f"共 {total['frames']:,} 帧，{total['pairs']:,} 份已生成的 CRC 对照。"
        "真值掩码需要发送端参考，只能用于离线诊断。此报告没有新增模型推理或图像评分。", "",
        "## 计算量预算", "",
        f"同一批带类别的 CRC 生成记录合计 {total['crc_steps']:,} 步。"
        f"按原有调度，更换掩码后预计需 {total['projected_steps']:,} 步，"
        f"减少 {1-total['projected_steps']/total['crc_steps']:.2%}。"
        f"预计步数下降、持平、上升的帧数分别为 {total['fewer']}、{total['equal']}、"
        f"{total['frames']-total['fewer']-total['equal']}。"
        "每帧的三个种子分别计入步数。该估算没有计入模型加载、图像评分和数据读写，不能等同于耗时降幅。", "",
        "| 范围 | 信噪比 | 接收帧 | 配对数 | CRC 实测步数 | 真值预计步数 | 预计减少 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    groups = [("追加 1–4", TRIALS[:4]), ("首次 0", (0,)), ("全部 5 次", TRIALS)]
    for name, trials in groups:
        for db in SNRS:
            q = sample(trials, db)
            note.append(f"| {name} | {db} dB | {q['frames']} | {q['pairs']:,} | {q['crc_steps']:,} | "
                        f"{q['projected_steps']:,} | {1-q['projected_steps']/q['crc_steps']:.2%} |")
    note += ["", "阶段 84 的首次接收保留作描述参考。主要分析固定使用阶段 85 的四次追加接收。"
             "合计仅用于核对规模。两个组都沿用 1,664 个前向符号的接收帧，未计入类别信息、包头或反馈。"
             "真值错包位置的获得也不计入传输预算。", "",
             "## 哪些位置会改变处理方式？", "",
             "每帧有 256 个令牌，按 64 个包传输。CRC 选择校验失败的包，真值掩码选择至少一个令牌错误的包。"
             "下表每个接收位置只计一次，移除和新增均从 CRC 切换到真值掩码的方向计算。"
             "选中位置意味着模型要为其给出预测，不能据此断言它会被改错。", "",
             "| 信噪比 | CRC 选中 | 移除 | 新增 | 真值选中 | 其中接收错误 | 其中原本正确 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for db in SNRS:
        q = sample(TRIALS, db)
        note.append(f"| {db} dB | {q['crc_tokens']:,} | {q['removed']:,} | {q['added']:,} | "
                    f"{q['oracle_tokens']:,} | {q['before']:,} | {q['oracle_selected_intact']:,} |")
    note += ["", "6 dB 有一个包包含两个错误令牌但通过了 CRC。采用真值掩码时，这个包的四个位置全部加入。"
             "因此，真实错包掩码无法通过单纯删减 CRC 标记得到。", "",
             "## 令牌准确率达到多少，才能追平直接解码？", "",
             "设某组真值掩码共选中 M 个位置，接收错误共 E 个。所有接收错误都在掩码内。"
             "若保持未选位置不变，模型至少需要在选中位置预测正确 M−E 个令牌，才能使残余错误数不超过 E。"
             "下表给出合并位置后的最低正确率 (M−E)/M。三个种子均重复计数时分子分母同乘 3。"
             "该门槛针对整组残余令牌错误率，不能推出 CLIP、LPIPS 或单张图的表现。", "",
             "| 范围 | 信噪比 | 真值掩码内需正确的比例 | CRC 所选位置原本正确的比例 |",
             "|---|---:|---:|---:|"]
    for name, trials in groups:
        for db in SNRS:
            q = sample(trials, db)
            note.append(f"| {name} | {db} dB | {q['oracle_selected_intact']/q['oracle_tokens']:.2%} | "
                        f"{q['crc_selected_intact']/q['crc_tokens']:.2%} |")
    note += ["", "## 按预定顺序分批运行的预算", "",
             "| 试次 | 信噪比 | 帧数 | 模型生成数（计划） | 选中位置 × 3 种子 | 预计迭代步数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for t, db in product(TRIALS, SNRS):
        q = sample((t,), db)
        note.append(f"| {t} | {db} dB | {q['frames']} | {q['pairs']} | {3*q['oracle_tokens']:,} | "
                    f"{q['projected_steps']:,} |")
    note += ["", "## 如何复核", "",
             "1. [配对明细 CSV](TokCom_stage87_design.csv) 的每行对应一帧与一个种子的组合。"
             "统计帧数或位置数时，仅取一个种子。计算模型总步数时，按全部行求和。",
             "2. 使用阶段 84 的 32 步 arccos 调度，将累计预测位置首次覆盖掩码的步数作为预计迭代次数。"
             "用每一条有类别 CRC 记录验证该算法后，再对同一帧的真值掩码计算预计步数。",
             "3. CRC 来源、生成种子、解码令牌和评分对应关系均通过公开文件和原索引摘要核对。"
             "本检查没有读取本地模型权重、原始图像和令牌数组。"
             "包排列和错包成员检查另见[掩码核验](TokCom_mask_gap.md)。", "",
             f"重建的 CRC 索引 SHA-256 为 `{INDEX_HASH}`。", ""]
    return "\n".join(note).encode(), out.getvalue().encode("utf-8-sig")


def ensure(path, raw):
    if path.exists():
        require(path.read_bytes() == raw, "existing file differs " + str(path))
    else:
        with path.open("xb") as f:
            f.write(raw)
    require(path.read_bytes() == raw, "readback mismatch " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--write-index", action="store_true", help="Also save the canonical CRC control index.")
    args = parser.parse_args()
    raw, records = reconstruct(args.evidence)
    md, table = render(records)
    path = args.evidence / "stage87_crc_controls.json"
    if path.exists() or args.write_index:
        ensure(path, raw)
    args.out.mkdir(parents=True, exist_ok=True)
    ensure(args.out / "TokCom_stage87_design.md", md)
    ensure(args.out / "TokCom_stage87_design.csv", table)
    result = summarize(records)
    print("Verified stage87 design:", result["pairs"], "CRC controls,", result["frames"],
          "frames,", result["crc_steps"], "observed CRC steps,", result["projected_steps"],
          "projected offline steps.")
    print("CRC index SHA-256", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
