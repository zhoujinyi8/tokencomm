"""Rebuild the fixed three-seed unanimity check on subsequent receptions only."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np
import verify_stage81_prefix as p
import verify_stage81_unanimous as dev
from verify_multiseed import NAMES, SEEDS, SNRS, check, paired, values, validate
from verify_stage81_cmi import PLAN, PUBLIC, TOL, digest, load

HERE = Path(__file__).resolve().parent
FOLLOW = "45dc4d961ea62c0ca5351692a752b0439aa8c47080c74a22f636cc170940336a"
SELECT = "c408bfeb9c256b08044c4d9b812da7122fd0e460819101e45e5abf7fb6142c9c"
TER, PSNR, LPIPS, CLIP = NAMES


def settings(t, audit):
    return dict(rule="unanimous", trials=[t], plan_sha256=PLAN, score_lock_sha256=p.SCORE_LOCK,
                runner_sha256=digest(HERE / "score_stage81_vote_block.py"), receiver_sha256=SELECT,
                followup_plan_sha256=FOLLOW, token_audit_sha256=audit)


def cache_digest(row, lock):
    return dev.record_hash(dict(lock_sha256=lock, image_index=row["image_index"], source_sha256=row["source_sha256"],
                                ids_sha256=row["ids_sha256"], psnr_raw=row[PSNR], lpips_normalized=row[LPIPS],
                                clip_clipped=row[CLIP], pixel_sha256=row["pixel_sha256"]))


def check_block(doc, config, image_hashes, votes, pixels):
    t, = config["trials"]
    check(t in (2, 3, 4) and config["rule"] == "unanimous", "wrong follow-up")
    check({k: v for k, v in doc.items() if k != "rows"} == config, "changed settings")
    expected = set(product(SNRS, range(10), [t], dev.ARMS))
    check(len(doc["rows"]) == 40 and expected <= votes.keys(), "expected 40 matched votes")
    out = {}
    lock = dev.record_hash(config)
    for r in doc["rows"]:
        key = dev.coordinate(r)
        check(key in expected and key not in out, "unknown or duplicate vote")
        check(all(r[k] == votes[key][k] for k in dev.VOTE_KEYS), "wrong acceptance or token totals")
        check(all(type(r[k]) is int for k in dev.VOTE_KEYS if k not in ("arm", "rule", "snr_db")), "integer counts")
        check(all(type(r[m]) in (float, int) and math.isfinite(r[m]) for m in NAMES[1:])
              and r[LPIPS] >= 0 and abs(r[CLIP]) <= 1.00001, "invalid image metric")
        check(r["source_sha256"] == image_hashes[key[1]] and
              all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in dev.HASH_KEYS), "score source")
        check(r["cache_sha256"] == cache_digest(r, lock), "score digest")
        old = pixels.setdefault(r["ids_sha256"], r["pixel_sha256"])
        check(old == r["pixel_sha256"], "inconsistent pixels")
        old = pixels.setdefault((r["source_sha256"], r["pixel_sha256"]), r)
        check(all(abs(r[k]-old[k]) <= tol for k, tol in TOL.items()), "inconsistent scores")
        out[key] = r
    check(out.keys() == expected, "missing output")
    return out


def panel_stats(vote, direct, generated, draws):
    check(vote.shape == direct.shape and vote.ndim == 3 and vote.shape[0] == 10 and
          1 <= vote.shape[1] <= 3 and vote.shape[2] == 4 and
          generated.shape == vote.shape[:2] + (3, 4), "image, reception, seed, metric axes")
    check(all(np.isfinite(a).all() for a in (vote, direct, generated)), "nonfinite panel")
    delta = vote - direct
    return dict(unanimous=paired(vote.mean(axis=1), draws), minus_direct=paired(delta.mean(axis=1), draws),
                minus_original=paired((vote - generated.mean(axis=2)).mean(axis=1), draws),
                trial_delta=[paired(delta[:, j], draws) for j in range(vote.shape[1])])


def analyze(folder, n):
    check(n in (3, 4, 5), "expected a nonempty follow-up")
    plan = load(folder / "stage81_unanimous_followup_plan.json", FOLLOW)
    check(digest(HERE / "score_stage81_unanimous.py") == SELECT, "receiver changed")
    trials = list(range(2, n))
    check(plan["development_trials"] == [0, 1] and plan["follow_up_trials"][:n-2] == trials, "reception split")
    ref = p.verify(folder, n)
    controls = dev.analyze(folder)
    votes = [r for s in SNRS for r in ref["by_snr"][str(s)]["seed_consensus"]["rows"]
             if r["trial"] in trials and r["rule"] == "unanimous"]
    by_key = {dev.coordinate(r): r for r in votes}
    check(len(by_key) == len(votes) == len(trials)*40, "duplicate receiver outcome")
    supplied = validate(load(folder / "stage80_public_rows.json", PUBLIC), 80)
    images = {}
    for c in load(folder / "stage81_plan.json", PLAN)["cases"]:
        check(images.setdefault(c["image_index"], c["image_sha256"]) == c["image_sha256"], "image stability")
    pixels, scores, absent = {}, {}, {}
    for t in trials:
        name = f"stage81_trial{t}"
        rows = name + "_public_rows.json"
        absent.update(validate(load(folder / rows, ref["block_sha256"][rows]), 81, [t]))
        config = settings(t, ref["block_sha256"][name + "_token_audit.json"])
        scores.update(check_block(load(folder / (name + "_unanimous_scores.json")), config, images, by_key, pixels))
    draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
    groups = {}
    for s, arm in product(SNRS, dev.ARMS):
        panel = absent if arm == "absent" else supplied
        cur, direct, baseline = [], [], []
        totals = dict.fromkeys(("masked", "accepted", "repaired", "spoiled", "before", "after"), 0)
        for i, t in product(range(10), trials):
            v = scores[s, i, t, arm]
            src = supplied[s, i, t, SEEDS[0]]
            check(v["before"] == src["before"] and v["masked"] == src["masked"], "received input")
            if v["accepted"] == 0:
                check(all(abs(v[k]-src["direct"][k]) <= tol for k, tol in TOL.items()), "untouched input")
            cur.append([v["after"]/256] + [v[k] for k in NAMES[1:]])
            direct.append(values(src, "direct"))
            baseline.append([values(panel[s, i, t, seed], "generated") for seed in SEEDS])
            for k in totals:
                totals[k] += v[k]
        shape = (10, len(trials), 4)
        g = panel_stats(np.array(cur).reshape(shape), np.array(direct).reshape(shape),
                        np.array(baseline).reshape(10, len(trials), 3, 4), draws)
        check(abs(g["minus_direct"][TER]["mean"] - (totals["spoiled"] - totals["repaired"]) /
                  (2560 * len(trials))) < 1e-12, "vote TER")
        g["totals"] = totals
        prior = controls[s, arm]["minus_direct"]
        g["earlier"] = prior
        difference = np.array([np.subtract(g["minus_direct"][m]["by_image"], prior[m]["by_image"])
                               for m in NAMES]).T
        g["change"] = paired(difference, draws)
        groups[s, arm] = g
    return groups


def render(groups, n):
    trials = list(range(2, n))
    caption = "、".join(map(str, trials))
    primary = groups[6, "absent"]
    key = primary["minus_direct"][CLIP]
    effect = dev.interval(CLIP, key, True)
    direction = "区间整体为正" if key["ci95"][0] > 0 else (
        "区间整体为负" if key["ci95"][1] < 0 else "区间包含零，方向尚不确定")
    lines = [
        "# 全票替换能否改善后续接收的图像质量？", "",
        f"**6 dB、无类别条件下，全票替换相对直接解码的 CLIP 差值为 {effect}**，"
        f"{direction}。{key['better_images']}/10 张图的平均差为正。",
        "",
        "接收端只在 CRC 掩码内且三个生成种子给出相同 ID 时替换，其余位置保留接收值。"
        "采用此前固定的规则，选择时不使用发送端 token 真值。有类别组仍需要真实类别。",
        "",
        f"本次只计入接收序号 {caption}，共 {20*len(trials)} 条已存接收记录、{40*len(trials)} 个全票输出。"
        "序号 0 和 1 用于探索规则，在此仅作对照。两部分共用同样的 10 张开发图。"
        "这些输出复用了原有生成结果，不增加主实验的配对数。",
        "",
        "## 6 dB 无类别条件下的逐次结果", "",
        "| 接收序号 | CLIP 差值及 95% 区间 | 提高图数 |", "|---|---:|---:|",
    ]
    for t, v in zip(trials, primary["trial_delta"]):
        lines.append(f"| {t} | {dev.interval(CLIP, v[CLIP], True)} | {v[CLIP]['better_images']}/10 |")
    lines += ["", "## 与前两次接收相比", "",
              "各列先减去同一次接收的直接解码分数。最后一列以同图配对计算两批收益的差。", "",
              "| 信噪比 | 类别 | 前两次 CLIP 差值 | 后续 CLIP 差值 | 后续 − 前两次 |", "|---|---|---:|---:|---:|"]
    names = {"absent": "无", "supplied": "有"}
    for (s, arm), g in groups.items():
        cells = " | ".join(dev.interval(CLIP, g[f][CLIP], True) for f in ("earlier", "minus_direct", "change"))
        lines.append(f"| {s} dB | {names[arm]} | {cells} |")
    lines += ["", "## 后续接收的完整指标", "",
              "原生成基准为同一类别条件下三次生成的指标均值。TER 为相对发送端 256 个 ID 的错误率，均值单位为 %，差值单位为百分点。PSNR 单位为 dB。"]
    for s in SNRS:
        lines += ["", f"### {s} dB", "",
                  "| 类别 | 指标 | 全票均值 | 全票 − 直接 | 全票 − 原生成 |", "|---|---|---:|---:|---:|"]
        for arm, m in product(dev.ARMS, NAMES):
            g = groups[s, arm]
            data = " | ".join(dev.interval(m, g[k][m], k != "unanimous")
                              for k in ("unanimous", "minus_direct", "minus_original"))
            lines.append(f"| {names[arm]} | {dev.LABELS[m]} | {data} |")
    lines += ["", "## 修复与新增错误", "",
              "| 信噪比 | 类别 | 接受位置 / 掩码 | 错变对 | 对变错 |", "|---|---|---:|---:|---:|"]
    for (s, arm), g in groups.items():
        r = g["totals"]
        lines.append(f"| {s} dB | {names[arm]} | {r['accepted']} / {r['masked']} | {r['repaired']} | {r['spoiled']} |")
    lines += ["", "接受位置包括候选恰好与收到的 ID 相同的情况。"
              "各图等权，按图成组配对 bootstrap 20,000 次（种子 7906），方括号为未经多重比较校正的 95% 区间。",
              "", "选择规则时已查看过前两次接收的错误率。后续分析计划是在序号 2 开始生成时记录的，"
              "并非正式预注册。接收记录来自存档，图像并非新的独立测试样本。"
              "未计入类别传输成本和三次生成的计算成本。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=p.DEFAULT)
    cli.add_argument("--out", type=Path, default=Path.cwd())
    cli.add_argument("--trials", type=int, choices=(3, 4, 5), default=5)
    args = cli.parse_args()
    groups = analyze(args.evidence, args.trials)
    tag = "".join(map(str, range(2, args.trials)))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / f"TokCom_stage81_followup_{tag}.md").write_bytes(render(groups, args.trials).encode("utf8"))
    print("Verified follow-up", (args.trials-2)*40, "unanimous outputs")
    print("6 dB class-free CLIP vs direct", dev.interval(CLIP, groups[6, "absent"]["minus_direct"][CLIP], True))
