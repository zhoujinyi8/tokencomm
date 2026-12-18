"""Independently audit the Stage 86 CLIP class contrast from paired CSV files.

From the public snapshot's experiment directory, check the CSV through trial 2 with
python verify_stage86_csv.py --through-trial 2 --evidence ../../../evidence --reports ../../../reports
Read only. No model, inference, score parser or existing report modules required.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

SNR = (6, 8)
SEEDS = (20261124, 20261125, 20261126)
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
METRIC = "clip_clipped"
ARMS = ("vq_only", "direct", "no_class", "supplied", "vote_no_class", "vote_supplied")
METRICS = ("residual_ter", "psnr_raw", "lpips_normalized", METRIC)
HEADER = ("trial is_followup snr_db image_index local_label imagenet_id seed".split()
          + [f"{arm}_{m}" for arm in ARMS for m in METRICS] + ["clip_class_effect"])
IMAGES = range(40)
REPS = 20000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(got, want, key):
    # Reported estimates are rounded to twelve decimal places.
    if isinstance(want, (list, tuple)):
        require(len(got) == len(want), key + " length")
        for i, (a, b) in enumerate(zip(got, want)):
            compare(a, b, f"{key}[{i}]")
    elif want is None:
        require(got is None, key + " must be null")
    else:
        require(type(got) in (float, int) and abs(got - want) <= 5.1e-13,
                f"{key} recorded {got}, recomputed {want}")


def read_pairs(raw, n):
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    require(rows.fieldnames == HEADER, "CSV columns or order")
    data, controls, vq = {}, {}, {}
    expected = set(itertools.product(range(n + 1), SNR, IMAGES, SEEDS))
    for line, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), f"ragged row {line}")
        t, follow, s, i, cls, label, z = (int(row[k]) for k in HEADER[:7])
        key = (t, s, i, z)
        require(key in expected and key not in data, f"unexpected or duplicate {key}")
        require((follow, cls, label) == (int(t > 0), i % 10, LABELS[i % 10]),
                f"trial or label mismatch {key}")
        require(all(math.isfinite(float(row[k])) for k in HEADER[7:]), f"nonfinite {key}")
        # Frame-level controls repeat across seeds, and the VQ image is fixed.
        frame = tuple(float(row[a + "_" + METRIC]) for a in ("direct", "vote_no_class", "vote_supplied"))
        require(controls.setdefault((t, s, i), frame) == frame, f"controls vary by seed {key}")
        q = float(row["vq_only_" + METRIC])
        require(vq.setdefault(i, q) == q, f"VQ varies {key}")
        d = float(row["supplied_" + METRIC]) - float(row["no_class_" + METRIC])
        require(d == float(row["clip_class_effect"]), f"wrong CLIP difference {key}")
        data[key] = d
    require(data.keys() == expected, f"missing {len(expected) - len(data)} paired coordinates")
    return data


def weights():
    # The plan fills the draw stream in rank-major, then class-major order.
    # Build counts per image. Never resample individual seeds or SNRs.
    generator = np.random.Generator(np.random.PCG64(8406))
    rank = generator.integers(4, size=(REPS, 40))
    counts = np.empty((REPS, 40))
    for i in IMAGES:
        counts[:, i] = np.count_nonzero(rank[:, i % 10::10] == i // 10, axis=1)
    require(np.all(counts.reshape(REPS, 4, 10).sum(axis=1) == 4), "bootstrap balance")
    return counts / 40


def interval(w, vals):
    ordered = np.sort(w @ np.asarray(vals, dtype=float))
    def at(p):
        idx = (REPS - 1) * p
        k = int(idx)
        return float(ordered[k] + (idx - k) * (ordered[k + 1] - ordered[k]))
    return [at(.025), at(.975)]


def check_estimate(path, entry, x, w):
    compare(entry["mean"], fmean(x), path + ".mean")
    if w is None:
        return
    ci = interval(w, x)
    compare(entry["ci95"], ci, path + ".ci95")
    by_class = [fmean(x[c::10]) for c in range(10)]
    omit = [fmean(v for i, v in enumerate(x) if i % 10 != c) for c in range(10)]
    compare(entry["by_class"], by_class, path + ".by_class")
    compare(entry["without_class"], omit, path + ".without_class")
    compare(entry["leave_one_class_out"], [min(omit), max(omit)], path + ".leave_one_class_out")
    wins = sum(round(v, 12) > 0 for v in x)
    losses = sum(round(v, 12) < 0 for v in x)
    compare(entry["improved_images"], wins, path + ".improved_images")
    return f"{fmean(x):+.6f} [{ci[0]:+.6f},{ci[1]:+.6f}] W/L/T={wins}/{losses}/{40-wins-losses}"


def audit(data, summary, n, w):
    trials = list(range(1, n + 1))
    for key, expected in dict(stage=86, trials=trials, images=40, planned_trials=4,
                              seeds=list(SEEDS), snr_db=list(SNR), complete=n == 4).items():
        require(summary[key] == expected, "metadata " + key)
    for key, expected in dict(repetitions=REPS, generator="PCG64", seed=8406).items():
        require(summary["bootstrap"][key] == expected, "bootstrap " + key)
    for key, expected in dict(additional_frames=80*n, paired_coordinates=240*n,
                              generated_outputs=480*n, derived_unanimous=160*n,
                              verified_score_receipts=640*n, combined_generations=480*(n+1)).items():
        require(summary["counts"][key] == expected, "counts " + key)

    def panel(name, record, use, sample=None, subtract=False):
        values, results = {}, {}
        for s in SNR:
            tag = f"{name}.{s}"
            group = record["by_snr"][str(s)]
            # Each contrast is formed on matched coordinates before averaging.
            paired = {(i, z): fmean(data[t, s, i, z] - (data[0, s, i, z] if subtract else 0)
                                    for t in use) for i in IMAGES for z in SEEDS}
            x = [fmean(paired[i, z] for z in SEEDS) for i in IMAGES]
            values[s] = x
            seeds = [fmean(paired[i, z] for i in IMAGES) for z in SEEDS]
            for z, effect in zip(SEEDS, seeds):
                compare(group["by_seed"][str(z)]["class_effect"][METRIC], effect, f"{tag}.{z}")
            if sample is not None and not subtract:
                var = group["variability"]["class_effect"][METRIC]
                within = fmean(stdev(data[t, s, i, z] for z in SEEDS) for t in use for i in IMAGES)
                across = (fmean(stdev(fmean(data[t, s, i, z] for z in SEEDS) for t in use)
                               for i in IMAGES) if len(use) > 1 else None)
                compare(var["seed_sd"], within, tag + ".seed_sd")
                compare(var["channel_sd"], across, tag + ".channel_sd")
            estimate = check_estimate(tag, group["effects"]["class_effect"][METRIC], x, sample)
            results[s] = (estimate, seeds, fmean(x))
        delta = [values[8][i] - values[6][i] for i in IMAGES]
        interaction = check_estimate(name + ".8-6", record["eight_minus_six"]["class_effect"][METRIC],
                                     delta, sample)
        return results, interaction

    initial, _ = panel("t0", summary["by_trial"]["0"], [0])
    for t in trials:
        panel(f"t{t}", summary["by_trial"][str(t)], [t])
    panel("pooled", summary["combined"], [0] + trials, w)
    current, contrast = panel("followup", summary["additional"], trials, w)
    change, _ = panel("vs_t0", summary["additional_minus_trial0"], trials, w, True)
    lines = [f"t1..{n}: {len(data)} pairs incl. t0, {n*240} follow-up, 40 images, {REPS} bootstraps"]
    for s in SNR:
        seeds = "/".join(f"{v:+.6f}" for v in current[s][1])
        lines.append(f"{s} dB {current[s][0]} seeds={seeds} t0={initial[s][2]:+.6f} change={change[s][0]}")
    return lines + ["8-6 dB " + contrast]


def consistency(data, n):
    """Descriptive count across channel draws, after averaging within images."""
    for s in SNR:
        win = tie = loss = mixed = 0
        for i in IMAGES:
            means = [round(fmean(data[t, s, i, z] for z in SEEDS), 12) for t in range(n+1)]
            if min(means) > 0:
                win += 1
            elif max(means) < 0:
                loss += 1
            elif 0 in means:
                tie += 1
            else:
                mixed += 1
        require(win+tie+loss+mixed == 40, "direction counts")
        print(f"{s} dB including reference t0: always positive {win}, always negative {loss}, "
              f"at least one tie {tie}, mixed without ties {mixed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--through-trial", type=int, choices=range(1, 5), required=True)
    args = parser.parse_args()
    n = args.through_trial
    summary = json.loads((args.evidence / f"stage86_t{n}_paired_summary.json").read_bytes())
    csvfile = args.reports / f"TokCom_stage86_t{n}_pairs.csv"
    raw = csvfile.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == summary["artifacts_sha256"][csvfile.name], "CSV SHA-256")
    data = read_pairs(raw, n)
    print(*audit(data, summary, n, weights()), sep="\n")
    consistency(data, n)
    print(f"Verified independent stage86 CSV through trial {n} on 40 paired images.")


if __name__ == "__main__":
    main()
