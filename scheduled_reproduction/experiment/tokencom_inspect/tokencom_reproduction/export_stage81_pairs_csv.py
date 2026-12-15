"""Verify and export matched stage81 versus stage80 rows, standard library only.

python export_stage81_pairs_csv.py --evidence evidence --output trials01.csv

The CSV contains three generation seeds per received frame. Each trial covers ten images and two SNRs, or 20 distinct stored receptions.
Use --trials 5 for the full experiment. The default preserves the two-trial export.
Only equality flags and reported image metrics are public. These checks cannot
reconstruct token values or recompute image metrics from the original pixels.
"""
import argparse
import csv
import hashlib
import io
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent.parent
CSV_NAME = "TokCom_stage81_trials01_120_pairs.csv"
STAGE80_FILE = "stage80_public_rows.json"
ARCHIVE_FILE = "stage81_factorial_rows.json"
PINS = {
    STAGE80_FILE: "d54b089f86857eb9259b6b093e11fcac697f2480e2036fe1cdc0823be6656f7f",
    ARCHIVE_FILE: "35ccba1c3d508aa7ac0778beb957538189ff5f988e60836357f0cc20edc7b9f3",
    "stage81_trial1_public_rows.json": "12543b0fe8550341a57569c2d65d0a9ce08e4d026b3d0654e994bb59a0c5e56c",
}
PLAN = {80: "d496eb3217e7290e0e37c067440b972a8ca7987d06551bac96a48b6dfa334c2d",
        81: "a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e"}
SEEDS = (20261124, 20261125, 20261126)
SNRS = (6., 8.)
ARCHIVE_SNRS = (6, 6.5, 7, 7.5, 8, 9)
ALL_BITS = (1 << 256) - 1
TOL = dict(psnr_raw=1e-4, lpips_normalized=1e-5, clip_clipped=1e-5)
ABSENT = "receiver_crc_without_cmi"
SUPPLIED = "receiver_crc_with_cmi"


def check(ok, context):
    if not ok:
        raise ValueError(f"Stage81 pair check failed: {context}")


def evidence_dir():
    for candidate in (ROOT / "runs", ROOT / "evidence", WORKSPACE / "evidence"):
        if (candidate / STAGE80_FILE).is_file():
            return candidate
    return ROOT / "runs"


def load(folder, name):
    data = (folder / name).read_bytes()
    if name in PINS:
        check(hashlib.sha256(data).hexdigest() == PINS[name], f"SHA-256 of {name}")
    return json.loads(data)


def bits(value):
    check(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "256-bit hexadecimal bitmap")
    return int(value, 16)


def stem(snr, image, trial):
    return f"snr{ARCHIVE_SNRS.index(snr)}_image{image:02d}_trial{trial}"


def index_panel(doc, stage, trials):
    check(doc["stage"] == stage and doc["trials"] == list(trials) and doc["seeds"] == list(SEEDS)
          and doc["plan_sha256"] == PLAN[stage], f"stage {stage} scope")
    if stage == 81:
        check(doc["stage80_public_sha256"] == PINS[STAGE80_FILE], "stage80 reference")
    grid = set(product(SNRS, range(10), trials, SEEDS))
    indexed = {}
    for row in doc["rows"]:
        key = tuple(row[n] for n in ("snr_db", "image_index", "trial", "seed"))
        check(key in grid and key not in indexed and all(type(x) is int for x in key[1:]), "duplicate or invalid coordinates")
        check(row["key"] == f"{stem(*key[:3])}_seed{key[3]}", "row key")
        indexed[key] = row
    check(set(indexed) == grid, "missing generation")
    check(set(doc["signals"]) == {stem(*k[:3]) for k in grid}, "reception coverage")
    return indexed


def index_archive(archive):
    check(archive["stage"] == 81 and archive["seed"] == SEEDS[0] and
          tuple(archive["snr_db"]) == ARCHIVE_SNRS and archive["provenance"]["stage81_plan_sha256"] == PLAN[81],
          "historical seed and plan")
    grid = set(product(ARCHIVE_SNRS, range(10), range(5)))
    indexed = {}
    for row in archive["rows"]:
        key = tuple(row[n] for n in ("snr_db", "image_index", "trial"))
        check(key in grid and key not in indexed and row["stem"] == stem(*key), "historical coordinates")
        indexed[key] = row
    check(set(indexed) == grid, "historical coverage")
    return indexed


def validate_score(score, context):
    check(all(type(score[k]) in (int, float) and math.isfinite(score[k]) for k in TOL)
          and score["lpips_normalized"] >= 0 and abs(score["clip_clipped"]) <= 1.000001, context)


def compare_scores(score, archive, context):
    validate_score(archive, context)
    for metric, tol in TOL.items():
        check(abs(score[metric] - archive[metric]) <= tol, f"{context} drift in {metric}")


def validate_row(row, mask, before, first, changed, absent):
    name = row["key"]
    err = bits(row["after_bits"])
    check(not ((err ^ before) & ~mask), f"{name} unmasked edit")
    counts = dict(masked=mask, before=before, after=err, repaired=before & ~err, spoiled=err & ~before,
                  masked_correct=mask & ~err, unmasked_errors=err & ~mask, changed_vs_historical=changed)
    for field, flags in counts.items():
        check(type(row[field]) is int and row[field] == flags.bit_count(), f"{name} {field}")
    check(row["ter_af"] == row["masked_correct"] / 256 and row["after"] == row["before"] -
          row["repaired"] + row["spoiled"], f"{name} error accounting")
    check(row["direct"] == first["direct"], f"{name} direct mismatch")
    check(type(row["steps"]) is int and 0 < row["steps"] <= 32, f"{name} step count")
    validate_score(row["direct"], name)
    validate_score(row["generated"], name)
    if absent:
        probe = (row["image_index"], row["trial"], row["seed"]) == (0, 1, SEEDS[0])
        check(row["dummy_label"] == 0 and row["dropped_steps"] == row["steps"] and
              row["probe_999_exact"] is (True if probe else None), f"{name} class suppression")
    return err


def verify_equalities(edges, context):
    """Per position, equality must be transitive, including equality to the true ID.

    Nodes 0..2 and 3..5 are the three seeds in each arm. Node 6 is ground truth.
    A set bit in an edge means unequal. Non-observed edges are unconstrained.
    """
    same = [[ALL_BITS if i == j else 0 for j in range(7)] for i in range(7)]
    for i, j, diff in edges:
        same[i][j] = same[j][i] = ALL_BITS ^ diff
    for k, i, j in product(range(7), repeat=3):
        same[i][j] |= same[i][k] & same[k][j]
    check(not any(same[i][j] & diff for i, j, diff in edges), f"{context} inconsistent ID equalities")


def metrics(errors, score):
    return dict(residual_ter=errors / 256, psnr_raw=score["psnr_raw"], lpips=score["lpips_normalized"],
                clip=score["clip_clipped"])


def csv_row(a, b, x, y, diff):
    row = {k: a[k] for k in ("snr_db", "image_index", "trial", "seed", "masked")}
    direct = metrics(a["before"], a["direct"])
    absent = metrics(x.bit_count(), a["generated"])
    supplied = metrics(y.bit_count(), b["generated"])
    delta = {k: supplied[k] - absent[k] for k in absent}
    for name, scores in (("direct", direct), ("absent", absent), ("supplied", supplied),
                         ("supplied_minus_absent", delta)):
        row.update({f"{name}_{k}": value for k, value in scores.items()})
    row.update(changed=diff.bit_count(), fixed=(x & ~y).bit_count(), spoiled=(y & ~x).bit_count(),
               changed_both_wrong=(diff & x & y).bit_count())
    check(row["changed"] == row["fixed"] + row["spoiled"] + row["changed_both_wrong"] and
          row["spoiled"] - row["fixed"] == 256 * delta["residual_ter"], "class transition balance")
    return row


def reception(coord, panels, signals, archived):
    st = stem(*coord)
    mask, before = bits(signals[0]["mask"]), bits(signals[0]["before"])
    check(mask and mask.bit_count() % 4 == 0 and mask == bits(signals[1]["mask"]) == bits(archived["mask_crc"])
          and before == bits(signals[1]["before"]) == bits(archived["paths"]["direct"]["after_bits"]),
          f"{st} CRC input")
    first = panels[0][(*coord, SEEDS[0])]
    compare_scores(first["direct"], archived["paths"]["direct"], f"{st} direct")
    edges, errors = [], {}
    for arm, (index, signal, path) in enumerate(zip(panels, signals, (ABSENT, SUPPLIED))):
        offsets = {SEEDS[0]: 0}
        check(set(signal["changed"]) == {f"{a}_vs_{b}" for a, b in combinations(SEEDS, 2)}, f"{st} seed pairs")
        for i, j in combinations(range(3), 2):
            diff = bits(signal["changed"][f"{SEEDS[i]}_vs_{SEEDS[j]}"])
            check(not diff & ~mask, f"{st} seed difference outside mask")
            edges.append((arm * 3 + i, arm * 3 + j, diff))
            if i == 0:
                offsets[SEEDS[j]] = diff
        for i, seed in enumerate(SEEDS):
            item = index[(*coord, seed)]
            err = validate_row(item, mask, before, first, offsets[seed], arm == 0)
            errors[arm, seed] = err
            edges.append((arm * 3 + i, 6, err))
            if i == 0:
                ref = archived["paths"][path]
                check(err == bits(ref["after_bits"]), f"{st} historical residual bitmap")
                compare_scores(item["generated"], ref, f"{st} {path}")
    result = []
    for i, seed in enumerate(SEEDS):
        a, b = (index[(*coord, seed)] for index in panels)
        diff = bits(a["changed_vs_cmi_bits"])
        check(not diff & ~mask and a["steps"] == b["steps"], f"{st} matched class inputs")
        if i == 0:
            check(diff == bits(archived["diffs"]["crc_cmi"]), f"{st} historical class difference")
        edges.append((i, i + 3, diff))
        result.append(csv_row(a, b, errors[0, seed], errors[1, seed], diff))
    verify_equalities(edges, st)
    return result


def build_pairs(absent_by_trial, supplied, archived):
    """The legacy single-block fixture uses trial 1. Exports require a full prefix."""
    order = sorted(absent_by_trial)
    check(order == [1] or (2 <= len(order) <= 5 and order == list(range(len(order)))),
          "expected trials starting at 0 with no gaps")
    old = index_panel(supplied, 80, range(5))
    history = index_archive(archived)
    rows = []
    for trial, doc in sorted(absent_by_trial.items()):
        new = index_panel(doc, 81, [trial])
        for image in range(10):
            per_snr = {}
            for snr in SNRS:
                coord = snr, image, trial
                name = stem(*coord)
                flags = doc["signals"][name], supplied["signals"][name]
                per_snr[snr] = reception(coord, (new, old), flags, history[coord])
            # Preserve the original 60-pair spreadsheet order within each trial.
            rows.extend(per_snr[snr][i] for i, snr in product(range(3), SNRS))
    return rows


def encode_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def export(evidence, output, trials=2):
    check(type(trials) is int and 2 <= trials <= 5, "invalid trial count")
    panels = {i: load(evidence, f"stage81_trial{i}_public_rows.json") for i in range(trials)}
    rows = build_pairs(panels, load(evidence, STAGE80_FILE), load(evidence, ARCHIVE_FILE))
    check(len(rows) == trials * 60, "refusing partial CSV")
    payload = encode_csv(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        tmp.write(payload)
    try:
        os.replace(tmp.name, output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(f"Verified {len(rows)} pairs, {trials*20} receptions, {trials*20} historical seed comparisons.")
    print(f"CSV SHA-256 {hashlib.sha256(payload).hexdigest()}  {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=evidence_dir())
    cli.add_argument("--output", type=Path)
    cli.add_argument("--trials", type=int, choices=range(2, 6), default=2)
    args = cli.parse_args()
    tag = "".join(map(str, range(args.trials)))
    csv_name = f"TokCom_stage81_trials{tag}_{60*args.trials}_pairs.csv"
    export(args.evidence, args.output or WORKSPACE / "outputs" / csv_name, args.trials)
