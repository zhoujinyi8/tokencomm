"""Replay the full 2 x 2 packet-mask and class comparison with public evidence only.

Interaction = (oracle with class - oracle without class) - (CRC with class - CRC without class).
One direct control per reception is shared by all four generation conditions.
"""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from verify_multiseed import (MASK, NAMES, SEEDS, SNRS, bits, check, compare, label, paired,
                               stem, validate, values)
from verify_stage81_cmi import BASE, PUBLIC, TOL
import verify_stage82_public as prev

DEFAULT = prev.DEFAULT
TRIALS = list(range(5))
D = "direct"
C0, O0 = prev.CRC, prev.ORACLE
C1, O1 = "receiver_crc_with_cmi", "oracle_with_cmi"
ARMS = (C0, C1, O0, O1)
STAGES = {C0: 81, C1: 80, O0: 82, O1: 83}
CONTRASTS = {"crc_cmi": (C0, C1), "oracle_cmi": (O0, O1),
             "mask_without": (C0, O0), "mask_with": (C1, O1)}
LABELS = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
AUDIT80 = "e79e02bf2ce080a5f2ada54b218e339400202d4430c731c3e5b41e7cfe1549e8"
SCORE80 = "4e706892028e8d7ea6a76ea71e2b04e728bad64312c0dc332ff47b8734547650"
PLAN83 = "3f381722b784d94a42d8fb569878ecc933e55b1598e19c217bae314fb5df1dde"
RUNNER83 = "138b585149706aaca652b42dc7be6d8a19bed738b99451bede31b00d563b4a73"
ROW_KEYS = ("key", "image_index", "snr_db", "trial", "seed", *prev.COUNTS, "ter_af", "steps", "dropped_steps",
            "changed_vs_historical", "conditioned_steps", "provided_label", "class_mode", "path")
FLAGS = ("after_bits", "changed_vs_crc_with_bits", "changed_vs_oracle_without_bits",
         "changed_crc_with_vs_rx_bits", "changed_oracle_with_vs_rx_bits")


def check_plan(plan, parent):
    check(plan["stage"] == 83 and plan["path"] == O1 and plan["class_mode"] == 1
          and plan["dummy_label"] is None and plan["probe_count"] == 0
          and plan["mask_field"] == "oracle_token_mask" and plan["class_labels"] == LABELS
          and plan["new_generations"] == plan["expected_cases"] == 300, "condition or labels")
    check(plan["stage82_plan_sha256"] == prev.PLAN82 and plan["stage82_runner_sha256"] == parent["runner_sha256"],
          "wrong stage82 lineage")
    check(all(plan[k] == parent[k] for k in ("cases", "images", "trials", "trial_order", "snr_db", "seeds",
              "generation_parameters", "weights", "threads", "author_source_sha256", "source_sha256")),
          "different experiment grid")
    bits(plan["label_source_sha256"])
    check(plan["runner_sha256"] == RUNNER83, "stage83 runner hash")


def evidence(folder):
    previous = prev.verify(folder)
    pins = dict(previous["input_sha256"], stage82_public_rows=previous["public_rows_sha256"],
                stage80_public_rows=PUBLIC, stage80_token_audit=AUDIT80, stage80_score_summary=SCORE80)
    docs = {name: prev.read(folder/(name+".json"), pin)[0] for name, pin in pins.items()}
    pins["stage80_plan"] = BASE
    pins["stage80_score_lock"] = docs["stage80_score_summary"]["score_lock_sha256"]
    for name in ("stage80_plan", "stage80_score_lock"):
        docs[name], _ = prev.read(folder / (name + ".json"), pins[name])
    check(docs["stage80_plan"]["cases"] == docs["stage82_plan"]["cases"]
          and docs["stage80_score_lock"]["plan_sha256"] == BASE, "stage80 receipt provenance")
    for suffix in ("plan", "token_audit", "score_lock", "score_summary"):
        name = "stage83_"+suffix
        docs[name], pins[name] = prev.read(folder/(name+".json"), PLAN83 if suffix == "plan" else None)
    plan, audit = docs["stage83_plan"], docs["stage83_token_audit"]
    check_plan(plan, docs["stage82_plan"])
    lock, score = docs["stage83_score_lock"], docs["stage83_score_summary"]
    check(lock == dict(docs["stage82_score_lock"], stage=83, path=O1, class_mode=1,
                       plan_sha256=pins["stage83_plan"]), "score convention changed")
    keys = {r["key"] for r in plan["cases"]}
    for d in (score, audit):
        check(d["stage"] == 83 and d["plan_sha256"] == pins["stage83_plan"] and d["complete"], "receipt lineage")
        for digest in d["case_sha256"].values():
            bits(digest)
    check(score["path"] == O1 and score["class_mode"] == 1 and score["score_lock_sha256"] == pins["stage83_score_lock"]
          and score["source_receptions"] == score["stage62_seed_exact_ids"] == 100
          and score["fresh_cases"] == score["cases"] == 300 and score["reused_generation_scores_from_other_stages"] == 0
          and set(score["case_sha256"]) == {k+".json" for k in keys}, "score coverage")
    check(audit["all_checks_passed"] and audit["unmasked_edits"] == 0 and audit["completed_cases"] == 300
          and audit["historical_baseline"]["exact_frames"] == 100 and audit["historical_baseline"]["path"] == O1
          and set(audit["case_sha256"]) == keys, "incomplete generation audit")
    check(audit["reported_dropped_steps"] == 0 and audit["reported_probe_999_exact"] == 0
          and audit["class_labels"] == LABELS and audit["label_source_sha256"] == plan["label_source_sha256"]
          and audit["stage82_plan_sha256"] == prev.PLAN82 and audit["stage82_audit_sha256"] == pins["stage82_token_audit"]
          and audit["paired_stage80_cases"] == audit["paired_stage82_cases"] == 300
          and audit["matched_historical_ids"] == 25600 and audit["deployable_receiver"] is False, "class audit lineage")
    docs["stage82_paired_summary"] = previous
    return docs, pins


def score_receipt(case, arm, row, base, hashes, original, received, history, pins, generation_hash):
    """Rebuild stage80 and stage83 JSON score bytes, with their respective cache conventions."""
    stage = STAGES[arm]
    check(stage in (80, 83), "unexpected supplied arm")
    tag = f"stage{stage}_"
    lock = pins[tag+"score_lock"]
    image = case["image_sha256"]

    def cache(ids, metrics, control=None):
        required = set(prev.HASHES)
        if control == D and stage == 83:
            required.add("stage80_cache_sha256")
        allowed = required | ({"stage79_cache_sha256"} if stage == 80 else set())
        check(required <= set(ids) <= allowed, "cache fields")
        for h in ids.values():
            bits(h)
        data = dict(lock_sha256=lock, image_index=case["image_index"], source_sha256=image, ids_sha256=ids["ids_sha256"])
        for key in ("stage79_cache_sha256", "stage80_cache_sha256"):
            if key in ids:
                data[key] = ids[key]
        data.update({m: metrics[m] for m in NAMES[1:]})
        data["pixel_sha256"] = ids["pixel_sha256"]
        data["cache_sha256"] = prev.record_hash(data)
        if control:
            data["absolute_drift"] = {m: abs(data[m]-history["paths"][control][m]) for m in NAMES[1:]}
        return data

    direct = cache(received, row[D], D)
    generated = cache(hashes, row["generated"])
    reference = cache(original, base["generated"], arm)
    result = dict(**{k: case[k] for k in prev.COORD}, plan_sha256=pins[tag+"plan"],
                  ids_sha256=generated["ids_sha256"], source_sha256=image,
                  generation_receipt_sha256=generation_hash, stage62_receipt_sha256=case["reference_sha256"],
                  score_lock_sha256=lock, direct=direct)
    if stage == 80:
        result[arm] = reference
    result.update(generated=generated, changed_ids_vs_stage62=row["changed_vs_historical"],
                  direct_token_errors=row["before"], generated_token_errors=row["after"])
    if stage == 83:
        result[arm] = reference
        result.update(origin="fresh", path=arm, class_mode=1)
    else:
        result["origin"] = "stage79" if case["trial"] == 1 else "fresh"
    return prev.record_hash(result), direct["cache_sha256"]


def check_edges(edges):
    # At each of 256 positions TX, RX and 4 arms x 3 seeds must admit a consistent equality relation.
    matrix = [[MASK if i == j else 0 for j in range(14)] for i in range(14)]
    for i, j, differing in edges:
        matrix[i][j] |= MASK ^ differing
        matrix[j][i] = matrix[i][j]
    for k, via in enumerate(matrix):
        for row in matrix:
            if row[k]:
                for j in range(14):
                    row[j] |= row[k] & via[j]
    check(all(not (matrix[i][j] & differing) for i, j, differing in edges), "inconsistent ID equality")


def check_class(case, row):
    check(row["provided_label"] == LABELS[case["image_index"]] and row["class_mode"] == 1
          and row["path"] == O1 and row["steps"] == row["conditioned_steps"] > 0
          and row["dropped_steps"] == 0, "incorrect class conditioning")


def contrast(grid):
    """All deltas are formed before averaging over the three fixed seeds or five receptions."""
    out = {name: grid[b]-grid[a] for name, (a, b) in CONTRASTS.items()}
    out["interaction"] = out["oracle_cmi"] - out["crc_cmi"]
    check(np.allclose(out["interaction"], out["mask_with"]-out["mask_without"], rtol=0, atol=1e-12),
          "difference in differences")
    for label_, arm in (("crc_unconditional", C0), ("crc_supplied", C1),
                        ("oracle_unconditional", O0), ("oracle_supplied", O1)):
        out[label_+"_vs_direct"] = grid[arm]-grid[D]
    return out


def estimate(grid, draws):
    check(set(grid) == {D, *ARMS} and all(v.shape == (10, 5, 3, 4) and np.isfinite(v).all()
                                           for v in grid.values()), "incomplete fixed grid")
    check(np.array_equal(grid[D], np.repeat(grid[D][:, :, :1, :], 3, axis=2)), "unpaired direct")
    deltas = contrast(grid)
    by_image = {k: v.mean(axis=(1, 2)) for k, v in deltas.items()}
    results = dict(means={k: label(v.mean(axis=(0, 1, 2))) for k, v in grid.items()},
                   effects={k: paired(v, draws) for k, v in by_image.items()},
                   by_seed={str(z): {k: label(v[:, :, j].mean(axis=(0, 1))) for k, v in deltas.items()}
                            for j, z in enumerate(SEEDS)},
                   by_trial={str(t): {k: label(v[:, t].mean(axis=(0, 1))) for k, v in deltas.items()} for t in TRIALS})
    return results, by_image


def inspect_frame(documents, rows, cases, pins, history, snr, image, trial):
    """Match the 12 generated vectors at one reception and check their ID-change maps."""
    name = stem(snr, image, trial)
    h = history[name]
    flags = {arm: documents[arm]["signals"][name] for arm in ARMS}
    check(all(f["before"] == h["paths"][D]["after_bits"] for f in flags.values()), "received errors changed")
    check(flags[C0]["mask"] == flags[C1]["mask"] == h["mask_crc"]
          and flags[O0]["mask"] == flags[O1]["mask"] == h["mask_oracle"], "unmatched mask")
    check(set(flags[O1]) == {"mask", "before", "changed", "received_hashes"}
          and set(flags[O1]["changed"]) == {f"{z}_vs_{w}" for z, w in combinations(SEEDS, 2)}, "signals")
    before = bits(flags[C0]["before"])
    masks = {arm: bits(flags[arm]["mask"]) for arm in ARMS}
    direct = flags[O0]["direct_hashes"]
    original = flags[O1]["received_hashes"]
    prev.verify_identity(0, direct, original)
    edges = [(0, 1, before)]
    steps, drift = 0, 0.
    transitions = {key: [] for key in CONTRASTS}
    by_seed = [{arm: rows[arm][snr, image, trial, z] for arm in ARMS} for z in SEEDS]
    locations = {arm: 2+3*j for j, arm in enumerate(ARMS)}
    hashes = [{C0: r[O0]["crc_hashes"], O0: r[O0]["oracle_hashes"],
               C1: r[O1]["crc_with_hashes"], O1: r[O1]["oracle_with_hashes"]} for r in by_seed]
    for j, r in enumerate(by_seed):
        record = r[O1]
        check(set(record) == {*ROW_KEYS, *FLAGS, "direct", "generated", "crc_with_hashes", "oracle_with_hashes"}
              and all(set(record[k]) == set(NAMES[1:]) for k in ("direct", "generated")), "public row fields")
        case = cases[record["key"]]
        check_class(case, record)
        steps += record["conditioned_steps"]
        after = {arm: bits(row["after_bits"]) for arm, row in r.items()}
        rx = {C0: r[O0]["changed_crc_vs_rx_bits"], C1: record["changed_crc_with_vs_rx_bits"],
              O0: r[O0]["changed_oracle_vs_rx_bits"], O1: record["changed_oracle_with_vs_rx_bits"]}
        for arm in ARMS:
            check(r[arm][D] == record[D] and r[arm]["key"] == case["key"], "unpaired input")
            difference = bits(rx[arm])
            prev.transition(before, after[arm], difference, masks[arm])
            prev.verify_identity(difference, direct, hashes[j][arm])
            edges.extend(((0, locations[arm]+j, after[arm]), (1, locations[arm]+j, difference)))
            if j == 0:
                check(r[arm]["after_bits"] == h["paths"][arm]["after_bits"]
                      and r[arm]["changed_vs_historical"] == 0, "reference IDs")
                for metric, limit in TOL.items():
                    gap = abs(r[arm]["generated"][metric]-h["paths"][arm][metric])
                    check(gap <= limit, "historical drift")
                    drift = max(drift, gap)
            if arm in (C1, O1):
                tag = f"stage{STAGES[arm]}_"
                receipt, direct_cache = score_receipt(
                    case, arm, r[arm], by_seed[0][arm], hashes[j][arm], hashes[0][arm],
                    original if arm == C1 else direct, h, pins,
                    documents[tag+"token_audit"]["case_sha256"][case["key"]])
                check(receipt == documents[tag+"score_summary"]["case_sha256"][case["key"]+".json"],
                      "score receipt "+case["key"])
                if arm == C1:
                    check(direct_cache == direct["stage80_cache_sha256"], "direct cache")
        flags_by_pair = dict(crc_cmi=r[C0]["changed_vs_cmi_bits"], oracle_cmi=record["changed_vs_oracle_without_bits"],
                             mask_without=r[O0]["changed_vs_crc_bits"], mask_with=record["changed_vs_crc_with_bits"])
        for key, (a, b) in CONTRASTS.items():
            diff = bits(flags_by_pair[key])
            if j == 0:
                check(flags_by_pair[key] == h["diffs"][key], "historical contrast")
            if key.startswith("mask_") and masks[a] == masks[b]:
                check(diff == 0, "same mask produced different IDs")
            prev.verify_identity(diff, hashes[j][a], hashes[j][b])
            transitions[key].append(prev.transition(after[a], after[b], diff, masks[a] | masks[b]))
            edges.append((locations[a]+j, locations[b]+j, diff))

    seed_pairs = {}
    for j, k in combinations(range(3), 2):
        key = f"{SEEDS[j]}_vs_{SEEDS[k]}"
        for arm in ARMS:
            diff = bits(flags[arm]["changed"][key])
            prev.verify_identity(diff, hashes[j][arm], hashes[k][arm])
            edges.append((locations[arm]+j, locations[arm]+k, diff))
            if arm == O1:
                seed_pairs[key] = prev.transition(bits(by_seed[j][arm]["after_bits"]),
                                                  bits(by_seed[k][arm]["after_bits"]), diff, masks[arm])
    check_edges(edges)
    return transitions, seed_pairs, steps, drift


def token_balance(rows, coverage, missed):
    """Reconcile masked hits, errors, and true changes without counting intact IDs as fixes."""
    fields = ("before", "after", "masked", "masked_correct", "unmasked_errors", "repaired", "spoiled")
    count = {k: sum(row[k] for row in rows) for k in fields}
    n = 256 * len(rows)
    m, c, u = (count[k] for k in fields[2:5])
    check(n > 0 and 0 < m <= n and 0 <= c <= m and 0 <= u <= n-m, "invalid mask totals")
    check((m, u) == (coverage, missed), "wrong mask or omitted ID count")
    check(m - c + u == count["after"] == count["before"] + count["spoiled"] - count["repaired"],
          "residual ID balance")
    check(0 <= count["repaired"] <= min(c, count["before"]-u)
          and 0 <= count["spoiled"] <= m-count["before"]+u, "invalid change count")
    return dict(**count, positions=n, ter_af=c/n, residual_ter=count["after"]/n,
                masked_accuracy=c/m, retained_intact=c-count["repaired"])


def analyze(doc, docs, pins):
    check(set(doc) == {"stage", "plan_sha256", "path", "class_mode", "input_sha256", "seeds",
                        "trials", "rows", "signals", "source"}, "document schema")
    check(doc["path"] == O1 and doc["class_mode"] == 1 and doc["input_sha256"] == pins
          and doc["plan_sha256"] == pins["stage83_plan"], "evidence lineage")
    panels = {arm: docs[f"stage{stage}_public_rows"] for arm, stage in STAGES.items() if stage != 83}
    panels[O1] = doc
    records = dict(docs, **panels)
    rows = {arm: validate(panel, STAGES[arm], TRIALS) for arm, panel in panels.items()}
    cases = {c["key"]: c for c in docs["stage83_plan"]["cases"]}
    history = {h["stem"]: h for h in docs["stage81_factorial_rows"]["rows"]}
    audit = docs["stage83_token_audit"]
    draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
    report, effects = {}, {}
    steps, drift = 0, 0.
    for s in SNRS:
        db = str(float(s))
        group = [inspect_frame(records, rows, cases, pins, history, s, i, t)
                 for i, t in product(range(10), TRIALS)]
        steps += sum(v[2] for v in group)
        drift = max(drift, max(v[3] for v in group))
        changes = {key: prev.tally([item for sample in group for item in sample[0][key]]) for key in CONTRASTS}
        for key, stage, kind in (("crc_cmi", 81, "class_pairs_without_to_with"),
                                 ("oracle_cmi", 83, "class_pairs_without_to_with"),
                                 ("mask_without", 82, "mask_pairs_crc_to_oracle"),
                                 ("mask_with", 83, "mask_pairs_crc_to_oracle")):
            compare(changes[key], docs[f"stage{stage}_token_audit"][kind][db])
        for key in group[0][1]:
            compare(prev.tally([v[1][key] for v in group]), audit["seed_pairs"][db][key])
        coords = list(product([s], range(10), TRIALS, SEEDS))
        grid = {arm: np.array([values(rows[arm][k], "generated") for k in coords]).reshape(10, 5, 3, 4)
                for arm in ARMS}
        grid[D] = np.array([values(rows[O1][k], D) for k in coords]).reshape(10, 5, 3, 4)
        result, effects[s] = estimate(grid, draws)
        for key, counts in changes.items():
            expected = (counts["newly_wrong"]-counts["newly_correct"])/(150*256)
            check(abs(expected - result["effects"][key][NAMES[0]]["mean"]) < 1e-12, "token balance")
        for z in SEEDS:
            block = [rows[O1][k] for k in coords if k[-1] == z]
            check(all(sum(r[key] for r in block) == audit["groups"][db][str(z)][key] for key in prev.COUNTS),
                  "oracle supplied token totals")
        earlier = docs["stage82_paired_summary"]["by_snr"][str(s)]
        compare(earlier["oracle_minus_crc"], result["effects"]["mask_without"])
        compare(earlier["oracle_minus_direct"], result["effects"]["oracle_unconditional_vs_direct"])
        compare(earlier["crc_minus_direct"], result["effects"]["crc_unconditional_vs_direct"])
        balances = {}
        for arm in ARMS:
            mode = "crc" if arm in (C0, C1) else "oracle"
            balances[arm] = token_balance([rows[arm][k] for k in coords],
                                          earlier["masks"][mode] * len(SEEDS),
                                          earlier["masks"][mode+"_missed_errors"] * len(SEEDS))
            check(abs(balances[arm]["residual_ter"] - result["means"][arm]["residual_ter"]) < 1e-12,
                  "pooled and per-reception TER disagree")
        result["token_balance"] = balances
        result.update(snr_db=s, frames=50, paired_rows=150, mask_counts=earlier["masks"], position_counts=changes)
        report[str(s)] = result
    check(steps == audit["reported_conditioned_steps"], "conditioned step count")
    return dict(stage=83, complete=True, images=10, physical_receptions=100, matched_pairs=300,
                generation_seeds=SEEDS, trials=TRIALS, new_generations=300, generation_outputs=1200,
                verified_score_receipts=1200, historical_controls=100, matched_historical_ids=25600,
                reported_conditioned_steps=steps, historical_max_abs_drift=drift, by_snr=report, input_sha256=pins,
                eight_minus_six={k: paired(effects[8][k]-effects[6][k], draws) for k in effects[6]},
                convention="Class is supplied minus absent. Mask is sender-reference packet mask minus receiver CRC. "
                           "Interaction is oracle class effect minus CRC class effect, equal to the difference of "
                           "the two mask effects. Paired resampling uses 20000 draws of 10 images with replacement, "
                           "seed 7906. All seeds, trials, conditions and SNRs within an image stay together.",
                limits="Development images only. Intervals are pointwise. Real class transmission cost is omitted. "
                       "The reference mask requires unavailable sender truth for entire four-token packets. "
                       "This diagnostic is not a deployable receiver. Stage83 contributes one arm to the 2 x 2 panel.")


def verify(folder=DEFAULT, write=False):
    folder = Path(folder)
    docs, pins = evidence(folder)
    doc, fingerprint = prev.read(folder/"stage83_public_rows.json")
    result = analyze(doc, docs, pins)
    result["public_rows_sha256"] = fingerprint
    target = folder/"stage83_paired_summary.json"
    if write and not target.exists():
        with target.open("xb") as f:
            f.write((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    compare(result, prev.read(target)[0])
    print("Verified full stage83 comparison with 300 matched coordinates and 1200 score receipts")
    for s, g in result["by_snr"].items():
        print(s, "dB interaction", {k: round(v["mean"], 6) for k, v in g["effects"]["interaction"].items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify(args.evidence, args.write)
