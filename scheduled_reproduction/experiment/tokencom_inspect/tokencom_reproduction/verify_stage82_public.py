"""Replay the 300 no-class oracle-packet vs receiver-CRC comparisons from public evidence.

The stage82 condition requires the transmitted reference to flag whole packets.
It is a diagnostic, not a receiver that could be deployed without side information.
No private tokens, models, network access or original images are used here.
"""
import argparse
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np
from verify_multiseed import (MASK, NAMES, SEEDS, SNRS, bits, check, compare, label, paired,
                              stem, validate, values)
from verify_stage81_cmi import ARCHIVE, PLAN, TOL

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "evidence" if (HERE / "evidence").is_dir() else HERE.parent.parent.parent / "evidence"
TRIALS = list(range(5))
CRC = "receiver_crc_without_cmi"
ORACLE = "oracle_without_cmi"
PLAN82 = "79069f4c56ed91873f5d50f740c0ab99c952bfab69ccb09ee40f5a6a518b8f4e"
LOCK81 = "ea4609b27bbba3f856a75e5a71d1e53deb691aa6481a635eb11b03ae7aafc5b4"
COUNTS = ("before", "after", "masked", "masked_correct", "repaired", "spoiled", "unmasked_errors")
ROW_KEYS = ("key", "image_index", "snr_db", "trial", "seed", *COUNTS, "ter_af", "steps", "dropped_steps",
            "changed_vs_historical", "dummy_label", "probe_999_exact")
FLAGS = ("after_bits", "changed_vs_crc_bits", "changed_crc_vs_rx_bits", "changed_oracle_vs_rx_bits")
HASHES = ("ids_sha256", "pixel_sha256")
COORD = ("key", "stem", "image_index", "trial", "snr_db", "seed")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record_hash(obj):
    # Same byte encoding and order as score_stage79.save, including metric order.
    return sha(json.dumps(obj, indent=2, allow_nan=False).encode())


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read(path, pin=None):
    data = path.read_bytes()
    h = sha(data)
    if pin:
        check(h == pin, path.name + " digest")
    return json.loads(data, object_pairs_hook=unique), h


def evidence(folder):
    """Read exactly the parent panel and the two score/token audit chains."""
    docs, pins = {}, {}
    expected = {"stage81_plan": PLAN, "stage82_plan": PLAN82,
                "stage81_score_lock": LOCK81, "stage81_factorial_rows": ARCHIVE}
    names = [f"stage{stage}_{kind}" for stage in (81, 82)
             for kind in ("plan", "score_lock", "token_audit", "score_summary")]
    for name in names + ["stage81_factorial_rows", "stage81_public_rows"]:
        docs[name], pins[name] = read(folder / (name+".json"), expected.get(name))
    p = docs["stage81_plan"]
    cases = p["cases"]
    keys = {c["key"] for c in cases}
    check(len(keys) == len(cases) == 300 and p["trials"] == TRIALS and p["seeds"] == SEEDS, "stage81 grid")
    for stage, path in ((81, CRC), (82, ORACLE)):
        tag = f"stage{stage}_"
        plan, lock, audit, score = (docs[tag+k] for k in ("plan", "score_lock", "token_audit", "score_summary"))
        check(all(plan[k] == p[k] for k in ("cases", "images", "trials", "snr_db", "seeds",
              "generation_parameters", "weights", "threads", "author_source_sha256", "source_sha256",
              "expected_cases")), "unmatched experiment grid")
        check(plan["stage"] == stage and plan["path"] == path and plan["class_mode"] == plan["dummy_label"] == 0
              and plan["probe_count"] == 2 and plan["new_generations"] == 300, "wrong generation condition")
        for rec in (lock, audit, score):
            check(rec["stage"] == stage and rec["plan_sha256"] == pins[tag+"plan"], "wrong audit identity")
        check(lock["stage62_seed"] == SEEDS[0] and lock["absolute_tolerances"] == TOL
              and score["score_lock_sha256"] == pins[tag+"score_lock"] and score["path"] == lock["path"] == path
              and score["class_mode"] == lock["class_mode"] == 0, "wrong scoring condition")
        check(audit["all_checks_passed"] and audit["complete"] and audit["unmasked_edits"] == 0
              and audit["completed_cases"] == 300 and audit["historical_baseline"]["exact_frames"] == 100
              and audit["historical_baseline"]["changed_ids"] == 0 and audit["historical_baseline"]["path"] == path
              and audit["reported_probe_999_exact"] == 2 and set(audit["case_sha256"]) == keys, "token audit")
        check(score["complete"] and score["cases"] == score["fresh_cases"] == 300
              and score["stage62_seed_exact_ids"] == score["source_receptions"] == 100
              and score["reused_generation_scores_from_other_stages"] == 0
              and set(score["case_sha256"]) == {k+".json" for k in keys}, "score coverage")
        for doc in (audit, score):
            for h in doc["case_sha256"].values():
                bits(h)
    a = docs["stage82_token_audit"]
    check(a["matched_historical_ids"] == 25600 and a["deployable_receiver"] is False, "oracle audit")
    check(a["stage81_plan_sha256"] == PLAN and a["stage81_audit_sha256"] == pins["stage81_token_audit"],
          "stage81 parent audit")
    check(docs["stage82_plan"]["mask_field"] == "oracle_token_mask", "wrong oracle source")
    old = docs["stage81_score_lock"]
    expected = dict(old, stage=82, path=ORACLE, plan_sha256=pins["stage82_plan"])
    check(docs["stage82_score_lock"] == expected, "inconsistent score locks")
    check(docs["stage81_public_rows"]["plan_sha256"] == PLAN and docs["stage81_factorial_rows"]["seed"] == SEEDS[0],
          "parent panel")
    return docs, pins


def mask_counts(before, crc, oracle):
    # Equal packet size does not imply nesting. Some actual errors can escape CRC.
    check(not before & ~oracle and oracle.bit_count() <= 4*before.bit_count()
          and oracle.bit_count() % 4 == crc.bit_count() % 4 == 0, "oracle packet coverage")
    return dict(frames=1, tokens=256, before=before.bit_count(), crc=crc.bit_count(), oracle=oracle.bit_count(),
                crc_only=(crc & ~oracle).bit_count(), oracle_only=(oracle & ~crc).bit_count(),
                both=(crc & oracle).bit_count(), neither=256-(crc | oracle).bit_count(),
                crc_missed_errors=(before & ~crc).bit_count(), oracle_missed_errors=(before & ~oracle).bit_count(),
                crc_masked_intact=(crc & ~before).bit_count(), oracle_masked_intact=(oracle & ~before).bit_count(),
                equal_masks=int(crc == oracle))


def transition(a, b, diff, mask):
    check(not (diff & ~mask or (a ^ b) & ~diff or diff & ~(a | b)), "impossible ID transition")
    return dict(frames=1, tokens=256, masked=mask.bit_count(), changed_ids=diff.bit_count(),
                changed_frames=int(diff != 0), changed_correctness=(a ^ b).bit_count(),
                both_wrong_different=(a & b & diff).bit_count(), newly_correct=(a & ~b).bit_count(),
                newly_wrong=(b & ~a).bit_count())


def total(items):
    return {k: sum(d[k] for d in items) for k in items[0]}


def tally(items):
    d = total(items)
    check(d["changed_correctness"] == d["newly_correct"] + d["newly_wrong"]
          and d["changed_ids"] == d["changed_correctness"] + d["both_wrong_different"], "net changes")
    d["changed_fraction_of_mask"] = d["changed_ids"]/d["masked"] if d["masked"] else 0.
    return d


def check_equalities(edges):
    """Every position has its own equivalence relation among TX, RX and six generated IDs."""
    equal = [[MASK if i == j else 0 for j in range(8)] for i in range(8)]
    for i, j, different in edges:
        equal[i][j] |= MASK ^ different
        equal[j][i] = equal[i][j]
    for k, relay in enumerate(equal):
        for row in equal:
            if row[k]:
                for j in range(8):
                    row[j] |= row[k] & relay[j]
    check(all(not (equal[i][j] & different) for i, j, different in edges), "non-transitive ID changes")


def check_history(archived, flags, parent, rows, crc):
    check(archived["mask_crc"] == parent["mask"] and archived["mask_oracle"] == flags["mask"]
          and archived["paths"]["direct"]["after_bits"] == flags["before"] == parent["before"]
          and archived["diffs"]["mask_without"] == rows["changed_vs_crc_bits"], "historical mask or ID drift")
    drift = 0.
    for arm, name, row in ((CRC, "generated", crc), (ORACLE, "generated", rows), ("direct", "direct", rows)):
        hist = archived["paths"][arm]
        if name == "generated":
            check(hist["after_bits"] == row["after_bits"] and row["changed_vs_historical"] == 0, "baseline IDs")
        for metric, limit in TOL.items():
            gap = abs(row[name][metric] - hist[metric])
            check(gap <= limit, "historical score drift")
            drift = max(gap, drift)
    return drift


def score_receipt(c, stage, row, new, base, historical, flags, archive, pins, generation_hash):
    """Reconstruct both scoring caches and the entire per-seed JSON score from public fields."""
    arm = CRC if stage == 81 else ORACLE
    name = "crc_hashes" if stage == 81 else "oracle_hashes"
    lock = pins[f"stage{stage}_score_lock"]
    identity = dict(lock_sha256=lock, image_index=c["image_index"], source_sha256=c["image_sha256"])

    def cache(hashes, metrics, control=None):
        direct = control == "direct"
        check(set(hashes) == set(HASHES) | ({"stage80_cache_sha256"} if direct else set()), "cache fields")
        for h in hashes.values():
            bits(h)
        entry = dict(identity, ids_sha256=hashes["ids_sha256"])
        if direct:
            entry["stage80_cache_sha256"] = hashes["stage80_cache_sha256"]
        entry.update({m: metrics[m] for m in NAMES[1:]})
        entry["pixel_sha256"] = hashes["pixel_sha256"]
        entry["cache_sha256"] = record_hash(entry)
        if control:
            entry["absolute_drift"] = {m: abs(entry[m]-archive["paths"][control][m]) for m in NAMES[1:]}
        return entry

    direct = cache(flags["direct_hashes"], row["direct"], "direct")
    generated = cache(new[name], row["generated"])
    old = cache(historical[name], base["generated"], arm)
    receipt = dict(**{k: c[k] for k in COORD}, plan_sha256=pins[f"stage{stage}_plan"],
                   ids_sha256=generated["ids_sha256"], source_sha256=c["image_sha256"],
                   generation_receipt_sha256=generation_hash, stage62_receipt_sha256=c["reference_sha256"],
                   score_lock_sha256=lock, direct=direct, generated=generated,
                   changed_ids_vs_stage62=row["changed_vs_historical"], direct_token_errors=row["before"],
                   generated_token_errors=row["after"])
    receipt[arm] = old
    receipt.update(origin="fresh", path=arm, class_mode=0, dummy_label=0)
    return record_hash(receipt)


def analyze(doc, docs, pins):
    """Recount matched positions, compare both receipts, and only then pool by image."""
    crc = docs["stage81_public_rows"]
    check(set(doc) == {"stage", "plan_sha256", "path", "class_mode", "input_sha256", "seeds",
                       "trials", "rows", "signals", "source"}, "document schema")
    check(doc["path"] == ORACLE and doc["class_mode"] == 0 and doc["input_sha256"] == pins
          and doc["plan_sha256"] == pins["stage82_plan"], "wrong evidence lineage")
    rows = {81: validate(crc, 81, TRIALS), 82: validate(doc, 82, TRIALS)}
    cases = {c["key"]: c for c in docs["stage81_plan"]["cases"]}
    archive = {r["stem"]: r for r in docs["stage81_factorial_rows"]["rows"]}
    check(len(archive) == 300, "historical coverage")
    draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
    by_snr, effects = {}, {}
    drops = {81: 0, 82: 0}
    drift = 0.
    for s in SNRS:
        masks, pairs = [], []
        changes = {stage: {seed: [] for seed in SEEDS} for stage in rows}
        seed_pairs = {stage: {f"{x}_vs_{y}": [] for x, y in combinations(SEEDS, 2)} for stage in rows}
        for i, t in product(range(10), TRIALS):
            st = stem(s, i, t)
            flags = doc["signals"][st]
            parent = crc["signals"][st]
            check(set(flags) == {"mask", "before", "changed", "direct_hashes"}
                  and set(flags["changed"]) == {f"{x}_vs_{y}" for x, y in combinations(SEEDS, 2)}, "signal schema")
            before, cm, om = bits(flags["before"]), bits(parent["mask"]), bits(flags["mask"])
            masks.append(mask_counts(before, cm, om))
            original = archive[st]
            first = {stage: values_[s, i, t, SEEDS[0]] for stage, values_ in rows.items()}
            drift = max(drift, check_history(original, flags, parent, first[82], first[81]))
            edges = [(0, 1, before)]
            for j, z in enumerate(SEEDS):
                a, b = (rows[stage][s, i, t, z] for stage in (81, 82))
                key = b["key"]
                check(a["key"] == key and a["direct"] == b["direct"], "mismatched direct control")
                check(set(b) == {*ROW_KEYS, *FLAGS, "direct", "generated", "crc_hashes", "oracle_hashes"}
                      and all(set(b[k]) == set(NAMES[1:]) for k in ("direct", "generated")), "output schema")
                al, bl, change = map(bits, (a["after_bits"], b["after_bits"], b["changed_vs_crc_bits"]))
                check(cm != om or change == 0, "identical masks")
                pairs.append(transition(al, bl, change, cm | om))
                edges.append((2+j, 5+j, change))
                verify_identity(change, b["crc_hashes"], b["oracle_hashes"])
                for stage, row, position, side, mask in ((81, a, 2+j, "crc", cm), (82, b, 5+j, "oracle", om)):
                    probe = (t, i, z) == (1, 0, SEEDS[0])
                    check(row["probe_999_exact"] is (True if probe else None) and row["dummy_label"] == 0
                          and row["steps"] == row["dropped_steps"] > 0, "class conditioning")
                    drops[stage] += row["dropped_steps"]
                    altered = bits(b[f"changed_{side}_vs_rx_bits"])
                    after = bits(row["after_bits"])
                    verify_identity(altered, flags["direct_hashes"], b[side+"_hashes"])
                    changes[stage][z].append(transition(before, after, altered, mask))
                    edges.extend(((0, position, after), (1, position, altered)))
                    tag = f"stage{stage}_"
                    receipt = score_receipt(cases[key], stage, row, b, first[stage], first[82],
                                            flags, original, pins, docs[tag+"token_audit"]["case_sha256"][key])
                    check(receipt == docs[tag+"score_summary"]["case_sha256"][key+".json"], "score receipt "+key)
            for stage, start, side, signal in ((81, 2, "crc", parent), (82, 5, "oracle", flags)):
                for j, k in combinations(range(3), 2):
                    x, y = SEEDS[j], SEEDS[k]
                    label_ = f"{x}_vs_{y}"
                    delta = bits(signal["changed"][label_])
                    verify_identity(delta, rows[82][s, i, t, x][side+"_hashes"],
                                    rows[82][s, i, t, y][side+"_hashes"])
                    err = [bits(rows[stage][s, i, t, seed]["after_bits"]) for seed in (x, y)]
                    seed_pairs[stage][label_].append(transition(*err, delta, bits(signal["mask"])))
                    edges.append((start+j, start+k, delta))
            check_equalities(edges)
        totals, transitions = total(masks), tally(pairs)
        db = str(float(s))
        audit = docs["stage82_token_audit"]
        coverage = ("frames", "tokens", "crc", "oracle", "crc_only", "oracle_only", "both", "neither")
        compare({k: totals[k] for k in coverage}, audit["mask_coverage"][db])
        compare(transitions, audit["mask_pairs_crc_to_oracle"][db])
        group = dict(snr_db=s, frames=50, generated_rows=150, masks=totals, transitions=transitions)
        coords = list(product([s], range(10), TRIALS, SEEDS))
        for stage, side in ((81, "crc"), (82, "oracle")):
            audit = docs[f"stage{stage}_token_audit"]
            frames = [rows[stage][coord] for coord in coords]
            counts = {k: sum(r[k] for r in frames) for k in COUNTS}
            counts["changed_ids"] = sum(total(records)["changed_ids"] for records in changes[stage].values())
            check(counts["before"] == totals["before"]*3 and counts["masked"] == totals[side]*3
                  and counts["after"] == counts["before"]+counts["spoiled"]-counts["repaired"], "arm recount")
            group[side+"_counts"] = counts
            for z in SEEDS:
                subset = [row for row in frames if row["seed"] == z]
                reference = audit["groups"][db][str(z)]
                check(all(sum(r[k] for r in subset) == reference[k] for k in COUNTS)
                      and reference["changed_ids"] == total(changes[stage][z])["changed_ids"], "group recount")
            for key, records in seed_pairs[stage].items():
                compare(tally(records), audit["seed_pairs"][db][key])

        def grid(stage, method):
            return np.array([values(rows[stage][k], method) for k in coords]).reshape(10, 5, 3, 4)

        direct, rx, ref = grid(81, "direct"), grid(81, "generated"), grid(82, "generated")
        effect = ref - rx
        check(abs(effect[..., 0].sum()*256 - transitions["newly_wrong"] + transitions["newly_correct"]) < 1e-8,
              "mask error balance")
        effects[s] = effect.mean(axis=(1, 2))
        group.update(direct=label(direct.mean(axis=(0, 1, 2))), crc=label(rx.mean(axis=(0, 1, 2))),
                     oracle=label(ref.mean(axis=(0, 1, 2))),
                     oracle_minus_crc=paired(effects[s], draws),
                     oracle_minus_direct=paired((ref-direct).mean(axis=(1, 2)), draws),
                     crc_minus_direct=paired((rx-direct).mean(axis=(1, 2)), draws),
                     oracle_minus_crc_by_seed={str(z): label(effect[:, :, j].mean(axis=(0, 1)))
                                               for j, z in enumerate(SEEDS)},
                     oracle_minus_crc_by_trial={str(t): label(effect[:, t].mean(axis=(0, 1))) for t in TRIALS})
        by_snr[str(s)] = group

    for stage in rows:
        check(drops[stage] == docs[f"stage{stage}_token_audit"]["reported_dropped_steps"], "drop count")
    return dict(stage=82, complete=True, images=10, physical_receptions=100, generations=300, matched_pairs=300,
                generation_seeds=SEEDS, trials=TRIALS, historical_controls=100, matched_historical_ids=25600,
                score_receipts_verified=600, reported_dropped_steps=drops[82], placeholder_checks=2,
                historical_max_abs_drift=drift, by_snr=by_snr, input_sha256=pins,
                oracle_effect_8_minus_6=paired(effects[8]-effects[6], draws),
                convention="Oracle minus CRC. Both arms disable class conditioning. Each of ten images retains "
                           "all five trials, both SNRs and three seeds during 20000 paired bootstrap draws, "
                           "seed 7906. Pointwise percentile intervals. No multiple-testing adjustment.",
                units="masks counts each of the 50 receptions per SNR once. transitions and each arm's counts "
                      "repeat each reception for the three seeds. The transition mask is the union of both masks.",
                limitations="A transmitter-reference packet mask is unavailable from received IDs alone. "
                            "It flags whole four-token packets, not the individual errors. Only development "
                            "images are evaluated. The public replay validates saved score receipts and "
                            "equality indicators, without recomputing neural inference or raw ID arrays.")


def verify_identity(diff, left, right):
    check(bool(diff) == (left["ids_sha256"] != right["ids_sha256"]), "ID hash and bitmap disagree")
    if not diff:
        check(left["pixel_sha256"] == right["pixel_sha256"], "identical IDs but different pixels")


def verify(folder=DEFAULT, write=False):
    folder = Path(folder)
    docs, pins = evidence(folder)
    doc, fingerprint = read(folder/"stage82_public_rows.json")
    result = analyze(doc, docs, pins)
    result["public_rows_sha256"] = fingerprint
    target = folder/"stage82_paired_summary.json"
    if write and not target.exists():
        with target.open("xb") as f:
            f.write((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    compare(result, read(target)[0])
    print("Verified full stage82 comparison with 300 matched pairs, 100 receptions and 600 score receipts")
    for db, group in result["by_snr"].items():
        print(db, "dB oracle minus CRC", {k: round(v["mean"], 6) for k, v in group["oracle_minus_crc"].items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT)
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    verify(opts.evidence, opts.write)
