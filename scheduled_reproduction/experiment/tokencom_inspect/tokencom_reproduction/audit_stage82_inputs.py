"""Read-only independent audit of stage82 oracle packet recovery.

Run --check-inputs to inspect the source controls, or omit flags to recount
committed cases. Only --require-complete writes the full, immutable audit.
The oracle knows which packets disagree with the sender. No model is loaded.
"""
import argparse
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit_stage79_inputs import (PINS, RUN, SEEDS, SNR, check, compare, decode, digest,
                                  inventory, recount, summarize, tokens, verified, verify_identity)
from audit_stage80_inputs import TRIALS, per_image_counts
import audit_stage81_inputs as crc

ARM = "oracle_without_cmi"
MASK = "oracle_token_mask"
ORDER = [1, 0, 2, 3, 4]
RANDOM_PLAN = "stage59_randomized_packetization_plan.json"
PLAN82_HASH = "79069f4c56ed91873f5d50f740c0ab99c952bfab69ccb09ee40f5a6a518b8f4e"
HELPERS = [*crc.HELPERS, Path(crc.__file__)]


def packet_mask(tx, rx, permutation):
    """Rebuild the mask from original IDs and the frozen 4 x 64 interleaver."""
    check(len(tx) == len(rx) == len(permutation) == 256 and
          all(type(i) is int for i in permutation) and sorted(permutation) == list(range(256)),
          "bad packet permutation")
    mask = [False] * 256
    for j in range(64):
        indices = permutation[j::64]
        if any(tx[i] != rx[i] for i in indices):
            for i in indices:
                mask[i] = True
    return tuple(mask)


def oracle_sources(sources, cases):
    plan_name = "stage61_matched_padded_recovery_plan.json"
    source_plan = decode(verified(RUN / plan_name, PINS[plan_name]))
    pin = source_plan["source_randomization_plan_sha256"]
    permutations = decode(verified(RUN / RANDOM_PLAN, pin))["permutations"]
    check(len(permutations) == 10, "image permutations")
    result = {}
    for c in cases:
        stem, i = c["stem"], c["image_index"]
        if stem in result:
            continue
        src = sources[stem]
        tx, rx = src["tx"], src["rx"]
        check(permutations[i]["image_index"] == i, "packet order " + stem)
        expected = packet_mask(tx, rx, permutations[i]["permutation"])
        path = RUN / "stage61_matched_padded_inputs" / (stem + ".npz")
        with np.load(BytesIO(verified(path, src["phy_sha256"])), allow_pickle=False) as f:
            mask = f[MASK]
            check(mask.dtype == np.bool_ and mask.shape == (256,) and tuple(mask.tolist()) == expected,
                  "oracle packet mask " + stem)
            check(tokens(f["transmitted"]) == tx and tokens(f["received"]) == rx and
                  tuple(f["crc_token_mask"].tolist()) == src["mask"], "changed reception " + stem)
        path = RUN / "stage62_matched_recovery" / (stem + ".json")
        receipt = decode(verified(path, src["reference_sha256"]))
        raw = verified(path.with_suffix(".npz"), src["reference_ids_sha256"])
        with np.load(BytesIO(raw), allow_pickle=False) as f:
            reference = tokens(f[ARM])
            check(tokens(f["direct"]) == rx and tokens(f["ideal_correct_tokens"]) == tx, stem)
        row, = [r for r in receipt["rows"] if r["path"] == ARM]
        stats = recount(tx, rx, expected, reference)
        check(0 < stats["masked"] == receipt["masked_tokens"]["oracle"] and stats["unmasked_errors"] == 0
              and row["correct_tokens"] == 256 - stats["after"] and row["whole_image_ter"] == stats["residual_ter"]
              and type(row["steps"]) is int and 0 < row["steps"] <= 32, "stage62 oracle path " + stem)
        result[stem] = dict(src, mask=expected, crc_mask=src["mask"], reference=reference,
                            reference_steps=row["steps"])
    check(len(result) == 100 and set(result) == set(sources), "packet input coverage")
    return result, pin


def check_plan(plan, old, previous):
    check(plan["stage"] == 82 and plan["path"] == ARM and plan["mask_field"] == MASK and
          type(plan["class_mode"]) is int and plan["class_mode"] == 0 and
          type(plan["dummy_label"]) is int and plan["dummy_label"] == 0, "wrong oracle condition")
    check(plan["trial_order"] == ORDER and plan["new_generations"] == 300
          and plan["reused_from_stage79"] == 0 and plan["probe_count"] == 2, "wrong panel design")
    check(plan["stage80_plan_sha256"] == crc.PLAN80_HASH and
          plan["stage80_audit_sha256"] == crc.AUDIT80_HASH and
          plan["stage80_public_sha256"] == crc.PUBLIC80_HASH and
          plan["stage81_generator_sha256"] == previous["runner_sha256"], "parent mismatch")
    for field in ("cases", "seeds", "images", "snr_db", "trials", "expected_cases", "threads", "shards",
                  "generation_parameters", "author_source_sha256", "weights", "source_sha256",
                  "stage79_plan_sha256", "stage79_audit_sha256", "stage79_runner_sha256"):
        check(plan[field] == previous[field] == old[field], "unmatched " + field)
    grid = [(c["trial"], c["image_index"], c["seed"], c["snr_db"]) for c in plan["cases"]]
    check(grid == list(product(ORDER, range(10), SEEDS, SNR)), "unmatched grid order")
    return plan["cases"]


def verify_new(index, case, plan_hash, src, row, raw):
    """The two arms have the same generator and receipt format but different references."""
    key = case["key"]
    check(type(row["steps"]) is int and type(row["shard"]) is int, "invalid step or shard type " + key)
    ids, stats = crc.verify_new(index, case, plan_hash, src, row, raw)
    check(stats["unmasked_errors"] == 0, "oracle missed a corrupt packet " + key)
    if case["seed"] == SEEDS[0]:
        check(ids == src["reference"] and row["steps"] == src["reference_steps"],
              "historical oracle mismatch " + key)
    return ids, stats


def previous_outputs(cases, controls, supplied):
    """Recount all CRC cases against their own locked sources before contrasting masks."""
    path = RUN / "stage81_token_audit.json"
    raw = path.read_bytes()
    audit = decode(raw)
    check(audit["stage"] == 81 and audit["complete"] is True and audit["all_checks_passed"] is True
          and audit["completed_cases"] == len(cases) == 300 and audit["plan_sha256"] == crc.PLAN81_HASH
          and audit["audit_sha256"] == digest(Path(crc.__file__).read_bytes())
          and audit["helper_sha256"] == {p.name: digest(p.read_bytes()) for p in crc.HELPERS}
          and audit["source_audits"] == PINS and audit["stage80_plan_sha256"] == crc.PLAN80_HASH
          and audit["stage80_audit_sha256"] == crc.AUDIT80_HASH
          and audit["stage80_public_sha256"] == crc.PUBLIC80_HASH, "stage81 audit lineage")
    hashes = audit["case_sha256"]
    check(set(hashes) == {c["key"] for c in cases}, "stage81 coverage")
    previous = {}
    steps = 0
    for i, c in enumerate(cases):
        key = c["key"]
        target = RUN / "stage81_cases" / (key + ".json")
        row = decode(verified(target, hashes[key]))
        previous[key] = crc.verify_new(i, c, crc.PLAN81_HASH, controls[c["stem"]], row,
                                       target.with_suffix(".npz").read_bytes())
        steps += row["dropped_steps"]
    totals = crc.full_summary(cases, controls, previous, supplied)
    check(all(v == audit[k] for k, v in totals.items()) and audit["reported_dropped_steps"] == steps
          and audit["unmasked_edits"] == 0, "stage81 recount differs")
    return previous, digest(raw)


def mask_coverage(cases, inputs):
    """One count per position per distinct reception, without the three-seed multiplier."""
    result = {}
    for snr in SNR:
        stems = {c["stem"] for c in cases if c["snr_db"] == snr}
        check(len(stems) == 50, "receptions per SNR")
        total = dict(frames=len(stems), tokens=len(stems) * 256, crc=0, oracle=0,
                     both=0, crc_only=0, oracle_only=0, neither=0)
        for stem in stems:
            src = inputs[stem]
            for a, b in zip(src["crc_mask"], src["mask"], strict=True):
                total["crc"] += int(a)
                total["oracle"] += int(b)
                total[("both" if b else "crc_only") if a else ("oracle_only" if b else "neither")] += 1
        check(total["crc"] + total["oracle_only"] + total["neither"] == total["tokens"]
              and total["oracle"] == total["both"] + total["oracle_only"]
              and total["crc"] == total["both"] + total["crc_only"], "mask partition")
        result[str(snr)] = total
    return result


def paired_counts(cases, inputs, previous, fresh, coverage):
    """Count changes in the direction receiver CRC -> sender-informed packet mask."""
    result = {}
    for snr in SNR:
        selected = [c for c in cases if c["snr_db"] == snr]
        pairs = []
        net = 0
        for c in selected:
            key, src = c["key"], inputs[c["stem"]]
            x, a = previous[key]
            y, b = fresh[key]
            check(a["before"] == b["before"] and a["masked"] == sum(src["crc_mask"])
                  and b["masked"] == sum(src["mask"]), "unpaired source " + key)
            union = tuple(u or v for u, v in zip(src["crc_mask"], src["mask"], strict=True))
            pairs.append((dict(tx=src["tx"], mask=union), x, y))
            net += a["after"] - b["after"]
        stats = compare(pairs)
        cover = coverage[str(snr)]
        check(stats["frames"] == 150 and stats["masked"] == 3 * (cover["crc"] + cover["oracle_only"])
              and stats["newly_correct"] - stats["newly_wrong"] == net, "mask transition mismatch")
        result[str(snr)] = stats
    return result


def full_summary(cases, inputs, results, previous):
    groups, pairs, baseline = summarize(cases, inputs, results, TRIALS)
    baseline["path"] = ARM
    check(baseline["frames"] == baseline["exact_frames"] == 100 and not baseline["changed_ids"],
          "historical oracle agreement")
    counts = per_image_counts(cases, results)
    coverage = mask_coverage(cases, inputs)
    for s, rows in groups.items():
        for name in ("tokens", "masked", "masked_correct", "unmasked_errors", "before", "after", "repaired", "spoiled"):
            check(sum(v[name] for v in rows.values()) == sum(v[name] for v in counts[s]), name)
        check(all(row["masked"] == coverage[s]["oracle"] and row["unmasked_errors"] == 0
                  for row in rows.values()), "oracle mask count")
    transitions = paired_counts(cases, inputs, previous, results, coverage)
    probes = [c["key"] for c in cases if crc.probe_case(c)]
    check(len(probes) == 2, "probe coverage")
    return dict(groups=groups, seed_pairs=pairs, historical_baseline=baseline, per_image_counts=counts,
                mask_coverage=coverage, mask_pairs_crc_to_oracle=transitions, all_checks_passed=True,
                placeholder_probe_keys=probes, reported_probe_999_exact=len(probes))


def collect(cases, inputs, plan_hash, folder):
    allowed = {c["key"] for c in cases}
    for path in folder.glob("*"):
        if path.suffix in (".json", ".npz"):
            check(path.stem in allowed, "unexpected file " + path.name)
    hashes, results = {}, {}
    steps = 0
    for index, c in enumerate(cases):
        key = c["key"]
        path = folder / (key + ".json")
        if not path.is_file():
            continue  # The JSON is committed last. An array alone is not a generated case.
        raw = path.read_bytes()
        row = decode(raw)
        results[key] = verify_new(index, c, plan_hash, inputs[c["stem"]], row, path.with_suffix(".npz").read_bytes())
        hashes[key] = digest(raw)
        steps += row["dropped_steps"]
    return hashes, results, steps


def audit(check_inputs=False, require_complete=False):
    check(not (check_inputs and require_complete), "choose one audit mode")
    with_class = inventory(TRIALS)
    old, supplied = crc.verify_stage80(with_class)
    crc.verify_published(old["cases"], with_class, supplied)
    previous = decode(verified(RUN / "stage81_plan.json", crc.PLAN81_HASH))
    cases = crc.check_plan(previous, old)
    controls = crc.controls(with_class)
    verify_identity(previous, controls, "run_stage81_multiseed.py")
    inputs, permutation_hash = oracle_sources(with_class, cases)
    plan_path = RUN / "stage82_plan.json"
    if check_inputs and not plan_path.exists():
        return dict(stage=82, plan_available=False, source_receptions=len(inputs),
                    mask_coverage=mask_coverage(cases, inputs))
    raw = verified(plan_path, PLAN82_HASH)
    plan_hash, plan = digest(raw), decode(raw)
    check_plan(plan, old, previous)
    verify_identity(plan, inputs, "run_stage82_multiseed.py")
    for name, pin in plan["source_sha256"].items():
        verified(RUN / name, pin)
    if check_inputs:
        return dict(stage=82, plan_available=True, source_receptions=len(inputs),
                    planned=len(cases), plan_sha256=plan_hash, mask_coverage=mask_coverage(cases, inputs))
    hashes, results, steps = collect(cases, inputs, plan_hash, RUN / "stage82_cases")
    progress = dict(stage=82, plan_sha256=plan_hash, completed_cases=len(results), expected_cases=len(cases),
                    complete=len(results) == len(cases), reused_cases=0, fresh_cases=len(results),
                    counts_by_seed={str(z): sum(c["key"] in results for c in cases if c["seed"] == z) for z in SEEDS},
                    counts_by_trial={str(t): sum(c["key"] in results for c in cases if c["trial"] == t) for t in TRIALS})
    if not progress["complete"]:
        check(not require_complete, f"Partial stage82 panel: {len(results)}/{len(cases)}")
        return progress
    paired, audit_hash = previous_outputs(cases, controls, supplied)
    outcome = full_summary(cases, inputs, results, paired)
    result = dict(**progress, **outcome, path=ARM, mask_field=MASK, class_mode=0, dummy_label=0, source_audits=PINS,
                  stage80_plan_sha256=crc.PLAN80_HASH, stage80_audit_sha256=crc.AUDIT80_HASH,
                  stage80_public_sha256=crc.PUBLIC80_HASH, stage81_plan_sha256=crc.PLAN81_HASH,
                  stage81_audit_sha256=audit_hash, randomization_plan_sha256=permutation_hash,
                  case_sha256=hashes, audit_sha256=digest(Path(__file__).read_bytes()),
                  helper_sha256={p.name: digest(p.read_bytes()) for p in HELPERS},
                  reported_dropped_steps=steps, distinct_receptions=len(inputs), paired_stage81_cases=len(paired),
                  positions_compared=len(results) * 256, historical_frames=len(inputs),
                  matched_historical_ids=len(inputs) * 256, unmasked_edits=0, model_calls_by_auditor=0,
                  paper_baseline_ready=False, deployable_receiver=False,
                  definitions="Residual TER counts all 256 positions. TER_af counts masked correct IDs divided by 256. "
                              "Changes run from stage81 CRC to stage82 oracle. The transition denominator is the "
                              "union of the two masks, repeated per seed. Mask coverage counts each reception once.",
                  limitations="This packet oracle needs sender truth and cannot be deployed by the receiver alone. "
                              "The ten development images and saved receptions are reused. Dropout flags and probes "
                              "are runner receipts. The auditor checks IDs and counts without running the model.")
    verified(plan_path, plan_hash)
    verified(RUN / "stage81_token_audit.json", audit_hash)
    output = RUN / "stage82_token_audit.json"
    content = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if output.exists():
        check(output.read_bytes() == content, "existing audit differs, preserving prior result")
    elif require_complete:
        with output.open("xb") as f:
            f.write(content)
    return {k: v for k, v in result.items() if k not in ("case_sha256", "groups", "seed_pairs", "per_image_counts")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--require-complete", action="store_true")
    print(json.dumps(audit(**vars(cli.parse_args())), indent=2))
