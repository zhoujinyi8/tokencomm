"""Audit recovered IDs for the supplied-class, sender-informed packet control.

No model is imported. --check-inputs only verifies the sources and any existing
plan. The default mode recounts committed receipts. Only --require-complete
may create runs/stage83_token_audit.json, after all four arms reconcile.
"""
import argparse
import ast
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from audit_stage79_inputs import (PINS, RUN, SEEDS, SNR, check, decode, digest, inventory,
                                  recount, summarize, tokens, verified, verify_case, verify_identity)
from audit_stage80_inputs import TRIALS, per_image_counts
import audit_stage81_inputs as crc
import audit_stage82_inputs as oracle

ARM = "oracle_with_cmi"
PLAN83_HASH = "3f381722b784d94a42d8fb569878ecc933e55b1598e19c217bae314fb5df1dde"
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
LABEL_SOURCE = "evaluate_stage9_pretrained_maskgit.py"
LABEL_HASH = "c463d298c7c946c457966af37b5812aa35ea6fa3a7eff5e4c5f91a7b3d7e10d1"
HELPERS = [*oracle.HELPERS, Path(oracle.__file__)]


def label_map(source, rows):
    """Read the frozen mapping as literals, without importing the evaluator."""
    assignments = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "IMAGENET_CLASS_IDS" for t in node.targets)]
    check(len(assignments) == 1, "ambiguous class map")
    table = ast.literal_eval(assignments[0].value)
    check(type(table) is dict and len(rows) == len(table) == len(LABELS), "class map size")
    labels = [table.get(row["class_name"]) for row in rows]
    check(all(type(label) is int for label in labels) and tuple(labels) == LABELS
          and all(row["label"] == i for i, row in enumerate(rows)), "class order or ID")
    return labels


def supplied_sources(plan82, without):
    """Match each reference to image, label and already reconstructed packet mask."""
    name = "stage26_official_demo_tokens.npz"
    with np.load(BytesIO(verified(RUN / name, plan82["source_sha256"][name])), allow_pickle=False) as data:
        rows = decode(data["metadata"].item())["rows"]
        originals = [tokens(v) for v in data["tokens"]]
    labels = label_map(verified(RUN.parent / LABEL_SOURCE, LABEL_HASH), rows)
    check(len(originals) == len(labels), "source count")
    inputs = {}
    for c in plan82["cases"]:
        stem, index = c["stem"], c["image_index"]
        src = without[stem]
        check(rows[index]["image_sha256"] == c["image_sha256"] == src["image_sha256"]
              and originals[index] == src["tx"], "unmatched class source " + stem)
        if stem in inputs:
            continue
        path = RUN / "stage62_matched_recovery" / (stem + ".json")
        receipt = decode(verified(path, src["reference_sha256"]))
        raw = verified(path.with_suffix(".npz"), src["reference_ids_sha256"])
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            ref = tokens(data[ARM])
            check(tokens(data[oracle.ARM]) == src["reference"] and tokens(data["direct"]) == src["rx"]
                  and tokens(data["ideal_correct_tokens"]) == src["tx"], "reference identity " + stem)
        row, = [r for r in receipt["rows"] if r["path"] == ARM]
        stats = recount(src["tx"], src["rx"], src["mask"], ref)
        check(0 < stats["masked"] == receipt["masked_tokens"]["oracle"] and stats["unmasked_errors"] == 0
              and row["correct_tokens"] == 256 - stats["after"] and row["whole_image_ter"] == stats["residual_ter"]
              and type(row["steps"]) is int and 0 < row["steps"] <= 32, "historical class oracle " + stem)
        inputs[stem] = dict(src, reference=ref, reference_steps=row["steps"], provided_label=labels[index])
    check(len(inputs) == 100 and set(inputs) == set(without), "oracle coverage")
    return inputs


def check_plan(plan, previous):
    check(plan["stage"] == 83 and plan["path"] == ARM and plan["mask_field"] == oracle.MASK
          and type(plan["class_mode"]) is int and plan["class_mode"] == 1 and plan["dummy_label"] is None
          and type(plan["probe_count"]) is int and plan["probe_count"] == 0, "wrong supplied-class arm")
    check(plan["stage82_plan_sha256"] == oracle.PLAN82_HASH
          and plan["stage82_runner_sha256"] == previous["runner_sha256"]
          and plan["label_source_sha256"] == LABEL_HASH and tuple(plan["class_labels"]) == LABELS
          and all(type(n) is int for n in plan["class_labels"]), "wrong parent or class map")
    changed = {"stage", "created_utc", "path", "class_mode", "dummy_label", "probe_count", "runner_sha256",
               "protocol", "analysis", "limits"}
    for field in previous.keys() - changed:
        check(plan[field] == previous[field], "changed matched control " + field)
    return plan["cases"]


def verify_new(index, case, plan_hash, src, row, raw):
    key = case["key"]
    check(row["origin"] == "fresh" and not row.get("previous_receipt_sha256"), "reused case " + key)
    check(row["path"] == ARM and type(row["class_mode"]) is int and row["class_mode"] == 1
          and row["dummy_label"] is None and row["probe_999_exact"] is None, "class mode " + key)
    check(type(row["provided_label"]) is int and row["provided_label"] == src["provided_label"]
          == LABELS[case["image_index"]], "wrong supplied label " + key)
    check(type(row["conditioned_steps"]) is int and row["conditioned_steps"] == row["steps"] > 0
          and type(row["dropped_steps"]) is int and row["dropped_steps"] == 0, "class steps " + key)
    shard = (index // 2) % 3
    check(type(row["shard"]) is int and SEEDS[shard] == case["seed"], "seed shard " + key)
    ids, stats = verify_case(case, plan_hash, src, row, raw, shard)
    check(stats["unmasked_errors"] == 0, "oracle missed an error " + key)
    if case["seed"] == SEEDS[0]:
        check(ids == src["reference"] and row["steps"] == src["reference_steps"],
              "historical class oracle mismatch " + key)
    return ids, stats


def collect(cases, inputs, plan_hash, folder):
    allowed = {c["key"] for c in cases}
    for path in folder.glob("*"):
        if path.suffix in (".json", ".npz") and ".partial." not in path.name:
            check(path.stem in allowed, "unexpected file " + path.name)
    hashes, results = {}, {}
    steps = 0
    for index, c in enumerate(cases):
        key = c["key"]
        path = folder / (key + ".json")
        if not path.is_file():
            continue
        raw = path.read_bytes()
        row = decode(raw)
        results[key] = verify_new(index, c, plan_hash, inputs[c["stem"]], row, path.with_suffix(".npz").read_bytes())
        steps += row["conditioned_steps"]
        hashes[key] = digest(raw)
    return hashes, results, steps


def previous_outputs(cases, controls, supplied, without, permutation_hash):
    """Recount 81 and 82 and bind the two previously published comparisons."""
    absent_crc, hash81 = oracle.previous_outputs(cases, controls, supplied)
    raw = (RUN / "stage82_token_audit.json").read_bytes()
    audit = decode(raw)
    hashes, absent_oracle, steps = oracle.collect(cases, without, oracle.PLAN82_HASH, RUN / "stage82_cases")
    check(len(hashes) == len(cases) == 300 and audit["case_sha256"] == hashes and audit["complete"] is True
          and audit["stage"] == 82 and audit["completed_cases"] == len(hashes)
          and audit["path"] == oracle.ARM and audit["plan_sha256"] == oracle.PLAN82_HASH
          and audit["audit_sha256"] == digest(Path(oracle.__file__).read_bytes())
          and audit["helper_sha256"] == {p.name: digest(p.read_bytes()) for p in oracle.HELPERS}
          and audit["source_audits"] == PINS and audit["randomization_plan_sha256"] == permutation_hash
          and audit["stage80_plan_sha256"] == crc.PLAN80_HASH and audit["stage80_audit_sha256"] == crc.AUDIT80_HASH
          and audit["stage80_public_sha256"] == crc.PUBLIC80_HASH and audit["stage81_plan_sha256"] == crc.PLAN81_HASH
          and audit["stage81_audit_sha256"] == hash81, "stage82 audit lineage")
    totals = oracle.full_summary(cases, without, absent_oracle, absent_crc)
    check(all(audit[k] == v for k, v in totals.items()) and audit["reported_dropped_steps"] == steps
          and audit["unmasked_edits"] == 0, "stage82 recount differs")
    return absent_oracle, hash81, digest(raw)


def full_summary(cases, inputs, results, supplied, without):
    groups, pairs, baseline = summarize(cases, inputs, results, TRIALS)
    baseline["path"] = ARM
    check(baseline["frames"] == baseline["exact_frames"] == 100 and not baseline["changed_ids"],
          "historical class oracle agreement")
    counts = per_image_counts(cases, results)
    coverage = oracle.mask_coverage(cases, inputs)
    masks = oracle.paired_counts(cases, inputs, supplied, results, coverage)
    classes = crc.paired_counts(cases, inputs, without, results)
    for s, rows in groups.items():
        for field in ("tokens", "masked", "masked_correct", "unmasked_errors", "before", "after", "repaired", "spoiled"):
            check(sum(v[field] for v in rows.values()) == sum(v[field] for v in counts[s]), field)
        check(all(row["masked"] == coverage[s]["oracle"] and row["unmasked_errors"] == 0
                  for row in rows.values()), "oracle mask count")
        check(classes[s]["frames"] == 150 and classes[s]["masked"] == 3 * coverage[s]["oracle"],
              "oracle class comparison")
    return dict(groups=groups, seed_pairs=pairs, historical_baseline=baseline, per_image_counts=counts,
                mask_coverage=coverage, mask_pairs_crc_to_oracle=masks, class_pairs_without_to_with=classes,
                placeholder_probe_keys=[], reported_probe_999_exact=0, all_checks_passed=True)


def audit(check_inputs=False, require_complete=False):
    check(not (check_inputs and require_complete), "choose one audit mode")
    with_class = inventory(TRIALS)
    old, supplied = crc.verify_stage80(with_class)
    crc.verify_published(old["cases"], with_class, supplied)
    prior = decode(verified(RUN / "stage81_plan.json", crc.PLAN81_HASH))
    cases = crc.check_plan(prior, old)
    controls = crc.controls(with_class)
    verify_identity(prior, controls, "run_stage81_multiseed.py")
    plan82 = decode(verified(RUN / "stage82_plan.json", oracle.PLAN82_HASH))
    oracle.check_plan(plan82, old, prior)
    without, permutation_hash = oracle.oracle_sources(with_class, cases)
    verify_identity(plan82, without, "run_stage82_multiseed.py")
    for name, pin in plan82["source_sha256"].items():
        verified(RUN / name, pin)
    inputs = supplied_sources(plan82, without)
    plan_path = RUN / "stage83_plan.json"
    if check_inputs and not plan_path.is_file():
        return dict(stage=83, plan_available=False, source_receptions=len(inputs), class_labels=list(LABELS),
                    mask_coverage=oracle.mask_coverage(cases, inputs))
    raw = verified(plan_path, PLAN83_HASH)
    plan_hash, plan = digest(raw), decode(raw)
    check_plan(plan, plan82)
    verify_identity(plan, inputs, "run_stage83_multiseed.py")
    if check_inputs:
        return dict(stage=83, plan_available=True, source_receptions=len(inputs), class_labels=list(LABELS),
                    planned=len(cases), plan_sha256=plan_hash, mask_coverage=oracle.mask_coverage(cases, inputs))
    hashes, results, steps = collect(cases, inputs, plan_hash, RUN / "stage83_cases")
    progress = dict(stage=83, plan_sha256=plan_hash, completed_cases=len(results), expected_cases=len(cases),
                    complete=len(results) == len(cases), reused_cases=0, fresh_cases=len(results),
                    counts_by_seed={str(z): sum(c["key"] in results for c in cases if c["seed"] == z) for z in SEEDS},
                    counts_by_trial={str(t): sum(c["key"] in results for c in cases if c["trial"] == t) for t in TRIALS})
    if not progress["complete"]:
        check(not require_complete, f"Partial stage83 panel: {len(results)}/{len(cases)}")
        return progress
    previous, hash81, hash82 = previous_outputs(cases, controls, supplied, without, permutation_hash)
    outcome = full_summary(cases, inputs, results, supplied, previous)
    result = dict(**progress, **outcome, path=ARM, mask_field=oracle.MASK, class_mode=1, dummy_label=None,
                  source_audits=PINS, class_labels=list(LABELS), label_source_sha256=LABEL_HASH,
                  stage80_plan_sha256=crc.PLAN80_HASH, stage80_audit_sha256=crc.AUDIT80_HASH,
                  stage80_public_sha256=crc.PUBLIC80_HASH, stage81_plan_sha256=crc.PLAN81_HASH,
                  stage81_audit_sha256=hash81, stage82_plan_sha256=oracle.PLAN82_HASH, stage82_audit_sha256=hash82,
                  randomization_plan_sha256=permutation_hash, case_sha256=hashes,
                  audit_sha256=digest(Path(__file__).read_bytes()), helper_sha256={p.name: digest(p.read_bytes()) for p in HELPERS},
                  reported_dropped_steps=0, reported_conditioned_steps=steps, distinct_receptions=len(inputs),
                  paired_stage80_cases=len(supplied), paired_stage82_cases=len(previous), positions_compared=len(results)*256,
                  historical_frames=len(inputs), matched_historical_ids=len(inputs)*256, unmasked_edits=0,
                  model_calls_by_auditor=0, paper_baseline_ready=False, deployable_receiver=False,
                  definitions="Residual TER counts all 256 positions. TER_af counts masked correct IDs divided by 256. "
                              "Mask changes compare stage80 to stage83 over the mask union, with class supplied. "
                              "Class changes compare stage82 to stage83 over the oracle mask. Counts include three "
                              "seeds per reception except mask coverage, which counts each reception once.",
                  limitations="The packet oracle requires sender truth. Class labels are supplied without transmission "
                              "cost. The same ten development images and saved receptions are reused. Conditioning "
                              "steps are runner receipts. This audit checks IDs and counts without running a model.")
    verified(plan_path, plan_hash)
    verified(RUN / "stage81_token_audit.json", hash81)
    verified(RUN / "stage82_token_audit.json", hash82)
    output = RUN / "stage83_token_audit.json"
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
