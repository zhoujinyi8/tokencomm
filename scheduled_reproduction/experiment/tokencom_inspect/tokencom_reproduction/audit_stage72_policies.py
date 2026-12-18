"""Cheng ARQ policy comparison on saved unique decodes. Requires no model imports.

First run with --check-inputs to inspect the hash inventory. A full audit requires
all case receipts, and compares shared inputs against both stage68 passes when
the stage68 audit is present. Reuse within a pass is never counted as replay.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from audit_stage71_receiver import (
    ROOT, RUN, SNR, PLAN68_SHA, BOUNDARY, check, digest, mean, normalized,
    paired_stats, score_array, summarize_group, verified,
)
from cheng_endpoint_policy import header_gate
from cheng_stream_container import unpack

POLICIES = ("header", "header_z", "header_front")
OUTCOMES = BOUNDARY | {"decoded_finite", "invalid_pixels", "native_exception"}


def inventory():
    source = (RUN / "stage70_header_manifest.json").read_bytes()
    manifest = json.loads(source)
    spec = json.loads(verified(RUN / "stage70_header_plan.json", manifest["plan_sha256"]))
    check(spec["snr_db"] == list(SNR) and spec["num_cases"] == 300, "Unexpected stage70 scope")
    frozen = json.loads(verified(RUN / "stage68_boundary_plan.json", PLAN68_SHA))
    stage67 = json.loads(verified(RUN / "stage67_endpoint_plan.json", frozen["base_plan_sha256"]))
    check(manifest["checkpoint_sha256"] == frozen["checkpoint_sha256"], "Stage70 checkpoint differs")
    check(manifest["primary_policy"] == "header" and len(manifest["cases"]) == 300, "Bad primary policy")
    by_hash = defaultdict(list)
    for i, case in enumerate(manifest["cases"]):
        previous = stage67["cases"][i]
        keys = ("case_index", "image_index", "trial", "snr_db", "original_image_sha256", "original_container_sha256")
        check(i == case["case_index"] and all(case[k] == previous[k] for k in keys), f"Coordinates differ at {i}")
        for policy in POLICIES:
            frame = case if policy == "header" else case["alternatives"][policy]
            h = frame["received_sha256"]
            path = ROOT / normalized(frame["received_path"])
            received = verified(path, h)
            check(header_gate(received) == frame["gate"] and frame["gate"]["eligible"], path)
            check(frame["byte_exact"] == (case["original_container_sha256"] == h), path)
            check(frame["forward_qam_symbols"] == frame["total_packet_attempts"] * 26, path)
            by_hash[h].append((case, policy, frame))
    check(sum(map(len, by_hash.values())) == 900, "Incomplete stage70 inventory")
    return digest(source), frozen, stage67, by_hash


def compare_previous(receipts, stage67, backend):
    path = RUN / "stage68_boundary_audit.json"
    if not path.is_file():
        return dict(available=False, reason="stage68 paired audit not present")
    data = path.read_bytes()
    old = json.loads(data)
    check(old["all_checks_passed"] and old["plan_sha256"] == PLAN68_SHA and old["clean_reference_exact"] == 110,
          "Invalid stage68 audit or clean gate")
    pinned = {normalized(name).as_posix(): h for name, h in old["case_receipt_sha256"].items()}
    result = dict(available=True, stage68_audit_sha256=digest(data), by_pass={})
    for phase in ("pass1", "pass2"):
        groups = defaultdict(list)
        for i in stage67["native_indices"]:
            h = stage67["cases"][i]["received_sha256"]
            if h not in receipts:
                continue
            rel = f"stage68_cases/{phase}_case{i:03d}.json"
            row = json.loads(verified(RUN / rel, pinned[rel]))
            check(row["case_index"] == i and row["input_sha256"] == h and row["backend_sha256"] == backend
                  and row["phase"] == phase and row["plan_sha256"] == PLAN68_SHA, rel)
            groups[h].append((i, row))
        comparison = Counter()
        has_distinct_pid = 0
        changed = []
        for h, previous in groups.items():
            cur = receipts[h]
            pid = cur.get("pid", cur.get("worker_pid"))
            has_distinct_pid += int(pid is not None and all(pid != row["pid"] for _, row in previous))
            states = {(row["outcome"], row.get("pixel_sha256")) for _, row in previous}
            outcomes = {status for status, _ in states}
            if len(states) > 1:
                kind = "previous_results_disagree"
            elif cur["outcome"] not in outcomes:
                kind = "status_changed"
            elif cur["outcome"] != "decoded_finite":
                kind = "same_erasure"
            elif (cur["outcome"], cur["pixel_sha256"]) in states:
                kind = "pixels_exact"
            else:
                kind = "pixels_changed"
            comparison[kind] += 1
            if kind not in ("pixels_exact", "same_erasure"):
                changed.append(dict(received_sha256=h, previous_indices=[i for i, _ in previous], difference=kind))
        result["by_pass"][phase] = dict(shared_unique_inputs=len(groups), counts=dict(comparison),
                                        different_pid_observed=has_distinct_pid, discrepancies=changed)
    return result


def coverage(rows):
    decoded = [r for r in rows if r["outcome"] == "decoded_finite"]
    corrupted = [r for r in decoded if not r["byte_exact"]]
    return dict(byte_exact=sum(r["byte_exact"] for r in rows),
                decoded_corrupted=len(corrupted),
                conditional_corrupted_psnr_db=mean([r["psnr_db"] for r in corrupted]),
                distinct_inputs=len({r["received_sha256"] for r in rows}),
                mean_forward_qam_symbols=mean([r["forward_qam_symbols"] for r in rows]),
                mean_logical_feedback_events=mean([r["logical_feedback_events"] for r in rows]))


def aggregate(rows):
    check(len(rows) == 300 and {r["case_index"] for r in rows} == set(range(300)), "Incomplete policy")
    groups = {}
    for snr in SNR:
        group = [r for r in rows if r["snr_db"] == snr]
        summary = summarize_group(group)
        summary.update(coverage(group))
        groups[str(snr)] = summary
    return dict(frames=len(rows), **coverage(rows),
                decoded=sum(g["decoded"] for g in groups.values()),
                erasures=sum(g["erasures"] for g in groups.values()), counts=dict(Counter(r["outcome"] for r in rows)),
                conditional_mean_psnr_db=mean([r["psnr_db"] for r in rows if r["outcome"] == "decoded_finite"]),
                per_snr=groups)


def paired_group(left, right):
    check(len(left) == len(right) == 50 and all(a["case_index"] == b["case_index"]
          for a, b in zip(left, right)), "Policy coordinates differ")
    pairs = list(zip(left, right))
    changed = [(a, b) for a, b in pairs if a["received_sha256"] != b["received_sha256"]]
    return dict(identical_inputs_reused=len(pairs)-len(changed), changed_inputs=len(changed),
                net_decoded_gain=sum((b["outcome"] == "decoded_finite") - (a["outcome"] == "decoded_finite")
                                     for a, b in pairs),
                mean_forward_qam_delta=mean([b["forward_qam_symbols"]-a["forward_qam_symbols"] for a, b in pairs]),
                changed_input_pairs=paired_stats(changed), all_coordinate_pairs=paired_stats(pairs))


def audit():
    manifest_sha, frozen, stage67, inputs = inventory()
    plan_data = (RUN / "stage72_plan.json").read_bytes()
    plan = json.loads(plan_data)
    backend = json.loads(verified(RUN / "stage68_native_build.json", frozen["build_sha256"]))["binary_sha256"]
    check(plan["manifest_sha256"] == manifest_sha and plan["checkpoint_sha256"] == frozen["checkpoint_sha256"]
          and plan["backend_sha256"] == backend, "Cannot mix checkpoints, manifests or diagnostic backends")
    clean_pixels = {c["sha256"]: c["expected_pixel_sha256"] for c in frozen["clean"]}
    cache = RUN / "stage72_cases"
    receipts, hashes = {}, {}
    rows = {p: [] for p in POLICIES}
    for h, visits in sorted(inputs.items()):
        path = cache / (h + ".json")
        data = path.read_bytes()
        result = json.loads(data)
        check(result["received_sha256"] == h and result["checkpoint_sha256"] == plan["checkpoint_sha256"]
              and result["backend_sha256"] == backend and result["model_state_unchanged"] is True, path)
        check(result["outcome"] in OUTCOMES, f"Unknown outcome in {path}")
        hashes[h] = digest(data)
        receipts[h] = result
        scores = {}
        if result["outcome"] == "boundary_eof" and result.get("error"):
            match = re.fullmatch(r"boundary_eof: site=(\S+) consumed_bytes=(\d+) available_bytes=(\d+)", result["error"])
            check(match and match[2] == match[3], path)
            source = ROOT / normalized(visits[0][2]["received_path"])
            check(int(match[3]) in [len(s) for s in unpack(source.read_bytes())["streams"]], path)
        if result["outcome"] != "decoded_finite":
            check(not result.get("array_sha256") and not result.get("pixel_sha256"), path)
        for case, policy, frame in visits:
            if frame["byte_exact"]:
                check(result["outcome"] == "decoded_finite" and result["pixel_sha256"] == clean_pixels[h], path)
            image = case["original_image_sha256"]
            if result["outcome"] == "decoded_finite" and image not in scores:
                scores[image] = score_array(path.with_suffix(".npz"), result, case)
            row = {k: case[k] for k in ("case_index", "image_index", "trial", "snr_db")}
            row.update({k: frame[k] for k in ("received_sha256", "byte_exact", "forward_qam_symbols", "logical_feedback_events")})
            row.update(outcome=result["outcome"], psnr_db=scores.get(image), pixel_sha256=result.get("pixel_sha256"))
            rows[policy].append(row)
    for items in rows.values():
        items.sort(key=lambda r: r["case_index"])
    pairs = {}
    for first, second in combinations(POLICIES, 2):
        pairs[f"{second}_minus_{first}"] = {
            str(snr): paired_group([r for r in rows[first] if r["snr_db"] == snr],
                                   [r for r in rows[second] if r["snr_db"] == snr]) for snr in SNR}
    details = json.dumps(dict(receipt_sha256=hashes, policies=rows), indent=2, allow_nan=False).encode()
    results = dict(stage=72, integrity_passed=True, manifest_sha256=manifest_sha,
                   plan_sha256=digest(plan_data), checkpoint_sha256=plan["checkpoint_sha256"],
                   backend_sha256=backend, audit_sha256=digest(Path(__file__).read_bytes()),
                   metric_helper_sha256=digest((ROOT / "audit_stage71_receiver.py").read_bytes()),
                   distinct_decodes=len(inputs), policy_frames=900, reused_occurrences=900-len(inputs),
                   unique_outcomes=dict(Counter(v["outcome"] for v in receipts.values())),
                   per_policy={p: aggregate(items) for p, items in rows.items()}, paired_deltas=pairs,
                   stage68_shared_inputs=compare_previous(receipts, stage67, backend),
                   detail_sha256=digest(details), quality_imputed=False, independent_replay_all_inputs=False,
                   paper_baseline_ready=False, feedback_airtime_included=False,
                   interpretation="One actual decode per unique received container. Identical hashes across policies reuse results. "
                                  "PSNR means are conditional on success. Paired score differences use jointly finite frames only. "
                                  "Different forward costs and unknown feedback airtime preclude a matched-resource claim.")
    (RUN / "stage72_policy_details.json").write_bytes(details)
    output = RUN / "stage72_policy_audit.json"
    output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Verify local received containers without model outputs")
    if parser.parse_args().check_inputs:
        sha, _, _, inputs = inventory()
        print(json.dumps(dict(manifest_sha256=sha, distinct_inputs=len(inputs), policy_frames=sum(map(len, inputs.values())))))
    else:
        summary = audit()
        print(json.dumps({p: {k: v for k, v in result.items() if k != "per_snr"}
                          for p, result in summary["per_policy"].items()}, indent=2))
