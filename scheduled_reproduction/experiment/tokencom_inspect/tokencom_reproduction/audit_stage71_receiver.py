"""Recompute conditional PSNR, coverage and paired replay changes from saved Cheng outputs.

Run without flags to audit stage 67 alone. Add --bounded after the gate and both
diagnostic passes complete. Uses no Torch model and does not alter previous runs.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from cheng_endpoint_policy import header_gate
from cheng_stream_container import unpack

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
SNR = (6., 6.5, 7., 7.5, 8., 9.)
SUCCESS = {"clean_reference", "decoded_finite"}
BOUNDARY = {"boundary_eof", "boundary_format", "boundary_bypass_width"}
ERASURES = BOUNDARY | {"erasure_parser", "erasure_length", "erasure_geometry",
                      "invalid_pixels", "erasure_invalid_pixels", "native_exception"}
PLAN68_SHA = "65601b4d1be7444fba6f27ba7f62148e7fec98aba0b303bd5290e32d51c8f651"


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    blob = path.read_bytes()
    check(digest(blob) == expected, f"File identity mismatch at {path}")
    return blob


def normalized(path):
    return Path(path.replace("\\", "/"))


def mean(values):
    return math.fsum(values) / len(values) if values else None


def summarize_group(rows):
    """Accept one complete 10-image × 5-trial group, for any receiver policy."""
    coords = {(r["image_index"], r["trial"]) for r in rows}
    check(len(rows) == 50 and coords == {(i, j) for i in range(10) for j in range(5)},
          "Require exactly 50 distinct development coordinates")
    check(len({r["snr_db"] for r in rows}) == 1, "Mixed SNRs")
    scores = []
    for row in rows:
        status, score = row["outcome"], row["psnr_db"]
        check(status in SUCCESS | ERASURES, f"Unknown or infrastructure outcome {status}")
        if status in SUCCESS:
            check(score is not None and math.isfinite(score), "Missing or nonfinite PSNR")
            scores.append(score)
        else:
            check(score is None, "An erasure cannot receive a score")
    return dict(frames=len(rows), decoded=len(scores), erasures=len(rows)-len(scores),
                counts=dict(Counter(r["outcome"] for r in rows)),
                conditional_mean_psnr_db=mean(scores),
                whole_group_mean_psnr_db=mean(scores) if len(scores) == len(rows) else None)


@lru_cache(maxsize=10)
def reference(path, expected):
    import io
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(verified(path, expected))) as image:
        image = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        return (np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.).astype(np.float64)


def score_array(path, result, case):
    import io
    import numpy as np
    data = verified(path, result["array_sha256"])
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        pixels = arrays["pixels"]
    check(pixels.shape == (1, 3, 256, 256) and pixels.dtype == np.dtype("<f4")
          and np.isfinite(pixels).all() and 0 <= pixels.min() <= pixels.max() <= 1, path)
    check(digest(pixels.tobytes()) == result["pixel_sha256"], path)
    original = reference(ROOT / normalized(case["original_image_path"]), case["original_image_sha256"])
    mse = float(np.mean((pixels - original) ** 2))
    check(mse > 0, "Unexpected zero-MSE input")
    return -10 * math.log10(mse)


def category(a, b):
    if a["outcome"] != b["outcome"]:
        return "status_changed"
    if a["outcome"] in SUCCESS:
        return "pixels_exact" if a["pixel_sha256"] == b["pixel_sha256"] else "pixels_changed"
    return "same_erasure"


def paired_stats(pairs):
    common = [(a, b) for a, b in pairs if a["outcome"] in SUCCESS and b["outcome"] in SUCCESS]
    diffs = [b["psnr_db"] - a["psnr_db"] for a, b in common]
    return dict(pairs=len(pairs), outcomes=dict(Counter(category(a, b) for a, b in pairs)),
                both_finite=len(common), paired_mean_psnr_delta_db=mean(diffs),
                paired_mean_absolute_psnr_delta_db=mean(list(map(abs, diffs))),
                paired_max_absolute_psnr_delta_db=max(map(abs, diffs), default=None),
                first_only_finite=sum(a["outcome"] in SUCCESS and b["outcome"] not in SUCCESS for a, b in pairs),
                second_only_finite=sum(a["outcome"] not in SUCCESS and b["outcome"] in SUCCESS for a, b in pairs))


def classify_damage(received, original):
    """Attribute only byte differences. No implication of a causal decoder failure."""
    if received[:34] != original[:34]:
        return "header_changed", None
    streams = zip(unpack(received)["streams"], unpack(original)["streams"])
    errors = [sum((x ^ y).bit_count() for x, y in zip(a, b, strict=True)) for a, b in streams]
    return ("both" if all(errors) else "y_only" if errors[0] else "z_only" if errors[1] else "exact"), errors


def audit(bounded=False):
    frozen = json.loads(verified(RUN / "stage68_boundary_plan.json", PLAN68_SHA))
    history = {normalized(p).name: h for p, h in frozen["historical_receipt_sha256"].items()}

    def old(name):
        return json.loads(verified(RUN / name, history[name]))

    base = old("stage67_endpoint_plan.json")
    original_sha = history["stage67_endpoint_plan.json"]
    check(original_sha == frozen["base_plan_sha256"], "Wrong base plan")
    reps = old("stage67_replication_audit.json")
    pairs67 = {row["case_index"]: row for row in reps["rows"]}
    check(len(pairs67) == len(reps["rows"]) == 52 and set(pairs67) == set(base["native_indices"]),
          "Mismatch in stage67 paired indices")
    metrics = old("stage67_endpoint_metrics.json")
    clean = {v["image_index"]: v for v in old("stage66_perceptual.json")["cases"]
             if v["arm_id"] == base["selected_arm_id"]}
    streams = {s["image_index"]: verified(ROOT / normalized(s["container_path"]), s["container_sha256"])
               for s in old("stage66_transport_plan.json")["streams"]}
    check(len(streams) == len(clean) == 10 and len(base["cases"]) == 300, "Development manifest mismatch")
    sources = {"stage68_boundary_plan.json": PLAN68_SHA, "stage67_endpoint_plan.json": original_sha,
               "stage67_replication_audit.json": history["stage67_replication_audit.json"],
               "stage67_endpoint_metrics.json": history["stage67_endpoint_metrics.json"],
               "stage66_perceptual.json": history["stage66_perceptual.json"],
               "stage66_transport_plan.json": history["stage66_transport_plan.json"]}
    if bounded:
        path = RUN / "stage68_boundary_audit.json"
        evidence = path.read_bytes()
        audit68 = json.loads(evidence)
        check(audit68["all_checks_passed"] and audit68["clean_reference_exact"] == len(frozen["clean"]) == 110
              and audit68["plan_sha256"] == PLAN68_SHA, "Missing clean compatibility audit")
        actual_receipts = {normalized(name).as_posix(): h for name, h in audit68["case_receipt_sha256"].items()}
        backend = json.loads(verified(RUN / "stage68_native_build.json", frozen["build_sha256"]))["binary_sha256"]
        sources[path.name] = digest(evidence)
    rows = []
    for i, case in enumerate(base["cases"]):
        image = case["image_index"]
        coord = {key: case[key] for key in ("case_index", "image_index", "trial", "snr_db")}
        check(i == case["case_index"] and case["snr_db"] in SNR, coord)
        name = f"case{i:03d}.json"
        received = verified(ROOT / normalized(case["received_path"]), case["received_sha256"])
        check(header_gate(received) == case["gate"] and (received == streams[image]) == case["byte_exact"], coord)
        check(digest(streams[image]) == case["original_container_sha256"] == clean[image]["container_sha256"], coord)
        check(clean[image]["checkpoint_sha256"] == base["checkpoint_sha256"], coord)
        metric = json.loads(verified(RUN / "stage67_endpoint_cases" / name, metrics["case_sha256"][name]))
        check(metric["plan_sha256"] == original_sha and metric["received_sha256"] == case["received_sha256"]
              and all(metric[k] == v for k, v in coord.items()), coord)
        row = dict(coord, byte_exact=case["byte_exact"])
        if i in pairs67:
            check(case["gate"]["eligible"] and (case["byte_exact"] == (i in base["positive_control_indices"])), coord)
            row["damage"], row["bit_errors_y_z"] = classify_damage(received, streams[image])
            for key, directory, pin in (("old1", "stage67_native", "first_receipt_sha256"),
                                        ("old2", "stage67_batch_replay", "second_receipt_sha256")):
                path = RUN / directory / name
                rec = json.loads(verified(path, pairs67[i][pin]))
                check(rec["case_index"] == i and rec["plan_sha256"] == original_sha
                      and rec["received_sha256"] == case["received_sha256"], path)
                result = rec["child_result"]
                check(result["outcome"] == rec["outcome"] and result["checkpoint_sha256"] == base["checkpoint_sha256"], path)
                row[key] = dict(outcome=rec["outcome"], psnr_db=None)
                if rec["outcome"] == "decoded_finite":
                    score = score_array(path.with_suffix(".npz"), result, case)
                    check(abs(score-result["psnr_decoded"]) < 1e-4, path)
                    row[key].update(psnr_db=score, pixel_sha256=result["pixel_sha256"])
            label = category(row["old1"], row["old2"])
            check((label != "status_changed") == pairs67[i]["outcome_equal"]
                  and (label == "pixels_changed") == (pairs67[i]["pixel_hash_equal"] is False), coord)
            row["original_replay"] = label
            if bounded:
                for phase in ("pass1", "pass2"):
                    rel = f"stage68_cases/{phase}_{name}"
                    path = RUN / rel
                    result = json.loads(verified(path, actual_receipts[rel]))
                    check(result["case_index"] == i and result["phase"] == phase and result["plan_sha256"] == PLAN68_SHA
                          and result["backend_sha256"] == backend and result["input_sha256"] == case["received_sha256"]
                          and result["model_state_unchanged"], path)
                    row[phase] = dict(outcome=result["outcome"], psnr_db=None)
                    if result["outcome"] == "decoded_finite":
                        score = score_array(path.with_suffix(".npz"), result, case)
                        row[phase].update(psnr_db=score, pixel_sha256=result["pixel_sha256"])
                row["bounded_replay"] = category(row["pass1"], row["pass2"])
            if case["byte_exact"]:
                for key in (("old1", "old2", "pass1", "pass2") if bounded else ("old1", "old2")):
                    check(row[key]["pixel_sha256"] == clean[image]["decoded_pixel_sha256"], coord)
        if case["byte_exact"] or not case["gate"]["eligible"]:
            ref = dict(outcome=case["gate"]["outcome"], psnr_db=None)
            if case["byte_exact"]:
                ref = dict(outcome="clean_reference", psnr_db=clean[image]["psnr_decoded"],
                           pixel_sha256=clean[image]["decoded_pixel_sha256"])
            for key in (("old1", "old2", "pass1", "pass2") if bounded else ("old1", "old2")):
                row[key] = ref
        check(row["old1"]["outcome"] == metric["outcome"], coord)
        if metric["metrics"] is not None:
            check(abs(row["old1"]["psnr_db"] - metric["metrics"]["psnr_decoded"]) < 1e-4, coord)
        else:
            check(row["old1"]["psnr_db"] is None, coord)
        rows.append(row)
    damaged = [v for v in rows if "original_replay" in v and not v["byte_exact"]]
    check(len(damaged) == 50, "Corrupted cases differ from frozen plan")
    unstable = [v for v in damaged if v["original_replay"] in ("status_changed", "pixels_changed")]
    summary = dict(stage=71, source_sha256=digest(Path(__file__).read_bytes()), inputs=sources,
                   integrity_passed=True, bounded_comparison_completed=bounded,
                   native_inputs=len(pairs67), damaged_inputs=len(damaged), clean_controls=len(pairs67)-len(damaged),
                   historical_instability=[v["case_index"] for v in unstable],
                   original_replay=paired_stats([(v["old1"], v["old2"]) for v in damaged]),
                   original_by_damage={d: paired_stats([(v["old1"], v["old2"]) for v in damaged if v["damage"] == d])
                                       for d in sorted({v["damage"] for v in damaged})},
                   per_snr={}, no_new_model_inference=True, no_failure_imputation=True,
                   clean_reference_scores="Frozen stage66 PSNR, counted once per exact reception",
                   original_reproducibility_passed=False, paper_baseline_ready=False,
                   interpretation="Post hoc paired diagnostics on ten development images. Associations cannot establish causality.")
    for snr in SNR:
        group = [v for v in rows if v["snr_db"] == snr]
        by_pass = {k: summarize_group([dict(row, **row[k]) for row in group])
                   for k in (("old1", "old2", "pass1", "pass2") if bounded else ("old1", "old2"))}
        by_pass["original_unstable"] = sum(v["snr_db"] == snr for v in unstable)
        if bounded:
            by_pass["bounded_paired"] = paired_stats([(v["pass1"], v["pass2"]) for v in group])
        summary["per_snr"][str(snr)] = by_pass
    if bounded:
        summary["bounded_replay"] = paired_stats([(v["pass1"], v["pass2"]) for v in damaged])
        summary["bounded_vs_historical"] = {}
        for key in ("pass1", "pass2"):
            intersection = [v["case_index"] for v in unstable if v[key]["outcome"] in BOUNDARY]
            summary["bounded_vs_historical"][key] = dict(
                unstable_boundary_indices=intersection, unstable_boundary_count=len(intersection),
                unstable_nonboundary_indices=[v["case_index"] for v in unstable if v["case_index"] not in intersection],
                boundary_in_previously_stable=sum(v[key]["outcome"] in BOUNDARY and v["original_replay"]
                                                 in ("same_erasure", "pixels_exact") for v in damaged),
                by_original_replay={kind: dict(Counter(v[key]["outcome"] for v in damaged if v["original_replay"] == kind))
                                    for kind in sorted({v["original_replay"] for v in damaged})},
                vs_original={old_key: paired_stats([(v[old_key], v[key]) for v in damaged]) for old_key in ("old1", "old2")})
    summary["native_rows"] = [v for v in rows if "original_replay" in v]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounded", action="store_true", help="Also verify paired stage68 results after the full clean compatibility gate")
    args = parser.parse_args()
    report = audit(args.bounded)
    output = RUN / ("stage71_bounded_comparison.json" if args.bounded else "stage71_historical_replay.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("native_rows", "per_snr")}, indent=2))
