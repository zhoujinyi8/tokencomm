"""Offline development image metrics on the finite stage72 reconstructions.

--check-weights only checks the frozen identities, even before decoding is done.
--coverage-only checks stage72 output pixels and historical score availability.
The default scores all finite inputs, preserving every erasure in the counts.
No network or Cheng inference is required. The two main weights must already
exist beneath --cache-root, in the standard clip/ and torch/hub/checkpoints/ paths.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from collections import Counter
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from audit_stage71_receiver import (
    ROOT, RUN, SNR, PLAN68_SHA, check, digest, mean, normalized, reference,
    score_array, summarize_group, verified,
)
from audit_stage72_policies import POLICIES

NAMES = ("lpips_normalized", "clip_clipped")
TOLERANCE = 1e-4


def frozen_inputs():
    frozen = json.loads(verified(RUN / "stage68_boundary_plan.json", PLAN68_SHA))
    base = json.loads(verified(RUN / "stage67_endpoint_plan.json", frozen["base_plan_sha256"]))
    metric = json.loads(verified(RUN / "stage47_metrics_lock.json", base["metric_lock_sha256"]))
    return frozen, base, metric


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_weights(cache, metric):
    spec = importlib.util.find_spec("lpips")
    paths = dict(clip_weight_sha256=cache / "clip/ViT-B-32.pt",
                 alexnet_sha256=cache / "torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
                 lpips_linear_sha256=Path(spec.origin).parent / "weights/v0.1/alex.pth" if spec else None)
    checks = {}
    for name, path in paths.items():
        actual = file_sha(path) if path is not None and path.is_file() else None
        checks[name] = dict(expected=metric[name], actual=actual, matches=actual == metric[name])
    missing = [name for name in ("torch", "torchvision", "lpips", "clip", "numpy", "PIL")
               if importlib.util.find_spec(name) is None]
    return paths, dict(weights=checks, missing_packages=missing,
                       ready=not missing and all(v["matches"] for v in checks.values()))


def historical(frozen, base):
    """Key by the original image and actual output pixels. Never match by trial alone."""
    pins = {normalized(p).name: h for p, h in frozen["historical_receipt_sha256"].items()}
    clean = json.loads(verified(RUN / "stage66_perceptual.json", pins["stage66_perceptual.json"]))
    lock = json.loads(verified(RUN / "stage66_perceptual_lock.json", clean["lock_sha256"]))
    check(clean["complete"] and clean["lock_sha256"] == pins["stage66_perceptual_lock.json"] and
          lock["metric_lock_sha256"] == base["metric_lock_sha256"], "Different historical metric convention")
    old = json.loads(verified(RUN / "stage67_endpoint_metrics.json", pins["stage67_endpoint_metrics.json"]))
    check(old["plan_sha256"] == frozen["base_plan_sha256"] and old["all_checks_passed"], "Wrong stage67 metric source")
    scores = {}
    for row in clean["cases"]:
        if row["arm_id"] == base["selected_arm_id"]:
            check(row["checkpoint_sha256"] == base["checkpoint_sha256"], "Different selected arm")
            scores[row["image_index"], row["decoded_pixel_sha256"]] = ("stage66", row)
    check(len(scores) == 10, "Expected 10 clean development references")
    for i in base["native_indices"]:
        case = base["cases"][i]
        name = f"case{i:03d}.json"
        row = json.loads(verified(RUN / "stage67_endpoint_cases" / name, old["case_sha256"][name]))
        check(row["case_index"] == i and row["plan_sha256"] == frozen["base_plan_sha256"] and
              row["received_sha256"] == case["received_sha256"], name)
        if row["outcome"] == "decoded_finite":
            scores.setdefault((case["image_index"], row["pixel_sha256"]), ("stage67", row["metrics"]))
    return scores


def inventory(frozen, base):
    report_path = RUN / "stage72_policy_audit.json"
    report_data = report_path.read_bytes()
    report = json.loads(report_data)
    check(report["integrity_passed"] and not report["quality_imputed"] and
          report["checkpoint_sha256"] == base["checkpoint_sha256"], "Invalid stage72 audit")
    plan = json.loads(verified(RUN / "stage72_plan.json", report["plan_sha256"]))
    backend = json.loads(verified(RUN / "stage68_native_build.json", frozen["build_sha256"]))["binary_sha256"]
    check(plan["backend_sha256"] == report["backend_sha256"] == backend and
          plan["checkpoint_sha256"] == base["checkpoint_sha256"] and
          plan["manifest_sha256"] == report["manifest_sha256"], "Stage72 plan mismatch")
    manifest = json.loads(verified(RUN / "stage70_header_manifest.json", plan["manifest_sha256"]))
    details = json.loads(verified(RUN / "stage72_policy_details.json", report["detail_sha256"]))
    policies, pins = details["policies"], details["receipt_sha256"]
    check(set(policies) == set(POLICIES) and len(pins) == report["distinct_decodes"], "Stage72 coverage changed")
    receipts, jobs = {}, {}
    for policy, rows in policies.items():
        check(len(rows) == len(base["cases"]) == 300, policy)
        for i, row in enumerate(rows):
            orig, case = base["cases"][i], manifest["cases"][i]
            frame = case if policy == "header" else case["alternatives"][policy]
            check(i == row["case_index"] and all(row[k] == orig[k] == case[k] for k in
                  ("case_index", "image_index", "trial", "snr_db")), "Coordinate mismatch")
            h = row["received_sha256"]
            check(h == frame["received_sha256"] and row["byte_exact"] == frame["byte_exact"]
                  and len(h) == 64 and all(ch in "0123456789abcdef" for ch in h), "Received input mismatch")
            path = RUN / "stage72_cases" / (h + ".json")
            if h not in receipts:
                rec = json.loads(verified(path, pins[h]))
                check(rec["received_sha256"] == h and rec["backend_sha256"] == backend and
                      rec["checkpoint_sha256"] == base["checkpoint_sha256"] and
                      rec["model_state_unchanged"] is True, path)
                receipts[h] = rec
            rec = receipts[h]
            check(row["outcome"] == rec["outcome"] and row["pixel_sha256"] == rec.get("pixel_sha256"), path)
            key = (row["image_index"], h)
            if row["outcome"] == "decoded_finite":
                if key not in jobs:
                    psnr = score_array(path.with_suffix(".npz"), rec, orig)
                    jobs[key] = (orig, rec, path.with_suffix(".npz"), psnr)
                check(abs(row["psnr_db"] - jobs[key][3]) < 1e-6, path)
            else:
                check(row["psnr_db"] is None and not row["byte_exact"], path)
        for snr in SNR:
            group = summarize_group([r for r in rows if r["snr_db"] == snr])
            recorded = report["per_policy"][policy]["per_snr"][str(snr)]
            check(all(group[n] == recorded[n] for n in ("decoded", "erasures", "counts")), policy)
    check(set(receipts) == set(pins), "Missing or extra stage72 inputs")
    return policies, jobs, digest(report_data), report["detail_sha256"]


def offline_score(paths, jobs, threads, batch):
    """Load verified local checkpoints only. Block any fallback download by Torch."""
    if not jobs:
        return {}
    import torch
    import numpy as np
    import clip
    import lpips
    from torchvision import transforms

    def offline(*args, **kwargs):
        raise RuntimeError("Downloads disabled for stage74")

    torch.set_num_threads(threads)
    torch.hub.set_dir(str(paths["alexnet_sha256"].parent.parent))
    with patch.object(torch.hub, "download_url_to_file", offline):
        metric = lpips.LPIPS(net="alex", model_path=str(paths["lpips_linear_sha256"]), verbose=False).eval()
    model, process = clip.load(str(paths["clip_weight_sha256"]), device="cpu")
    model.eval()
    to_pil = transforms.ToPILImage()

    def encode(images):
        return model.encode_image(torch.stack([process(to_pil(v)) for v in images]))

    images, features, scores = {}, {}, {}
    keys = sorted(jobs)
    with torch.inference_mode():
        for start in range(0, len(keys), batch):
            todo = keys[start:start + batch]
            decoded, source, vectors = [], [], []
            for key in todo:
                case, result, path, psnr = jobs[key]
                image = case["original_image_sha256"]
                if image not in images:
                    original = reference(ROOT / normalized(case["original_image_path"]), image)
                    images[image] = torch.from_numpy(original[0].astype(np.float32))
                    features[image] = encode([images[image]])[0]
                with np.load(io.BytesIO(verified(path, result["array_sha256"])), allow_pickle=False) as data:
                    pixels = data["pixels"]
                check(digest(pixels.tobytes()) == result["pixel_sha256"], path)
                source.append(images[image])
                vectors.append(features[image])
                decoded.append(torch.from_numpy(pixels[0]))
            x, y = torch.stack(source), torch.stack(decoded)
            distances = metric(x, y, normalize=True).reshape(len(todo), -1).mean(1)
            cosines = torch.nn.functional.cosine_similarity(torch.stack(vectors), encode(decoded), dim=1)
            for key, distance, cosine in zip(todo, distances.tolist(), cosines.tolist()):
                check(math.isfinite(distance) and distance >= 0 and -1.00001 <= cosine <= 1.00001, key)
                scores[key] = dict(lpips_normalized=distance, clip_clipped=cosine)
            print(f"Scored {len(scores)}/{len(jobs)} finite input and reference pairs", flush=True)
    return scores


def summarize(rows, scores):
    finite = [r for r in rows if r["outcome"] == "decoded_finite"]
    pairs = [scores[r["image_index"], r["received_sha256"]] for r in finite]
    return dict(frames=len(rows), decoded=len(finite), erasures=len(rows)-len(finite),
                conditional_mean={n: mean([v[n] for v in pairs]) for n in NAMES})


def paired(left, right, scores):
    joint = [(a, b) for a, b in zip(left, right, strict=True)
             if a["outcome"] == b["outcome"] == "decoded_finite"]
    changed = [(a, b) for a, b in joint if a["received_sha256"] != b["received_sha256"]]

    def delta(pairs):
        return {n: mean([scores[b["image_index"], b["received_sha256"]][n] -
                         scores[a["image_index"], a["received_sha256"]][n] for a, b in pairs]) for n in NAMES}

    return dict(jointly_finite=len(joint), changed_jointly_finite=len(changed),
                mean_delta=delta(joint), changed_input_mean_delta=delta(changed))


def evaluate(*, cache, batch, coverage=False, weights_only=False):
    frozen, base, metric = frozen_inputs()
    paths, status = check_weights(cache, metric)
    if weights_only:
        print(json.dumps(status, indent=2))
        return status
    if not coverage and not status["ready"]:
        raise RuntimeError("Cannot score offline. Run --check-weights for missing or mismatched files.")
    policies, jobs, receipt, details = inventory(frozen, base)
    previous = historical(frozen, base)
    overlap = {}
    for key, (case, rec, _, psnr) in jobs.items():
        old = previous.get((case["image_index"], rec["pixel_sha256"]))
        if old:
            check(abs(psnr - old[1]["psnr_decoded"]) < TOLERANCE, "Same pixel hash with different reference")
            overlap[key] = old
    result = dict(stage=74, evaluation_sha256=file_sha(Path(__file__)), stage72_audit_sha256=receipt,
                  stage72_details_sha256=details, metric_lock_sha256=base["metric_lock_sha256"],
                  checkpoint_sha256=base["checkpoint_sha256"], preflight=status, finite_input_reference_pairs=len(jobs),
                  historical_pixel_matches=dict(Counter(v[0] for v in overlap.values())),
                  new_scores_required_for_full_coverage=len(jobs)-len(overlap), no_failure_imputation=True,
                  complete=False, paper_baseline_ready=False, full_paper_reproduction_complete=False)
    if coverage:
        print(json.dumps(result, indent=2))
        return result
    scores = offline_score(paths, jobs, base["metric_threads"], batch)
    check(set(scores) == set(jobs), "Incomplete finite output coverage")
    diffs = {n: max((abs(scores[k][n]-old[n]) for k, (_, old) in overlap.items()), default=None) for n in NAMES}
    check(all(v is None or v <= TOLERANCE for v in diffs.values()), "Perceptual reference mismatch")
    rows = []
    for key, score in sorted(scores.items()):
        case, rec, _, psnr = jobs[key]
        rows.append(dict(image_index=case["image_index"], received_sha256=rec["received_sha256"],
                         pixel_sha256=rec["pixel_sha256"], psnr_db=psnr, **score))
    per_policy = {p: dict(summarize(items, scores), per_snr={
        str(snr): summarize([r for r in items if r["snr_db"] == snr], scores) for snr in SNR})
        for p, items in policies.items()}
    paired_deltas = {f"{b}_minus_{a}": {str(snr): paired(
        [r for r in policies[a] if r["snr_db"] == snr], [r for r in policies[b] if r["snr_db"] == snr], scores)
        for snr in SNR} for a, b in combinations(POLICIES, 2)}
    versions = {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "lpips", "numpy", "Pillow")}
    versions["clip_source_sha256"] = file_sha(Path(importlib.util.find_spec("clip").origin).parent / "clip.py")
    result.update(per_policy=per_policy, paired_deltas=paired_deltas, offline_scored_pairs=len(scores),
                  max_abs_difference_against_history=diffs, absolute_tolerance=TOLERANCE,
                  metric_threads=base["metric_threads"], batch_size=batch, versions=versions, scores=rows, complete=True,
                  scope="Development set only. Mean LPIPS Alex (normalize=True) and PIL CLIP ViT-B/32 cosine "
                        "conditional on finite decoding. Paired differences condition on jointly finite decodes. "
                        "Policies have different transmission costs. Identical inputs share scores.")
    output = RUN / "stage74_perceptual.json"
    temp = output.with_suffix(".tmp.json")
    temp.write_bytes(json.dumps(result, indent=2, allow_nan=False).encode())
    os.replace(temp, output)
    print(json.dumps({p: {k: v for k, v in summary.items() if k != "per_snr"}
                      for p, summary in per_policy.items()}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=Path.home() / ".cache")
    parser.add_argument("--batch-size", type=int, choices=range(1, 9), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-weights", action="store_true")
    mode.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    evaluate(cache=args.cache_root.resolve(), batch=args.batch_size, coverage=args.coverage_only,
             weights_only=args.check_weights)
