"""Five-reception extension of frozen stage79 scoring.

Default scoring and --follow require a verified stage79 summary. Use --rescore
when starting a fresh stage80 run to measure every unique image/output pair
again. Resume and --verify-only use the mode recorded in the stage80 lock.
--check-inputs, --verify-only and verification of stage79 load no models.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

import score_stage79 as s
from score_stage79 import RUN, ROOT, BASE, TOL, arrays, check, digest, ids_hash, load, save, sha, verified

PLAN = RUN / "stage80_plan.json"
CASES = RUN / "stage80_cases"
SCORES = RUN / "stage80_scores"
CACHE = RUN / "stage80_score_cache"
LOCK = RUN / "stage80_score_lock.json"
PROGRESS = RUN / "stage80_score_progress.json"
SUMMARY = RUN / "stage80_score_summary.json"
SCORER79 = "1353e3b558d0038bfeb3b15293cd04eee72bf0dee8a66e8be276be5ccef1feb1"
TRIALS = tuple(range(5))
SNRS = (6., 8.)


def plan_and_sources():
    check(sha(Path(s.__file__)) == SCORER79, "stage79 scorer changed")
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    previous = load(s.PLAN, s.PLAN79_SHA)
    audit79 = load(RUN / "stage79_token_audit.json", plan["stage79_audit_sha256"])
    check(plan["stage"] == 80 and plan["stage79_plan_sha256"] == s.PLAN79_SHA and
          audit79["all_checks_passed"] and len(audit79["case_sha256"]) == 60, "trial 1 provenance")
    check(plan["trials"] == list(TRIALS) and plan["expected_cases"] == 300 and
          all(plan[k] == previous[k] for k in ("path", "class_mode", "snr_db", "generation_parameters", "seeds",
                                               "images", "weights", "author_source_sha256")), "changed design")
    cases = plan["cases"]
    grid = {(c["image_index"], c["snr_db"], c["trial"], c["seed"]) for c in cases}
    check(grid == set(product(range(10), SNRS, TRIALS, previous["seeds"])) and
          len({c["key"] for c in cases}) == len(cases) == 300, "incomplete design")
    _, old_histories, files, old_lock = s.prepare()
    frozen = load(RUN / "stage62_matched_recovery_lock.json", s.PIN62)
    audit = load(RUN / "stage61_matched_padded_input_audit.json", frozen["input_audit_sha256"])
    ledger = load(RUN / "stage62_matched_recovery_progress.json", s.LEDGER62)
    old = load(RUN / "stage61_matched_padded_recovery_plan.json", frozen["plan_sha256"])
    name = "runs/stage26_official_demo_tokens.npz"
    tokens = arrays(ROOT / name, old["input_sha256"][name])
    selected = json.loads(tokens["metadata"].item())
    records = [json.loads(line) for line in (ROOT / "data/imagenette_stage5/val.jsonl").read_bytes().splitlines()]
    sources = dict(old_histories)
    reference_digests = {}
    for c in cases:
        stem = f"snr{old['snr_db'].index(c['snr_db'])}_image{c['image_index']:02d}_trial{c['trial']}"
        check(c["stem"] == stem and c["key"] == f"{stem}_seed{c['seed']}", stem)
        if stem not in sources:
            sources[stem] = s.check_history(c, ledger, audit, selected, tokens["tokens"], records)
        hist = sources[stem]
        if stem not in reference_digests:
            reference_digests[stem] = load(s.HISTORY / (stem + ".json"))["latent_sha256"]
        if c["trial"] == 1:
            hist.setdefault("stage79_receipts", {})[c["key"]] = audit79["case_sha256"][c["key"]]
        check(hist["source_sha256"] == c["image_sha256"] and c["reference_sha256"] == hist["receipt_sha256"]
              and audit["case_sha256"][stem + ".npz"] == c["phy_sha256"] and
              c["reference_ids_sha256"] == reference_digests[stem], stem)
    identity = dict(old_lock, stage=80, plan_sha256=digest(raw), scorer_sha256=sha(Path(__file__)),
                    stage79_scorer_sha256=SCORER79, stage79_plan_sha256=s.PLAN79_SHA,
                    stage79_audit_sha256=plan["stage79_audit_sha256"])
    return cases, sources, files, identity


def read_case(c, plan_hash, history):
    path = CASES / (c["key"] + ".json")
    data = path.read_bytes()
    row = json.loads(data)
    check(row["plan_sha256"] == plan_hash and all(row[k] == c[k] for k in
          ("key", "image_index", "snr_db", "trial", "seed", "stem")), path)
    ids = arrays(path.with_suffix(".npz"), row["array_sha256"])["ids"]
    mask = history["mask"]
    check(ids.dtype == np.dtype("<i4") and ids_hash(ids) == row["ids_sha256"] and
          np.array_equal(ids[~mask], history["rx"][~mask]), path)
    if c["trial"] == 1:
        prev = s.CASES / path.name
        pin = history["stage79_receipts"][c["key"]]
        original = load(prev, pin)
        check(row == dict(original, origin="stage79", previous_receipt_sha256=pin, plan_sha256=plan_hash)
              and original["plan_sha256"] == s.PLAN79_SHA
              and original["key"] == c["key"] and original["ids_sha256"] == row["ids_sha256"]
              and original["array_sha256"] == row["array_sha256"] == sha(prev.with_suffix(".npz")), path)
    else:
        check(row["origin"] == "fresh" and row["shard"] == (c["image_index"] + c["trial"]) % 3, path)
    return ids, digest(data)


def prior_scores(identity, rescore):
    previous_mode = load(LOCK)["reuse_verified_stage79"] if LOCK.exists() else not rescore
    check(not (previous_mode and rescore), "cannot change scoring mode after start")
    identity["reuse_verified_stage79"] = previous_mode
    prior = {}
    if previous_mode:
        # Validates all 60 receipts, ID arrays, historical controls, per-case scores and cache digests.
        s.execute(verify_only=True)
        identity["stage79_summary_sha256"] = sha(s.SUMMARY)
        identity["stage79_score_lock_sha256"] = sha(s.LOCK)
        for name, expected in load(s.SUMMARY, identity["stage79_summary_sha256"])["case_sha256"].items():
            row = load(s.SCORES / name, expected)
            for field in ("direct", BASE, "generated"):
                v = row[field]
                prior[(v["source_sha256"], v["ids_sha256"])] = v
    return prior


class Scorer:
    """Use the original inference implementation and keep the stage80 cache separate."""
    def __init__(self, files, lock_hash, prior, verify_only):
        self.files, self.lock_sha, self.prior = files, lock_hash, prior
        self.verify_only = verify_only
        self.model, self.entries, self.reused = None, {}, 0

    def get(self, history, ids):
        key = history["source_sha256"], ids_hash(ids)
        if key in self.entries:
            return self.entries[key]
        path = CACHE / f"image{history['image_index']:02d}_{key[1]}.json"
        identity = dict(lock_sha256=self.lock_sha, image_index=history["image_index"],
                        source_sha256=key[0], ids_sha256=key[1])
        previous = self.prior.get(key)
        if previous is not None:
            identity.update(stage79_cache_sha256=previous["cache_sha256"],
                            **{k: previous[k] for k in (*TOL, "pixel_sha256")})
            self.reused += 1
        if not path.exists():
            check(not self.verify_only, path)
            if previous is None:
                if self.model is None:
                    self.model = s.Models(self.files)
                identity.update(self.model.score(history, ids))
            s.validate_score(identity)
            save(path, identity)
        result = load(path)
        check(all(result[k] == v for k, v in identity.items()) and
              ("stage79_cache_sha256" in result) == (previous is not None), path)
        s.validate_score(result)
        result["cache_sha256"] = sha(path)
        self.entries[key] = result
        return result


def summarize(rows, seed0, scorer):
    """Each seed has weight 1/3 within reception, trial 1/5 within image and image 1/10."""
    trials = {}
    for trial in TRIALS:
        subset = [r for r in rows if r["trial"] == trial]
        groups = s.summarize(subset, seed0, 0)["per_snr"]
        for group in groups.values():
            group["trial"] = trial
        trials[str(trial)] = groups
    snrs = {}
    for snr in map(str, SNRS):
        groups = [trial[snr] for trial in trials.values()]
        per_image = []
        for i in range(10):
            items = [g["per_image"][i] for g in groups]
            per_image.append(dict(image_index=i, **{k: s.average([v[k] for v in items])
                                for k in ("direct", "generated", "paired_delta", "seed_range")}))
        by_seed = {seed: s.average([g["by_seed"][seed] for g in groups]) for seed in groups[0]["by_seed"]}
        pairs = {name: dict(pairs=50, **{k: s.average([g["paired_seed_deltas"][name][k] for g in groups])
                        for k in ("mean_delta", "mean_absolute_delta")}) for name in groups[0]["paired_seed_deltas"]}
        snrs[snr] = dict(images=10, trials=5, source_receptions=50, per_image=per_image,
            by_seed=by_seed, paired_seed_deltas=pairs,
            stage62_seed_exact_ids=sum(g["stage62_seed_exact_ids"] for g in groups),
            improved_images={k: sum(v["paired_delta"][k] * (-1 if k == "lpips_normalized" else 1) > 0
                                    for v in per_image) for k in TOL},
            **{k: s.average([v[k] for v in per_image]) for k in ("direct", "generated", "paired_delta", "seed_range")})
    table = {(r["snr_db"], r["image_index"], r["trial"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    paired = {path: s.paired_metrics([(table[6., i, t, k][path], table[8., i, t, k][path])
              for i, t, k in product(range(10), TRIALS, [seed0] if path == "direct" else seeds)])
              for path in ("direct", "generated")}
    return dict(stage=80, complete=True, cases=len(rows), source_receptions=100, unique_scores=len(scorer.entries),
                reused_stage79_unique_scores=scorer.reused, new_unique_scores=len(scorer.entries)-scorer.reused,
                plan_sha256=rows[0]["plan_sha256"], score_lock_sha256=scorer.lock_sha,
                stage62_seed_exact_ids=sum(g["stage62_seed_exact_ids"] for g in snrs.values()),
                max_absolute_drift={path: {k: max(r[path]["absolute_drift"][k] for r in rows) for k in TOL}
                                    for path in ("direct", BASE)}, absolute_tolerances=TOL,
                per_snr=snrs, per_trial=trials, paired_snr_8_minus_6=paired, full_paper_reproduction_complete=False,
                interpretation="Three seeds per physical reception, five receptions per image, ten development images. "
                    "Trial 1 reuses stage79 ID arrays. Deltas are generated minus direct. "
                    "Seed range is the average within-reception range. Repeated seeds are dependent observations.")


def execute(*, follow=False, check_inputs=False, verify_only=False, rescore=False):
    cases, histories, files, identity = plan_and_sources()
    if check_inputs:
        ready = 0
        for c in cases:
            if (CASES / (c["key"] + ".json")).is_file():
                read_case(c, identity["plan_sha256"], histories[c["stem"]])
                ready += 1
        print(json.dumps(dict(**identity, ready=ready, historical_inputs=len(histories)), indent=2))
        return
    prior = prior_scores(identity, rescore)
    if not verify_only:
        SCORES.mkdir(exist_ok=True)
        CACHE.mkdir(exist_ok=True)
        if not LOCK.exists():
            save(LOCK, identity)
    check(load(LOCK) == identity, "stage80 score identity changed")
    scorer = Scorer(files, sha(LOCK), prior, verify_only)
    pending = {c["key"]: c for c in cases}
    controls, completed, hashes = {}, {}, {}
    print(f"Stage80 ready. {len(cases)} cases, {len(prior)} verified prior scores.", flush=True)
    while pending:
        # One directory listing per poll. No prior array/receipt is read again during the loop.
        available = {p.stem for p in CASES.glob("*.json")}
        for key in sorted(available.intersection(pending)):
            c = pending[key]
            stem = c["stem"]
            hist = histories[stem]
            ids, rec_sha = read_case(c, identity["plan_sha256"], hist)
            if stem not in controls:
                controls[stem] = s.historical_checks(scorer, hist)
            row = s.make_row(c, identity, hist, controls[stem], ids, rec_sha, scorer)
            row["origin"] = "stage79" if c["trial"] == 1 else "fresh"
            path = SCORES / (key + ".json")
            if not verify_only and not path.exists():
                save(path, row)
            check(load(path) == row, path)
            completed[key], hashes[path.name] = row, sha(path)
            del pending[key]
            if not verify_only:
                print(f"Scored {len(completed)}/300 {key} unique={len(scorer.entries)} reused={scorer.reused}", flush=True)
                save(PROGRESS, dict(plan_sha256=identity["plan_sha256"], score_lock_sha256=scorer.lock_sha,
                    completed_cases=len(completed), expected_cases=300, unique_scores=len(scorer.entries),
                    reused_stage79_unique_scores=scorer.reused, complete=not pending, case_sha256=hashes))
        if not follow or not pending:
            break
        time.sleep(2)
    if pending:
        check(not verify_only, "missing stage80 generated receipts")
        print(f"{len(completed)} cases available. Run --follow to continue.", flush=True)
        return
    check(sha(PLAN) == identity["plan_sha256"] and sha(LOCK) == scorer.lock_sha, "stage80 identity changed")
    rows = [completed[c["key"]] for c in cases]
    summary = summarize(rows, identity["stage62_seed"], scorer)
    summary["case_sha256"] = hashes
    if verify_only:
        progress = load(PROGRESS)
        check(progress["complete"] and progress["case_sha256"] == hashes and
              progress["unique_scores"] == len(scorer.entries) and load(SUMMARY) == summary, "summary or progress")
    else:
        save(SUMMARY, summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("case_sha256", "per_snr", "per_trial")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    parser.add_argument("--rescore", action="store_true", help="Start a new run without importing prior score values")
    execute(**vars(parser.parse_args()))
