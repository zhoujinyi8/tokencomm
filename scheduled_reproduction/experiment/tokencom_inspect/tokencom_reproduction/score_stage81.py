"""Offline scoring of the full receiver-CRC experiment without class information.

--check-inputs validates local dependencies and ready ID files without model imports.
--follow receives atomic generation receipts until all 300 are scored. Without
flags, process what is available. --verify-only validates the completed score set
from saved evidence, without inference. --stage 82 accepts the same grid with
an oracle mask, taking the class mode from its frozen plan.
"""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

import score_stage79 as metrics
import score_stage80 as prior
from score_stage79 import ROOT, RUN, SRC, TOL, arrays, check, digest, ids_hash, load, save, sha, validate_score, verified

PLAN80 = "d496eb3217e7290e0e37c067440b972a8ca7987d06551bac96a48b6dfa334c2d"
PLAN81 = "a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e"
SUMMARY80 = "4e706892028e8d7ea6a76ea71e2b04e728bad64312c0dc332ff47b8734547650"
SCORER80 = "7e024b8bde92f3304137213700e976c06eaba5ae7da6b14542484809916aa8c8"


class Locations:
    def __init__(self, stage):
        self.stage = stage
        for k in ("plan", "cases", "scores", "score_cache", "score_lock", "score_progress", "score_summary"):
            suffix = "" if k in ("cases", "scores", "score_cache") else ".json"
            setattr(self, k, RUN / f"stage{stage}_{k}{suffix}")


def check_plan(plan, old, stage):
    path = plan["path"]
    allowed = ("receiver_crc_without_cmi",) if stage == 81 else ("oracle_without_cmi", "oracle_with_cmi")
    check(plan["stage"] == stage and path in allowed and plan["class_mode"] == int(path.endswith("_with_cmi")),
          "mask or class mode")
    check(all(plan[k] == old[k] for k in ("cases", "images", "trials", "snr_db", "seeds", "generation_parameters",
          "source_sha256", "weights", "threads", "author_source_sha256", "expected_cases")), "unmatched design")
    check(plan.get("stage80_plan_sha256", PLAN80) == PLAN80, "stage80 lineage")
    return path


def drift(score, historical, name):
    delta = {k: abs(score[k] - historical[k]) for k in TOL}
    check(all(delta[k] <= TOL[k] for k in TOL), f"historical drift for {name}: {delta}")
    return dict(score, absolute_drift=delta)


def history(c, path, ledger, matched, selected, records, tx, summary):
    stem, index = c["stem"], c["image_index"]
    src = metrics.HISTORY / (stem + ".json")
    check(c["reference_sha256"] == ledger["case_sha256"][src.name], stem)
    receipt = load(src, c["reference_sha256"])
    check(receipt["lock_sha256"] == metrics.PIN62 and all(receipt[k] == c[k] for k in
          ("snr_db", "image_index", "trial")), src)
    record = records[selected["selected_indices"][index]]
    image = ROOT / "data/imagenette_stage5" / record["image"]
    check(sha(image) == record["sha256"] == selected["rows"][index]["image_sha256"] ==
          c["image_sha256"] == receipt["source_sha256"], image)
    check(receipt["latent_sha256"] == c["reference_ids_sha256"] and receipt["source_phy_sha256"] ==
          c["phy_sha256"] == matched["case_sha256"][stem + ".npz"], stem)
    code = arrays(src.with_suffix(".npz"), receipt["latent_sha256"])
    phy = arrays(RUN / "stage61_matched_padded_inputs" / (stem + ".npz"), c["phy_sha256"])
    check(phy["plan_sha256"].item() == ledger["plan_sha256"] and
          phy["lock_sha256"].item() == matched["lock_sha256"] and
          phy["source_image_sha256"].item() == c["image_sha256"] and
          all(phy[k].item() == c[k] for k in ("snr_db", "image_index", "trial")), stem)
    rx, baseline = phy["received"], code[path]
    kind = "oracle" if path.startswith("oracle_") else "receiver_crc"
    mask = phy["oracle_token_mask" if kind == "oracle" else "crc_token_mask"]
    check(mask.shape == (256,) and mask.dtype == np.bool_ and mask.sum() == receipt["masked_tokens"][kind], stem)
    check(np.array_equal(tx, phy["transmitted"]) and np.array_equal(tx, code["ideal_correct_tokens"]) and
          np.array_equal(rx, code["direct"]) and np.array_equal(baseline[~mask], rx[~mask]), stem)
    rows = {}
    for name, ids in (("direct", rx), (path, baseline)):
        row, = (r for r in receipt["rows"] if r["path"] == name)
        ids_hash(ids)
        check(row["correct_tokens"] == int(np.sum(ids == tx)) and row["whole_image_ter"] == float(np.mean(ids != tx)), name)
        rows[name] = row
    # Use one hash-pinned direct record per reception. No stage80 generated scores enter this cache.
    name = c["key"] + ".json"
    direct_row = load(prior.SCORES / name, summary["case_sha256"][name])
    direct = direct_row["direct"]
    check(direct_row["key"] == c["key"] and direct_row["stem"] == stem and
          direct_row["plan_sha256"] == PLAN80 and direct_row["stage62_receipt_sha256"] == c["reference_sha256"] and
          direct["source_sha256"] == c["image_sha256"] and direct["image_index"] == index and
          direct["ids_sha256"] == ids_hash(rx) and direct["lock_sha256"] == summary["score_lock_sha256"], name)
    cache = prior.CACHE / f"image{index:02d}_{direct['ids_sha256']}.json"
    old = load(cache, direct["cache_sha256"])
    validate_score(old)
    check(drift(dict(old, cache_sha256=direct["cache_sha256"]), rows["direct"], stem) == direct, name)
    return dict(image=image, image_index=index, source_sha256=c["image_sha256"], tx=tx, rx=rx, mask=mask,
                historical=baseline, rows=rows, prior_direct=direct, receipt_sha256=c["reference_sha256"])


def prepare(loc):
    plan_data = verified(loc.plan, PLAN81 if loc.stage == 81 else None)
    plan = json.loads(plan_data)
    old = load(prior.PLAN, PLAN80)
    path = check_plan(plan, old, loc.stage)
    summary = load(prior.SUMMARY, SUMMARY80)
    check(summary["complete"] and summary["plan_sha256"] == PLAN80 and len(summary["case_sha256"]) == 300, "direct coverage")
    lock = load(prior.LOCK, summary["score_lock_sha256"])
    check(sha(Path(prior.__file__)) == lock["scorer_sha256"] == SCORER80 and
          sha(Path(metrics.__file__)) == lock["stage79_scorer_sha256"], "scoring helpers")
    fixed = load(RUN / "stage62_matched_recovery_lock.json", metrics.PIN62)
    ledger = load(RUN / "stage62_matched_recovery_progress.json", metrics.LEDGER62)
    matched = load(RUN / "stage61_matched_padded_input_audit.json", fixed["input_audit_sha256"])
    check(ledger["complete"] and ledger["plan_sha256"] == fixed["plan_sha256"] == matched["plan_sha256"] and
          ledger["lock_sha256"] == metrics.PIN62 and matched["all_checks_passed"], "historical controls")
    for name, pin in old["source_sha256"].items():
        check(sha(RUN / name) == pin, name)
    for name, pin in old["author_source_sha256"].items():
        if name.startswith(("Network/Taming/", "pretrained_maskgit/VQGAN/")):
            check(sha(SRC / name) == pin, name)
    cache = Path.home() / ".cache"
    files = dict(vq=ROOT / "pretrained/official_tokcom/last.ckpt",
                 lpips=Path(importlib.util.find_spec("lpips").origin).parent / "weights/v0.1/alex.pth",
                 clip=cache / "clip/ViT-B-32.pt", alex=cache / "torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
    check({k: sha(v) for k, v in files.items()} == lock["weight_sha256"], "scoring weights")
    versions = {p: importlib.metadata.version(p) for p in lock["packages"]}
    check(versions == lock["packages"] and lock["threads"] == metrics.THREADS == 4, "metric runtime")
    name = "stage26_official_demo_tokens.npz"
    data = arrays(RUN / name, old["source_sha256"][name])
    selected = json.loads(data["metadata"].item())
    manifest = ROOT / "data/imagenette_stage5/val.jsonl"
    records = [json.loads(line) for line in verified(manifest, lock["validation_manifest_sha256"]).splitlines()]
    histories = {}
    for c in plan["cases"]:
        if c["seed"] == lock["stage62_seed"]:
            histories[c["stem"]] = history(c, path, ledger, matched, selected, records, data["tokens"][c["image_index"]], summary)
    check(len(histories) == 100, "missing direct or historical controls")
    identity = {k: lock[k] for k in ("stage62_lock_sha256", "stage62_ledger_sha256", "weight_sha256", "metric_lock_sha256",
                 "stage62_seed", "validation_manifest_sha256", "threads", "packages", "absolute_tolerances", "convention")}
    identity.update(stage=loc.stage, path=path, class_mode=plan["class_mode"], plan_sha256=digest(plan_data),
                    scorer_sha256=sha(Path(__file__)), stage79_scorer_sha256=lock["stage79_scorer_sha256"],
                    stage80_scorer_sha256=SCORER80, stage80_plan_sha256=PLAN80, stage80_summary_sha256=SUMMARY80,
                    reuse_stage80_direct_only=True, reuse_stage80_generated=False)
    return plan["cases"], histories, files, identity


def read_generated(loc, c, identity, hist):
    path = loc.cases / (c["key"] + ".json")
    raw = path.read_bytes()
    row = json.loads(raw)
    check(row["plan_sha256"] == identity["plan_sha256"] and row["origin"] == "fresh" and
          all(row[k] == c[k] for k in ("key", "stem", "image_index", "snr_db", "trial", "seed")), path)
    if identity["class_mode"] == 0:
        check(row["dummy_label"] == 0, "dummy class")
    if loc.stage == 81:
        probe = c["image_index"] == 0 and c["trial"] == 1 and c["seed"] == identity["stage62_seed"]
        check(row["dropped_steps"] == row["steps"] and row["probe_999_exact"] is (True if probe else None),
              f"class suppression or probe mismatch: {path}")
    ids = arrays(path.with_suffix(".npz"), row["array_sha256"])["ids"]
    check(ids.dtype == np.dtype("<i4") and ids_hash(ids) == row["ids_sha256"], path)
    mask = hist["mask"]
    check(np.array_equal(ids[~mask], hist["rx"][~mask]) and row["masked"] == int(mask.sum()), path)
    check(row["changed_vs_historical"] == int(np.sum(ids != hist["historical"])), path)
    return ids, digest(raw)


class Scorer:
    def __init__(self, loc, files, verify_only):
        self.loc, self.files, self.verify_only = loc, files, verify_only
        self.lock_sha = sha(loc.score_lock)
        self.entries, self.model, self.reused = {}, None, 0

    def get(self, hist, ids, direct=False):
        key = (hist["source_sha256"], ids_hash(ids), direct)
        if key in self.entries:
            return self.entries[key]
        prefix = "direct_" if direct else ""
        path = self.loc.score_cache / f"{prefix}image{hist['image_index']:02d}_{key[1]}.json"
        identity = dict(lock_sha256=self.lock_sha, image_index=hist["image_index"], source_sha256=key[0], ids_sha256=key[1])
        if direct:
            old = hist["prior_direct"]
            check(old["ids_sha256"] == key[1], "direct ID")
            identity.update(stage80_cache_sha256=old["cache_sha256"], **{k: old[k] for k in (*TOL, "pixel_sha256")})
            self.reused += 1
        if not path.exists():
            check(not self.verify_only, path)
            if not direct:
                if self.model is None:
                    self.model = metrics.Models(self.files)
                identity.update(self.model.score(hist, ids))
            validate_score(identity)
            save(path, identity)
        result = load(path)
        check(all(result[k] == v for k, v in identity.items()) and ("stage80_cache_sha256" in result) == direct, path)
        validate_score(result)
        result["cache_sha256"] = sha(path)
        self.entries[key] = result
        return result


def controls_for(hist, path, scorer):
    direct = scorer.get(hist, hist["rx"], direct=True)
    baseline = scorer.get(hist, hist["historical"])
    return {"direct": drift(direct, hist["rows"]["direct"], "direct"),
            path: drift(baseline, hist["rows"][path], path)}


def score_row(c, identity, hist, controls, ids, receipt_sha, scorer):
    path = identity["path"]
    # The frozen helper expects the old comparison field. Remap it only inside
    # this call, and persist the actual control name and its own historical IDs.
    row = metrics.make_row(c, identity, hist, {"direct": controls["direct"], metrics.BASE: controls[path]},
                           ids, receipt_sha, scorer)
    row[path] = row.pop(metrics.BASE)
    row.update(origin="fresh", path=path, class_mode=identity["class_mode"])
    if identity["class_mode"] == 0:
        row["dummy_label"] = 0
    return row


def summarize(rows, identity, scorer):
    path = identity["path"]
    adapted = [dict(r, **{metrics.BASE: r[path]}) for r in rows]
    result = prior.summarize(adapted, identity["stage62_seed"], scorer)
    drift_table = result["max_absolute_drift"]
    drift_table[path] = drift_table.pop(metrics.BASE)
    result["reused_stage80_direct_scores"] = result.pop("reused_stage79_unique_scores")
    result.update(stage=identity["stage"], path=path, class_mode=identity["class_mode"], fresh_cases=len(rows),
                  reused_generation_scores_from_other_stages=0,
                  interpretation="Three fixed generation seeds per reception, five receptions per image and ten "
                  "development images. Only direct scores come from stage80. Historical and newly generated IDs "
                  "are independently scored here, sharing a decode for identical image and ID pairs. "
                  "Paired differences are generated minus direct. Seed range is the mean within-reception range.")
    return result


def execute(stage=81, follow=False, verify_only=False, check_inputs=False):
    loc = Locations(stage)
    cases, histories, files, identity = prepare(loc)
    if check_inputs:
        ready = 0
        for c in cases:
            if (loc.cases / (c["key"] + ".json")).is_file():
                read_generated(loc, c, identity, histories[c["stem"]])
                ready += 1
        print(json.dumps(dict(**identity, ready=ready, historical_inputs=len(histories)), indent=2))
        return
    if not verify_only:
        loc.scores.mkdir(exist_ok=True)
        loc.score_cache.mkdir(exist_ok=True)
        if not loc.score_lock.exists():
            save(loc.score_lock, identity)
    check(load(loc.score_lock) == identity, "score lock changed")
    scorer = Scorer(loc, files, verify_only)
    pending = {c["key"]: c for c in cases}
    controls, done, hashes = {}, {}, {}
    print(f"Stage{stage} {identity['path']} ready, {len(histories)} verified direct scores.", flush=True)
    while pending:
        available = {p.stem for p in loc.cases.glob("*.json")}
        for key in sorted(available.intersection(pending)):
            c = pending[key]
            stem = c["stem"]
            hist = histories[stem]
            ids, receipt = read_generated(loc, c, identity, hist)
            if stem not in controls:
                controls[stem] = controls_for(hist, identity["path"], scorer)
            row = score_row(c, identity, hist, controls[stem], ids, receipt, scorer)
            dest = loc.scores / (key + ".json")
            if not dest.exists() and not verify_only:
                save(dest, row)
            check(load(dest) == row, dest)
            hashes[dest.name], done[key] = sha(dest), row
            del pending[key]
            if not verify_only:
                print(f"Scored {len(done)}/300 {key} unique={len(scorer.entries)} direct={scorer.reused}", flush=True)
                save(loc.score_progress, dict(plan_sha256=identity["plan_sha256"], score_lock_sha256=scorer.lock_sha,
                     completed_cases=len(done), expected_cases=300, unique_scores=len(scorer.entries),
                     reused_stage80_direct_scores=scorer.reused, complete=not pending, case_sha256=hashes))
        if not follow or not pending:
            break
        time.sleep(2)
    if pending:
        check(not verify_only, "incomplete case set")
        print(f"{len(done)} available. Use --follow for the remaining cases.", flush=True)
        return
    check(sha(loc.plan) == identity["plan_sha256"] and sha(loc.score_lock) == scorer.lock_sha, "identity changed")
    result = summarize([done[c["key"]] for c in cases], identity, scorer)
    result["case_sha256"] = hashes
    if verify_only:
        prog = load(loc.score_progress)
        check(prog["complete"] and prog["case_sha256"] == hashes and prog["unique_scores"] == len(scorer.entries)
              and result == load(loc.score_summary), "inconsistent score progress or summary")
    else:
        save(loc.score_summary, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("case_sha256", "per_snr", "per_trial")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(81, 82), default=81)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--follow", action="store_true")
    modes.add_argument("--check-inputs", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    execute(**vars(parser.parse_args()))
