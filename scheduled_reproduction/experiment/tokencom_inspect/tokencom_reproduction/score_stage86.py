"""Score the four subsequent channel draws using only verified Stage 86 outputs.

After stage 85 is complete run --check-inputs. Use --through-trial N with the
same upper bound as the generator, --follow to wait for late shards, and
--verify-only for model-free replay of a complete prefix. Each trial gets a
separate 640-score manifest. Never rescore the 320 existing direct controls.
"""
import argparse
import time
from pathlib import Path

import numpy as np

import run_stage86_multiseed as job
import score_stage79 as metric
import score_stage84 as initial
import score_stage85 as direct
import verify_stage85_scores as public
from score_stage79 import RUN, arrays, digest, ids_hash, load, sha, validate_score
from score_stage85 import encode, ensure, require

LOCK = RUN / "stage86_score_lock.json"
SCORES = RUN / "stage86_scores"
SEEDS = job.SEEDS


def setup():
    plan, pin = job.read_plan()
    direct_lock, files, sources, inputs = direct.setup()
    locked = ensure(direct.LOCK, direct_lock, True)
    require(sha(Path(direct.__file__)) == public.SCORER and
            sha(direct.PHY) == job.PHY85, "score or channel source changed")
    public.check(RUN)
    scores = load(direct.SUMMARY)
    require(scores["lock_sha256"] == locked, "different direct-score setup")
    frames, reuse = {}, {}
    for stem, (row, rx) in inputs.items():
        h = job.frame(row)
        verified = scores["records"][stem]
        require(np.array_equal(h.rx, rx) and verified["ids_sha256"] == ids_hash(rx), "direct IDs")
        frames[stem] = h
        k = (row["image_index"], verified["ids_sha256"])
        require(reuse.setdefault(k, verified["score"]) == verified["score"], "conflicting direct metric")
    require(len(frames) == 320 and len(plan["cases"]) == 1920, "grid")
    lock = dict(stage=86, plan_sha256=pin, scorer_sha256=sha(Path(__file__)),
                stage85_score_lock_sha256=locked, stage85_scores_sha256=sha(direct.SUMMARY),
                stage84_scorer_sha256=sha(Path(initial.__file__)), vote="unanimous within CRC",
                seeds=list(SEEDS), threads=4, generated=1920, votes=640,
                expected_new_records=2560, reference_direct=320, convention=direct_lock["convention"])
    return plan, lock, files, sources, frames, reuse


class Evaluator:
    def __init__(self, files, sources, reuse, lock, readonly):
        self.sources = sources
        self.files = files
        self.lookup = dict(reuse)
        self.lock_pin = lock
        self.readonly = readonly
        self.model = None

    def evaluate(self, key, i, h, ids, role, parents):
        require(role in ("generated", "unanimous") and np.array_equal(ids[~h.mask], h.rx[~h.mask]),
                "edit outside CRC " + key)
        path = SCORES/(key+".json")
        q = (i, ids_hash(ids))
        if path.is_file():
            score = load(path)["score"]
        elif self.readonly:
            raise ValueError("Missing " + key)
        elif q in self.lookup:
            score = self.lookup[q]
        else:
            if self.model is None:
                self.model = metric.Models(self.files)
            score = self.model.score(self.sources[i], ids)
        validate_score(score)
        require(set(score) == set(direct.METRICS) and self.lookup.setdefault(q, score) == score,
                "inconsistent metric or fields " + key)
        record = dict(stage=86, lock_sha256=self.lock_pin, key=key, image_index=i, role=role,
                      parents=parents, ids_sha256=q[1], errors=int((h.tx != ids).sum()),
                      source_sha256=self.sources[i]["source_sha256"], score=score,
                      score_sha256=digest(encode(score)))
        return ensure(path, record, self.readonly)


def trial_jobs(cases, trial):
    jobs = [c for c in cases if c["trial"] == trial]
    keys = [c["key"] for c in jobs]
    votes = {f"{c['stem']}_vote_c{c['class_mode']}" for c in jobs}
    require(len(keys) == len(set(keys)) == 480 and len(votes) == 160, "trial size")
    return jobs, set(keys) | votes


def evaluate_trial(plan, lock, frames, evaluator, trial, deadline):
    jobs, expected = trial_jobs(plan["cases"], trial)
    receipts, ready = {}, {}
    result = RUN/f"stage86_t{trial}_score_summary.json"
    readonly = evaluator.readonly
    if result.exists():
        saved = load(result)
        require(set(saved["case_sha256"]) == expected and
                all(sha(SCORES/(k+".json")) == v for k,v in saved["case_sha256"].items()),
                "published trial drift")
    while True:
        for c in jobs:
            key, stem, mode = c["key"], c["stem"], c["class_mode"]
            path = job.OUT/(key+".json")
            if key in receipts or not path.exists():
                continue
            h, i = frames[stem], c["image_index"]
            if deadline is not None and time.monotonic() >= deadline:
                print("Time limit reached. Resume from saved scores.", flush=True)
                return False
            row, pin = job.verified_case(path, c, lock["plan_sha256"], h)
            ids = arrays(path.with_suffix(".npz"), row["array_sha256"])["ids"]
            receipts[key] = evaluator.evaluate(key, i, h, ids, "generated", [pin])
            group = ready.setdefault((stem,mode), {})
            group[c["seed"]] = (ids, pin)
            if len(group) == 3:
                proposals, parents = zip(*(group[z] for z in SEEDS))
                chosen, _ = initial.vote(h.rx, h.mask, proposals)
                name = f"{stem}_vote_c{mode}"
                receipts[name] = evaluator.evaluate(name, i, h, chosen, "unanimous",
                                                    [c["phy_sha256"], *parents])
            if len(receipts) % 20 == 0:
                print("Trial", trial, "scores", len(receipts), "/ 640", flush=True)
        if set(receipts) == expected:
            break
        require(not readonly and not result.exists(), "incomplete trial")
        if deadline is None or time.monotonic() >= deadline:
            print("Partial trial", trial, len(receipts), "of 640 scores. No summary written.", flush=True)
            return False
        time.sleep(3)
    require(sha(job.PLAN) == lock["plan_sha256"] and sha(LOCK) == evaluator.lock_pin and
            sha(Path(__file__)) == lock["scorer_sha256"], "scoring provenance changed")
    require(all(sha(SCORES/(k+".json")) == v for k,v in receipts.items()), "changed receipt")
    doc = dict(stage=86, trial=trial, complete=True, lock_sha256=evaluator.lock_pin,
               generated=480, unanimous=160, direct_reference=80, case_sha256=dict(sorted(receipts.items())))
    print("Verified trial", trial, ensure(result, doc, readonly), flush=True)
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    cli.add_argument("--through-trial", type=int, choices=job.TRIALS, default=4)
    cli.add_argument("--seconds", type=int, default=3300)
    args = cli.parse_args()
    plan, lock, files, sources, frames, reuse = setup()
    expected = set().union(*(trial_jobs(plan["cases"], t)[1] for t in job.TRIALS))
    require(len(expected) == 2560 and {p.stem for p in SCORES.glob("*.json")} <= expected, "score keys")
    print("Verified 320 direct controls, 1920 planned generations and 640 planned unanimous outputs.", flush=True)
    if args.check_inputs:
        if LOCK.exists():
            ensure(LOCK, lock, True)
        return
    if not args.verify_only:
        SCORES.mkdir(exist_ok=True)
    key = ensure(LOCK, lock, args.verify_only)
    evaluator = Evaluator(files, sources, reuse, key, args.verify_only)
    deadline = time.monotonic()+args.seconds if args.follow else None
    for trial in job.TRIALS[:args.through_trial]:
        if not evaluate_trial(plan, lock, frames, evaluator, trial, deadline):
            return


if __name__ == "__main__":
    main()
