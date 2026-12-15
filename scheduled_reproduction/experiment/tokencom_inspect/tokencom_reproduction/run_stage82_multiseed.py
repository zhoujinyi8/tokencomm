"""Stage 82: oracle packet mask on the same three-seed grid without class input.

--check-inputs is read-only. Prepare once with --prepare. Run --shard 0, 1
and 2 in separate CPU processes. --limit-trials N selects the first N trial
indices in the original case order, including any previously completed ones.
Increasing N extends this prefix. The plan always contains all 300 cases.

Use score_stage81.py --stage 82 after generation. This sender-informed packet
mask is an analysis control, not a deployable receiver or a per-ID error mask.
"""
import argparse
from datetime import datetime, timezone
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import run_stage81_multiseed as prior
import score_stage81 as scoring
from run_stage79_multiseed import RUN, PHY, OLD, check, save, sha
from verify_multiseed import SEEDS, SNRS, stem


BASE = RUN / "stage80_plan.json"
PLAN = RUN / "stage82_plan.json"
OUT = RUN / "stage82_cases"
BASE_SHA = "d496eb3217e7290e0e37c067440b972a8ca7987d06551bac96a48b6dfa334c2d"
AUDIT_SHA = "e79e02bf2ce080a5f2ada54b218e339400202d4430c731c3e5b41e7cfe1549e8"
PUBLIC_SHA = "d54b089f86857eb9259b6b093e11fcac697f2480e2036fe1cdc0823be6656f7f"
GENERATOR_SHA = "bc5f91a6b2ad61a4d7784619c45b1ae2dbb04451c8a4db814010cfcfa521e57c"
ORDER = [1, 0, 2, 3, 4]
ARM = "oracle_without_cmi"
FIELD = "oracle_token_mask"


def expected_plan(base, created):
    return dict(base, stage=82, created_utc=created, path=ARM, class_mode=0, dummy_label=0,
                stage80_plan_sha256=BASE_SHA, stage80_audit_sha256=AUDIT_SHA,
                stage80_public_sha256=PUBLIC_SHA, stage81_generator_sha256=GENERATOR_SHA,
                runner_sha256=sha(Path(__file__)), trial_order=ORDER, mask_field=FIELD,
                new_generations=300, reused_from_stage79=0, probe_count=2,
                protocol="Exact stage80 grid, stage81 CPU generator and three fixed seeds. Use the saved "
                         "stage61 oracle packet mask. No true class input. Drop class every step. Repeat "
                         "image 0, trial 1, seed 20261124 at each SNR with dummy 999. Exclude the two "
                         "additional probes. Match historical stage62 oracle_without_cmi IDs for seed 20261124.",
                analysis="Pair stage82 minus stage81 at the same reception and seed. Average within image, "
                         "then across ten images. Paired image bootstrap with 20000 draws and seed 7906. "
                         "Report true residual TER over all 256 positions separately from TER_af.",
                limits="The oracle uses transmitter knowledge of packet errors. No new channel draws, "
                       "training or independent holdout test. The same ten development images are reused.")


def check_grid(cases):
    coords = list(product(ORDER, range(10), SEEDS, SNRS))
    check(len(cases) == len(coords) == 300, "stage80 grid coverage")
    for c, (t, i, z, snr) in zip(cases, coords):
        name = stem(snr, i, t)
        check((c["trial"], c["image_index"], c["seed"], c["snr_db"]) == (t, i, z, snr)
              and c["stem"] == name and c["key"] == f"{name}_seed{z}", "stage80 grid order")


def shard_cases(cases, shard, limit):
    check(type(shard) is int and shard in range(3), "shard")
    check(type(limit) is int and 1 <= limit <= len(ORDER), "trial limit")
    check_grid(cases)
    return [c for c in cases if c["trial"] in ORDER[:limit] and c["seed"] == SEEDS[shard]]


def parent():
    base = scoring.load(BASE, BASE_SHA)
    check_grid(base["cases"])
    check(base["seeds"] == SEEDS and base["snr_db"] == SNRS and base["threads"] == 4, "frozen grid")
    check(sha(Path(prior.__file__)) == GENERATOR_SHA and
          sha(Path(prior.first.__file__)) == base["stage79_runner_sha256"], "generator source")
    for name, pin in base["source_sha256"].items():
        check(sha(RUN / name) == pin, name)
    baseline = scoring.load(RUN / "stage61_matched_padded_recovery_plan.json")
    check(baseline["generation_seed"] == SEEDS[0] and
          baseline["generation_parameters"] == base["generation_parameters"], "generation settings")
    audit = scoring.load(RUN / "stage80_token_audit.json", AUDIT_SHA)
    check(audit["complete"] and audit["all_checks_passed"] and audit["plan_sha256"] == BASE_SHA and
          set(audit["case_sha256"]) == {c["key"] for c in base["cases"]}, "stage80 audit")
    check(sha(RUN / "stage80_public_rows.json") == PUBLIC_SHA, "stage80 public rows")
    return base


def frame(c):
    """Read only the archived direct, ideal and no-class oracle token paths."""
    key = c["stem"]
    fields = ("snr_db", "trial", "image_index")
    src = scoring.arrays(PHY / (key + ".npz"), c["phy_sha256"])
    receipt = scoring.load(OLD / (key + ".json"), c["reference_sha256"])
    check(all(src[f].item() == c[f] == receipt[f] for f in fields) and
          src["source_image_sha256"].item() == c["image_sha256"] == receipt["source_sha256"] and
          receipt["latent_sha256"] == c["reference_ids_sha256"] and
          receipt["source_phy_sha256"] == c["phy_sha256"], "reception identity " + key)
    tx, rx, mask = src["transmitted"], src["received"], src[FIELD]
    raw = scoring.verified(OLD / (key + ".npz"), c["reference_ids_sha256"])
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        check(np.array_equal(archive["direct"], rx) and np.array_equal(archive["ideal_correct_tokens"], tx),
              "archived input mismatch " + key)
        reference = archive[ARM]
    for values in (tx, rx, reference):
        scoring.ids_hash(values)
    check(mask.shape == (256,) and mask.dtype == np.bool_ and mask.any() and int(mask.sum()) % 4 == 0
          and int(mask.sum()) == receipt["masked_tokens"]["oracle"], "oracle packet mask " + key)
    check(not np.any((rx != tx) & ~mask) and np.array_equal(reference[~mask], rx[~mask]),
          "oracle mask coverage " + key)
    row, = (r for r in receipt["rows"] if r["path"] == ARM)
    check(row["correct_tokens"] == int((reference == tx).sum()) and
          row["whole_image_ter"] == float(np.mean(reference != tx)) and 0 < row["steps"] <= 32,
          "stage62 reference " + key)
    return SimpleNamespace(tx=tx, rx=rx, mask=mask, reference=reference, steps=row["steps"])


def check_inputs(base):
    table = {}
    for c in base["cases"]:
        pins = tuple(c[f] for f in ("phy_sha256", "reference_sha256", "reference_ids_sha256", "image_sha256"))
        if c["stem"] not in table:
            frame(c)
            table[c["stem"]] = pins
        check(table[c["stem"]] == pins, "different receptions across seeds")
    check(len(table) == 100, "reception count")
    print("Verified 100 archived oracle masks, archived IDs and all 300 coordinates.", flush=True)


def prepare():
    check(not PLAN.exists() and not OUT.exists(), "existing stage82 plan or outputs")
    base = parent()
    check_inputs(base)
    plan = expected_plan(base, datetime.now(timezone.utc).isoformat())
    scoring.check_plan(plan, base, 82)
    OUT.mkdir()
    save(PLAN, plan)
    print("Prepared", len(plan["cases"]), sha(PLAN), flush=True)


def probe_case(c):
    return (c["trial"], c["image_index"], c["seed"]) == (1, 0, SEEDS[0])


def generate(gen, c, h):
    torch = gen.torch
    tx = torch.from_numpy(h.tx.copy()).long().reshape(1, 16, 16)
    rx = torch.from_numpy(h.rx.copy()).long().reshape_as(tx)
    mask = torch.from_numpy(h.mask.copy()).bool().reshape_as(tx)
    y, n = gen.generate(rx, tx, mask, c["seed"], 0, 0)
    probe = None
    if probe_case(c):
        alt, m = gen.generate(rx, tx, mask, c["seed"], 999, 0)
        probe = torch.equal(y, alt) and n == m
        check(probe, "dummy-label invariance")
    return y.numpy().reshape(-1).astype("<i4"), n, probe


def receipt(c, digest, shard, h, ids, steps, probe):
    check(ids.dtype == np.dtype("<i4"), "token ID dtype")
    token_hash = scoring.ids_hash(ids)
    check(type(steps) is int and 0 < steps <= 32 and probe is (True if probe_case(c) else None),
          "steps or placeholder check")
    check(np.array_equal(ids[~h.mask], h.rx[~h.mask]), "unmasked edit")
    diff = int((ids != h.reference).sum())
    if c["seed"] == SEEDS[0]:
        check(diff == 0 and steps == h.steps, "stage62 oracle reference mismatch " + c["key"])
    before, after = h.rx != h.tx, ids != h.tx
    hits = int((~after & h.mask).sum())
    return dict(c, origin="fresh", plan_sha256=digest, ids_sha256=token_hash, shard=shard,
                masked=int(h.mask.sum()), before=int(before.sum()), after=int(after.sum()),
                repaired=int((before & ~after).sum()), spoiled=int((~before & after).sum()),
                masked_correct=hits, ter_af=hits/256, unmasked_errors=int((~h.mask & after).sum()),
                steps=steps, dropped_steps=steps, dummy_label=0, probe_999_exact=probe,
                changed_vs_historical=diff)


def completed(path, c, digest, shard, h):
    if not path.exists():
        return False
    saved = scoring.load(path)
    arr = scoring.arrays(path.with_suffix(".npz"), saved["array_sha256"])
    check(set(arr) == {"ids"}, "archive fields")
    expected = receipt(c, digest, shard, h, arr["ids"], saved["steps"], saved["probe_999_exact"])
    check(all(saved[k] == v for k, v in expected.items()), "invalid saved case " + c["key"])
    return True


def run(shard, limit_trials=5):
    base = parent()
    data = PLAN.read_bytes()
    plan, digest = json.loads(data), scoring.digest(data)
    check(plan == expected_plan(base, plan["created_utc"]) and OUT.is_dir(), "stage82 plan changed")
    selected = shard_cases(plan["cases"], shard, limit_trials)
    gen = None
    for c in selected:
        path = OUT / (c["key"] + ".json")
        h = frame(c)
        if completed(path, c, digest, shard, h):
            continue
        if gen is None:
            # The stage81 hook verifies drop_label=True on every transformer call.
            gen = prior.Generator(plan)
            print("Ready", shard, gen.torch.__version__, os.getpid(), flush=True)
        start = time.monotonic()
        ids, steps, probe = generate(gen, c, h)
        row = receipt(c, digest, shard, h, ids, steps, probe)
        archive = path.with_suffix(".npz")
        if not archive.exists():
            tmp = archive.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("xb") as f:
                np.savez_compressed(f, ids=ids)
            tmp.rename(archive)
        records = scoring.arrays(archive, None)
        check(set(records) == {"ids"} and records["ids"].dtype == ids.dtype
              and np.array_equal(records["ids"], ids), "orphan archive differs")
        check(sha(PLAN) == digest, "plan changed during generation")
        row.update(array_sha256=sha(archive), torch_version=str(gen.torch.__version__),
                   worker_pid=os.getpid(), elapsed_seconds=time.monotonic()-start)
        save(path, row)
        print(c["key"], "steps", steps, "historical changes", row["changed_vs_historical"], flush=True)
    print("Verified shard", shard, "cases", len(selected), "trials", ORDER[:limit_trials], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-inputs", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--shard", type=int, choices=range(3))
    cli.add_argument("--limit-trials", type=int, choices=range(1, 6))
    args = cli.parse_args()
    if args.limit_trials is not None and args.shard is None:
        cli.error("--limit-trials requires --shard")
    if args.check_inputs:
        check_inputs(parent())
    elif args.prepare:
        prepare()
    else:
        run(args.shard, args.limit_trials or 5)
