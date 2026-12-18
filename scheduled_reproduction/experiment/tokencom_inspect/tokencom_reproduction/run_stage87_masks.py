"""Run the offline packet-mask diagnostic on frozen development receptions only.

First run --prepare once, then one --shard per seed. Finish a case before
pausing. No transmitter IDs or image are passed to the generator. The offline
mask deliberately uses sender knowledge. No training and no test-set access.
"""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import run_stage84_multiseed as base
import run_stage86_multiseed as follow
from run_stage84_multiseed import (RUN, SEEDS, SNRS, check, digest, generate,
                                   read_archive, save, sha, store_ids)
from run_stage86_multiseed import encoded, pinned

TRIALS = (1, 2, 3, 4, 0)
PLAN = RUN / "stage87_plan.json"
OUT = RUN / "stage87_cases"
SPEC = RUN / "stage87_analysis_plan.json"
INDEX = RUN / "stage87_crc_controls.json"
SPEC_PIN = "a1e20579116eee01e3098843b195e9a3b0d9aa06e4834f6b9fd7c434f7848d3c"


def expected_plan(created):
    spec = pinned(SPEC, SPEC_PIN)
    index = pinned(INDEX, spec["controls_sha256"])
    parent = pinned(follow.PLAN, spec["stage86_plan_sha256"])
    for module, name in [(follow, "runner"), (base, "stage84_runner"),
                         (follow.schedule, "schedule_source"), (base.prior, "stage81_generator")]:
        check(sha(Path(module.__file__)) == parent[name+"_sha256"], "changed source " + name)
    check(sha(follow.AUDIT) == spec["stage86_token_audit_sha256"], "CRC audit")
    for name, pin in index["inputs_sha256"].items():
        check(sha(RUN / name) == pin, "CRC input " + name)
    phy0 = pinned(base.PHY, parent["stage84_phy_sha256"])
    phy1 = pinned(follow.PHY, parent["phy_manifest_sha256"])
    rows = {r["stem"]: r for r in phy0["rows"] + phy1["rows"]}
    cases = []
    check(len(rows) == spec["receptions"] == 400 and spec["trials"] == list(TRIALS)
          and spec["seeds"] == list(SEEDS) and spec["snr_db"] == list(SNRS), "grid")
    for t, i, db, seed in product(TRIALS, range(40), SNRS, SEEDS):
        stem = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "")
        key = f"{stem}_seed{seed}_c1"
        link, r = index["controls"][key], rows[stem]
        label = base.LABELS[i % 10]
        check((link["trial"], link["image_index"], link["snr_db"], link["seed"],
               link["stem"], link["supplied_label"], link["phy_sha256"]) ==
              (t, i, db, seed, stem, label, r["phy_sha256"]), "CRC control mismatch")
        check(0 < link["oracle_tokens"] == r["oracle_masked"] and
              r["oracle_bits"] != r["crc_bits"], "mask contrast")
        cases.append(dict(key=key, stem=stem, trial=t, image_index=i, snr_db=db, seed=seed,
                          class_mode=1, imagenet_id=label, probe_999=False,
                          phy_sha256=r["phy_sha256"], image_sha256=r["image_sha256"],
                          oracle_bits=r["oracle_bits"], crc_ids_sha256=link["crc_ids_sha256"]))
    check(len(cases) == len(index["controls"]) == spec["planned_pairs"] == 1200, "coverage")
    config = {k: parent[k] for k in ("generation_parameters", "threads", "weights", "author_source_sha256",
                                    "torch_version", "seeds", "snr_db", "images_sha256", "tokens_sha256")}
    return dict(stage=87, created_utc=created, analysis_plan_sha256=SPEC_PIN, runner_sha256=sha(Path(__file__)),
                trials=list(TRIALS), expected_cases=1200, mask_field="oracle_token_mask", cases=cases, **config)


def read_plan():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    check(OUT.is_dir() and raw == encoded(expected_plan(plan["created_utc"])), "changed plan or inputs")
    return plan, digest(raw)


def frame(c):
    path = (follow.INPUTS if c["trial"] else base.INPUTS) / (c["stem"] + ".npz")
    d = read_archive(path, c["phy_sha256"], ("transmitted", "received", "crc_token_mask", "oracle_token_mask"))
    tx, rx, mask = d["transmitted"], d["received"], d["oracle_token_mask"]
    base.id_hash(tx)
    base.id_hash(rx)
    check(mask.dtype == np.bool_ and mask.shape == (256,) and mask.any() and
          np.packbits(mask).tobytes().hex() == c["oracle_bits"] and
          not ((tx != rx) & ~mask).any() and not np.array_equal(mask, d["crc_token_mask"]), "offline mask")
    return SimpleNamespace(tx=tx, rx=rx, mask=mask)


def record(c, pin, h, ids, steps, array_hash, pid, elapsed):
    row = follow.checked_record(c, pin, h, ids, steps, None, array_hash, pid, elapsed)
    check(c["class_mode"] == 1 and row["unmasked_errors"] == 0 and row["masked"] > 0
          and row["masked_correct"] + row["after"] == row["masked"], "offline treatment")
    row.update(stage=87, path="offline_true_packet_with_cmi")
    return row


def verified_case(path, c, pin, h):
    raw = path.read_bytes()
    row = json.loads(raw)
    hsh = row["array_sha256"]
    ids = read_archive(path.with_suffix(".npz"), hsh, ["ids"])["ids"]
    expected = record(c, pin, h, ids, row["steps"], hsh, row["worker_pid"], row["elapsed_seconds"])
    check(encoded(expected) == raw and path.stem == c["key"], "invalid generation receipt " + c["key"])
    return expected, digest(raw)


def run(shard=None, until=None, max_new=None):
    plan, pin = read_plan()
    gen, count, existing = None, 0, 0
    for c in plan["cases"]:
        if shard is not None and SEEDS[shard] != c["seed"]:
            continue
        path = OUT / (c["key"] + ".json")
        if path.exists():
            verified_case(path, c, pin, frame(c))
            existing += 1
            continue
        if shard is None:
            continue
        if (until and time.time() >= until) or (max_new and count >= max_new):
            break
        h = frame(c)
        if gen is None:
            gen = base.prior.Generator(plan)
            check(str(gen.torch.__version__) == plan["torch_version"], "torch version")
        start = time.monotonic()
        ids, steps, probe = generate(gen, c, h.rx, h.mask)
        check(probe is None and sha(PLAN) == pin, "unexpected probe or plan drift")
        row = record(c, pin, h, ids, steps, None, os.getpid(), time.monotonic()-start)
        row["array_sha256"] = store_ids(path.with_suffix(".npz"), ids)
        save(path, row)
        count += 1
        print(c["key"], "steps", steps, flush=True)
    if shard is None:
        check(len(list(OUT.glob("*.json"))) == existing, "unrecognized or concurrently added receipts")
    print("Verified", existing, "new", count, "shard", shard, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--check-inputs", action="store_true")
    group.add_argument("--shard", type=int, choices=range(3))
    group.add_argument("--verify-only", action="store_true", help="Verify all available generations.")
    ap.add_argument("--end-utc", type=str)
    ap.add_argument("--max-new", type=int)
    a = ap.parse_args()
    if a.check_inputs:
        print("Verified CRC inputs for", len(expected_plan("dry")["cases"]), "comparisons")
    elif a.prepare:
        check(not PLAN.exists() and not OUT.exists(), "existing study")
        plan = expected_plan(datetime.now(timezone.utc).isoformat())
        for c in plan["cases"][::3]:
            frame(c)
        check(sha(base.prior.MODEL) == plan["weights"]["pretrained/official_tokcom/MaskGIT_ImageNet_256.pth"],
              "weights")
        OUT.mkdir()
        save(PLAN, plan)
        print("Prepared 1200 comparisons", sha(PLAN))
    else:
        end = datetime.fromisoformat(a.end_utc) if a.end_utc else None
        check(end is None or end.tzinfo is not None, "timezone required")
        check(a.max_new is None or a.max_new > 0, "count must be positive")
        run(a.shard, end.timestamp() if end else None, a.max_new)


if __name__ == "__main__":
    main()
