"""Oracle packet mask with the stage80 ImageNet class, matched to stage82.

Read-only: --check-inputs. Prepare once with --prepare. Then launch each
--shard 0, 1 or 2 with optional --limit-trials N (first N in order 1,0,2,3,4).
The mask and the true class are privileged inputs. No fresh channel simulation
or training is performed. The historical positive-control seed is regenerated.
"""
import argparse
import ast
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import run_stage82_multiseed as control
from run_stage79_multiseed import RUN, OLD, check, save, sha
from run_stage81_multiseed import Generator
import score_stage81 as scoring
from verify_multiseed import SEEDS


PLAN = RUN / "stage83_plan.json"
OUT = RUN / "stage83_cases"
ARM = "oracle_with_cmi"
PLAN82 = "79069f4c56ed91873f5d50f740c0ab99c952bfab69ccb09ee40f5a6a518b8f4e"
RUNNER82 = "889c37cafcc033815c07c5dd2e0869ac109eeda1c4bafd6ba9493f7ce6cf8c50"
LABEL_SOURCE = "c463d298c7c946c457966af37b5812aa35ea6fa3a7eff5e4c5f91a7b3d7e10d1"
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)


def labels_for(rows, lookup, cases):
    """Stage80 indexes the ImageNet map by class name, not by local numeric label."""
    check(len(rows) == len(LABELS), "ten image metadata records required")
    labels = [lookup[r["class_name"]] for r in rows]
    check(all(type(x) is int for x in labels) and tuple(labels) == LABELS, "class mapping drift")
    check(all(rows[c["image_index"]]["image_sha256"] == c["image_sha256"] for c in cases),
          "image / class mismatch")
    return labels


def verify_labels(base):
    # Read just the literal used by run_stage80_multiseed without importing torch.
    path = RUN.parent / "evaluate_stage9_pretrained_maskgit.py"
    tree = ast.parse(scoring.verified(path, LABEL_SOURCE))
    assignment, = (node for node in tree.body if isinstance(node, ast.Assign) and
                   any(isinstance(x, ast.Name) and x.id == "IMAGENET_CLASS_IDS" for x in node.targets))
    lookup = ast.literal_eval(assignment.value)
    name = "stage26_official_demo_tokens.npz"
    archive = scoring.arrays(RUN / name, base["source_sha256"][name])
    labels_for(json.loads(archive["metadata"].item())["rows"], lookup, base["cases"])


def parent():
    check(sha(Path(control.__file__)) == RUNNER82, "stage82 runner changed")
    base = control.parent()
    plan = scoring.load(control.PLAN, PLAN82)
    check(plan == control.expected_plan(base, plan["created_utc"]), "stage82 identity")
    verify_labels(base)
    return plan


def expected_plan(base, created):
    return dict(base, stage=83, created_utc=created, path=ARM, class_mode=1, dummy_label=None, probe_count=0,
                stage82_plan_sha256=PLAN82, stage82_runner_sha256=RUNNER82,
                label_source_sha256=LABEL_SOURCE, class_labels=list(LABELS), runner_sha256=sha(Path(__file__)),
                protocol="Exact stage82 oracle packet mask and stage80 class for each image. CPU, w=1. "
                         "Verify the expected class and drop_label=False on every transformer call. "
                         "Regenerate 300 cells and require exact archived stage62 oracle_with_cmi IDs "
                         "and step count for seed 20261124. No placeholder probes.",
                analysis="Use stage83 minus stage82 to measure the effect of supplying the class under the "
                         "oracle packet mask. Pair with stage80 for oracle minus CRC with class supplied. "
                         "Average within each image, then over ten images. Paired image bootstrap, 20000 "
                         "draws with seed 7906. Report direct decoding and true residual TER separately.",
                limits="Ground-truth packet errors and true classes are privileged. Transmission costs of "
                       "this information are not modeled. Ten development images. No holdout test or training.")


def frame(c):
    # Reuse the stage82 reader and its exact archived oracle_token_mask, never the CRC mask.
    h = control.frame(c)
    name = c["stem"]
    raw = scoring.verified(OLD / (name + ".npz"), c["reference_ids_sha256"])
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        reference = archive[ARM]
    scoring.ids_hash(reference)
    check(np.array_equal(reference[~h.mask], h.rx[~h.mask]), "historical unmasked edit " + name)
    record = scoring.load(OLD / (name + ".json"), c["reference_sha256"])
    row, = (v for v in record["rows"] if v["path"] == ARM)
    check(row["correct_tokens"] == int((reference == h.tx).sum()) and
          row["whole_image_ter"] == float(np.mean(reference != h.tx)) and 0 < row["steps"] <= 32,
          "historical supplied oracle " + name)
    return SimpleNamespace(tx=h.tx, rx=h.rx, mask=h.mask, reference=reference, steps=row["steps"])


def check_inputs(base):
    seen = set()
    for c in base["cases"]:
        if c["stem"] not in seen:
            frame(c)
            seen.add(c["stem"])
    check(len(seen) == 100, "reception coverage")
    print("Verified 10 class labels and 100 archived oracle_with_cmi frames with stage82 masks.", flush=True)


def prepare():
    check(not PLAN.exists() and not OUT.exists(), "existing stage83 plan or outputs")
    base = parent()
    check_inputs(base)
    plan = expected_plan(base, datetime.now(timezone.utc).isoformat())
    scoring.check_plan(plan, base, 83)
    OUT.mkdir()
    save(PLAN, plan)
    print("Prepared", len(plan["cases"]), sha(PLAN), flush=True)


def read_plan():
    base = parent()
    data = PLAN.read_bytes()
    plan = json.loads(data)
    check(plan == expected_plan(base, plan["created_utc"]) and OUT.is_dir(), "stage83 plan changed")
    return plan, scoring.digest(data)


def generate(gen, c, h):
    torch = gen.torch
    tx = torch.from_numpy(h.tx.copy()).long().reshape(1, 16, 16)
    rx = torch.from_numpy(h.rx.copy()).long().reshape_as(tx)
    mask = torch.from_numpy(h.mask.copy()).bool().reshape_as(tx)
    label = LABELS[c["image_index"]]
    ids, steps = gen.generate(rx, tx, mask, c["seed"], label, 1)
    # The stage81 Generator's pre-hook checks the label and drop flag at each call.
    check(gen.mode == 1 and gen.label == label and gen.calls == steps, "class conditions")
    return ids.numpy().reshape(-1).astype("<i4"), steps


def receipt(c, digest, shard, h, ids, steps):
    check(ids.dtype == np.dtype("<i4"), "token ID dtype")
    token_hash = scoring.ids_hash(ids)
    check(type(steps) is int and 0 < steps <= 32, "step count")
    check(np.array_equal(ids[~h.mask], h.rx[~h.mask]), "unmasked edit")
    diff = int((ids != h.reference).sum())
    if c["seed"] == SEEDS[0]:
        check(diff == 0 and steps == h.steps, "stage62 oracle class reference mismatch " + c["key"])
    before, after = h.rx != h.tx, ids != h.tx
    hits = int((~after & h.mask).sum())
    return dict(c, origin="fresh", path=ARM, plan_sha256=digest, ids_sha256=token_hash, shard=shard,
                masked=int(h.mask.sum()), before=int(before.sum()), after=int(after.sum()),
                repaired=int((before & ~after).sum()), spoiled=int((~before & after).sum()),
                masked_correct=hits, ter_af=hits/256, unmasked_errors=int((~h.mask & after).sum()),
                steps=steps, conditioned_steps=steps, provided_label=LABELS[c["image_index"]], class_mode=1,
                dropped_steps=0, dummy_label=None, probe_999_exact=None, changed_vs_historical=diff)


def completed(path, c, digest, shard, h):
    if not path.exists():
        return False
    saved = scoring.load(path)
    arr = scoring.arrays(path.with_suffix(".npz"), saved["array_sha256"])
    check(set(arr) == {"ids"}, "archive fields")
    expected = receipt(c, digest, shard, h, arr["ids"], saved["steps"])
    check(all(saved[k] == v and type(saved[k]) is type(v) for k, v in expected.items()),
          "invalid saved case " + c["key"])
    return True


def run(shard, limit_trials=5):
    plan, digest = read_plan()
    selected = control.shard_cases(plan["cases"], shard, limit_trials)
    gen = None
    for c in selected:
        path = OUT / (c["key"] + ".json")
        h = frame(c)
        if completed(path, c, digest, shard, h):
            continue
        if gen is None:
            gen = Generator(plan)
            print("Ready", shard, gen.torch.__version__, os.getpid(), flush=True)
        start = time.monotonic()
        ids, steps = generate(gen, c, h)
        row = receipt(c, digest, shard, h, ids, steps)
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
        print(c["key"], "conditioned steps", steps, "historical changes", row["changed_vs_historical"], flush=True)
    print("Verified shard", shard, "cases", len(selected), "trials", control.ORDER[:limit_trials], flush=True)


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
