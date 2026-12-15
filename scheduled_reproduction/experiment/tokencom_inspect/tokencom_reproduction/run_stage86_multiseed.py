"""Stage 86. Reuse Stage 84's MaskGIT observations on four new channel trials.

Prepare once, then launch --shard 0, 1 and 2 independently. Each shard resumes
in trial order. --through-trial N limits a shard or verifies the complete first
N trials across shards. Only verification of all four trials writes the audit.
--check-inputs and --verify-only never load a model or use Stage 85 scores.
"""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

import run_stage84_multiseed as base
from run_stage84_multiseed import (RUN, SEEDS, SNRS, check, digest, generate, id_hash,
                                   read_archive, receipt, save, sha, store_ids)
import verify_stage84_generation as schedule


TRIALS = (1, 2, 3, 4)
PLAN84 = "b655e548d87c2d9c41dee7a1b0db29a8dde784c83b574ad88ca7b0f20f47b65a"
PHY85 = "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"
ANALYSIS_PIN = "a0e9b6de6e2161449a99d3a9661b6823d9c8d44dd3396dc7ea3cfdd85ff91fdb"
SCHEDULE_PIN = "15834faa948229a5fc45d7913c409d974d1e193bcbf5b77c269d90c5a91da3fb"
TORCH_VERSION = "2.14.0+cpu"
ANALYSIS = RUN / "stage86_analysis_plan.json"
PHY = RUN / "stage85_phy.json"
INPUTS = RUN / "stage85_phy"
PLAN = RUN / "stage86_plan.json"
OUT = RUN / "stage86_cases"
AUDIT = RUN / "stage86_token_audit.json"


def encoded(document):
    return (json.dumps(document, indent=2, allow_nan=False) + "\n").encode()


def pinned(path, expected):
    raw = path.read_bytes()
    check(digest(raw) == expected, "changed " + path.name)
    return json.loads(raw)


def frame(c):
    i, db, t = c["image_index"], c["snr_db"], c["trial"]
    stem = c["stem"]
    check(type(i) is type(db) is type(t) is int and 0 <= i < 40 and db in SNRS and
          t in TRIALS and stem == f"im{i:02d}_db{db}_t{t}", "reception coordinate")
    data = read_archive(INPUTS / (stem + ".npz"), c["phy_sha256"],
                        ("transmitted", "received", "crc_token_mask", "oracle_token_mask"))
    tx, rx = data["transmitted"], data["received"]
    crc, oracle = data["crc_token_mask"], data["oracle_token_mask"]
    sent, received = id_hash(tx), id_hash(rx)
    for mask in (crc, oracle):
        check(mask.dtype == np.bool_ and mask.shape == (256,) and mask.sum() % 4 == 0, "packet mask")
    errors = tx != rx
    check(not (errors & ~oracle).any(), "oracle coverage")
    if "before_bits" in c:
        check(c["tx_sha256"] == sent and c["rx_sha256"] == received, "PHY ID mismatch")
        for prefix, values, count in (("before", errors, "before"), ("crc", crc, "crc_masked"),
                                      ("oracle", oracle, "oracle_masked")):
            check(np.packbits(values, bitorder="big").tobytes().hex() == c[prefix + "_bits"]
                  and int(values.sum()) == c[count], "PHY bitmap or count " + stem)
        check(int((errors & ~crc).sum()) == c["crc_missed"], "undetected ID count")
    # Only rx and mask cross the inference boundary. Never expand CRC with oracle.
    return SimpleNamespace(tx=tx, rx=rx, mask=crc)


def make_cases(images, tokens, links):
    base.validate_images(images, tokens)
    frames = {}
    for row in links:
        h = frame(row)
        i = row["image_index"]
        coord = (row["trial"], i, row["snr_db"])
        check(coord not in frames and row["image_sha256"] == images[i]["image_sha256"]
              and np.array_equal(h.tx, tokens[i]), "duplicate frame or wrong transmitter")
        frames[coord] = (row, bool(h.mask.any()))
    check(set(frames) == set(product(TRIALS, range(40), SNRS)), "missing reception")
    probes, cases = set(), []
    for t, i, db, seed, mode in product(TRIALS, range(40), SNRS, SEEDS, (0, 1)):
        row, masked = frames[t, i, db]
        probe = masked and (t, db) not in probes and seed == SEEDS[0] and mode == 0
        if probe:
            probes.add((t, db))
        stem = row["stem"]
        cases.append(dict(key=f"{stem}_seed{seed}_c{mode}", stem=stem, image_index=i,
                          snr_db=db, trial=t, image_sha256=row["image_sha256"], phy_sha256=row["phy_sha256"],
                          seed=seed, class_mode=mode, imagenet_id=images[i]["imagenet_id"], probe_999=probe))
    check(len(probes) == 8 and len({c["key"] for c in cases}) == len(cases) == 1920, "probe or case coverage")
    return cases


def expected_plan(created):
    spec = pinned(ANALYSIS, ANALYSIS_PIN)
    check(spec["stage"] == 86 and spec["stage84_plan_sha256"] == PLAN84 and spec["stage85_phy_sha256"] == PHY85
          and spec["trials"] == list(TRIALS) and spec["seeds"] == list(SEEDS) and spec["snr_db"] == list(SNRS)
          and spec["conditioning"] == [0, 1] and spec["image_count"] == 40 and spec["receptions"] == 320
          and spec["expected_generations"] == 1920 and spec["paired_coordinates"] == 960, "experiment grid")
    parent = pinned(base.PLAN, PLAN84)
    check(sha(Path(base.__file__)) == parent["runner_sha256"] and sha(Path(schedule.__file__)) == SCHEDULE_PIN,
          "previous generation source")
    # Rebuild the parent from its frozen inputs. No previous generation or score files are needed.
    check(encoded(base.expected_plan(parent["created_utc"])) == encoded(parent), "Stage 84 inputs")
    phy = pinned(PHY, PHY85)
    lock = pinned(RUN / "stage85_phy_lock.json", phy["phy_lock_sha256"])
    check(phy["stage"] == 85 and phy["complete"] is True and phy["all_checks_passed"] is True
          and phy["stage84_phy_sha256"] == parent["phy_manifest_sha256"]
          and all(phy[k] == v for k, v in lock.items()) and phy["protocol"]["trials"] == list(TRIALS)
          and phy["images_sha256"] == parent["images_sha256"] and phy["tokens_sha256"] == parent["tokens_sha256"]
          and sum(r["crc_missed"] for r in phy["rows"]) == 2, "PHY lineage")
    images = pinned(base.IMAGES, parent["images_sha256"])
    tokens = read_archive(base.TOKENS, parent["tokens_sha256"], ["tokens"])["tokens"]
    cases = make_cases(images["rows"], tokens, phy["rows"])
    config = {k: parent[k] for k in (
        "images", "class_modes", "seeds", "snr_db", "paths", "mask_field", "shards", "dummy_label",
        "selection_sha256", "images_sha256", "tokens_sha256", "stage81_generator_sha256", "stage81_plan_sha256",
        "stage79_runner_sha256", "weights", "author_source_sha256", "generation_parameters", "threads")}
    return dict(stage=86, created_utc=created, trials=list(TRIALS), physical_receptions=320,
                expected_cases=1920, paired_coordinates=960, probe_count=8, analysis_plan_sha256=ANALYSIS_PIN,
                stage84_plan_sha256=PLAN84, stage84_runner_sha256=parent["runner_sha256"],
                stage84_phy_sha256=parent["phy_manifest_sha256"], phy_manifest_sha256=PHY85,
                phy_lock_sha256=phy["phy_lock_sha256"], runner_sha256=sha(Path(__file__)),
                schedule_source_sha256=SCHEDULE_PIN, torch_version=TORCH_VERSION, cases=cases, **config,
                protocol=spec["receiver"], limits=spec["cost"])


def prepare():
    check(not PLAN.exists() and not OUT.exists() and not AUDIT.exists(), "existing plan or outputs")
    plan = expected_plan(datetime.now(timezone.utc).isoformat())
    check(sha(base.prior.MODEL) == plan["weights"]["pretrained/official_tokcom/MaskGIT_ImageNet_256.pth"],
          "MaskGIT checkpoint")
    OUT.mkdir()
    save(PLAN, plan)
    print("Prepared 1920 cases. Plan SHA-256", sha(PLAN), flush=True)


def read_plan():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    check(raw == encoded(expected_plan(plan["created_utc"])) and OUT.is_dir(), "plan or inputs changed")
    return plan, digest(raw)


def selected(plan, through_trial, shard=None):
    check(type(through_trial) is int and through_trial in TRIALS, "trial limit")
    check(shard is None or (type(shard) is int and 0 <= shard < 3), "shard")
    seeds = SEEDS if shard is None else (SEEDS[shard],)
    cases = [c for c in plan["cases"] if c["trial"] <= through_trial and c["seed"] in seeds]
    coords = [(c["trial"], c["image_index"], c["snr_db"], c["seed"], c["class_mode"]) for c in cases]
    check(coords == list(product(TRIALS[:through_trial], range(40), SNRS, seeds, (0, 1))), "trial order or coverage")
    return cases


def checked_record(c, pin, h, ids, steps, probe, array_hash, pid, elapsed):
    check(type(pid) is int and pid > 0 and type(elapsed) is float and math.isfinite(elapsed) and elapsed >= 0,
          "invalid worker metadata")
    check(steps == schedule.steps(int(h.mask.sum())), "step schedule")
    result = receipt(c, pin, SEEDS.index(c["seed"]), h, ids, steps, probe)
    result.update(array_sha256=array_hash, torch_version=TORCH_VERSION if steps else None,
                  worker_pid=pid, elapsed_seconds=elapsed)
    return result


def verified_case(path, c, pin, h):
    raw = path.read_bytes()
    row = json.loads(raw)
    array_hash = row["array_sha256"]
    ids = read_archive(path.with_suffix(".npz"), array_hash, ["ids"])["ids"]
    expected = checked_record(c, pin, h, ids, row["steps"], row["probe_999_exact"],
                              array_hash, row["worker_pid"], row["elapsed_seconds"])
    check(raw == encoded(expected), "changed receipt " + c["key"])
    return expected, digest(raw)


def run(shard, through_trial=4, max_new=None, seconds=None):
    check(max_new is None or max_new > 0, "positive generation limit")
    check(seconds is None or seconds > 0, "positive time limit")
    deadline = time.monotonic()+seconds if seconds is not None else None
    count = 0
    plan, pin = read_plan()
    cases = selected(plan, through_trial, shard)
    previous = json.loads(AUDIT.read_bytes()) if AUDIT.exists() else None
    gen = None
    for c in cases:
        path = OUT / (c["key"] + ".json")
        h = frame(c)
        if path.exists():
            _, saved_pin = verified_case(path, c, pin, h)
            check(previous is None or previous["case_sha256"][c["key"]] == saved_pin, "audited receipt changed")
            continue
        check(previous is None, "missing audited receipt")
        if ((max_new is not None and count >= max_new)
                or (deadline is not None and time.monotonic() >= deadline)):
            print("Paused shard", shard, "after", count, "new cases. Resume from saved receipts.", flush=True)
            return
        if gen is None and h.mask.any():
            gen = base.prior.Generator(plan)
            check(str(gen.torch.__version__) == TORCH_VERSION, "torch version")
            print("Ready", shard, TORCH_VERSION, os.getpid(), flush=True)
        start = time.monotonic()
        ids, n, probe = generate(gen, c, h.rx, h.mask)
        row = checked_record(c, pin, h, ids, n, probe, None, os.getpid(), time.monotonic()-start)
        row["array_sha256"] = store_ids(path.with_suffix(".npz"), ids)
        check(sha(PLAN) == pin, "plan changed during generation")
        save(path, row)
        count += 1
        print(c["key"], "steps", n, "probe", probe, flush=True)
    print("Verified shard", shard, "through trial", through_trial, "cases", len(cases), flush=True)


def verify(through_trial=4):
    plan, pin = read_plan()
    cases = selected(plan, through_trial)
    required = {c["key"] for c in cases}
    allowed = {c["key"] for c in plan["cases"]}
    for suffix in ("json", "npz"):
        found = {p.stem for p in OUT.glob("*." + suffix)}
        check(required <= found <= allowed, "incomplete or unexpected " + suffix + " coverage")
    hashes, probes, missed = {}, [], {}
    empty = conditioned = dropped = extra = 0
    for c in cases:
        stem, key = c["stem"], c["key"]
        row, hashes[key] = verified_case(OUT / (key + ".json"), c, pin, frame(c))
        if c["probe_999"]:
            probes.append(key)
            extra += row["steps"]
        check(missed.setdefault(stem, row["unmasked_errors"]) == row["unmasked_errors"], "CRC miss changed")
        empty += int(row["steps"] == 0)
        conditioned += row["conditioned_steps"]
        dropped += row["dropped_steps"]
    check(len(probes) == 2 * through_trial and len(missed) == 80 * through_trial and conditioned == dropped
          and sha(PLAN) == pin and sha(PHY) == PHY85 and sha(ANALYSIS) == ANALYSIS_PIN, "verification totals")
    result = dict(stage=86, complete=through_trial == 4, all_checks_passed=True, plan_sha256=pin,
                  analysis_plan_sha256=ANALYSIS_PIN, trials=list(TRIALS[:through_trial]), completed_cases=len(hashes),
                  case_sha256=hashes, physical_receptions=len(missed), paired_coordinates=len(hashes)//2,
                  probe_999_exact=len(probes), probe_keys=probes, unmasked_edits=0,
                  crc_missed_input_ids=sum(missed.values()), retained_unmasked_errors=6*sum(missed.values()),
                  empty_crc_passthrough=empty, fresh_cases=len(cases)-empty,
                  reported_conditioned_steps=conditioned, reported_dropped_steps=dropped,
                  probe_steps=extra, decoding_calls=len(cases)-empty+len(probes),
                  transformer_calls=conditioned+dropped+extra,
                  runner_sha256=plan["runner_sha256"], images_sha256=plan["images_sha256"],
                  phy_manifest_sha256=plan["phy_manifest_sha256"])
    if result["complete"]:
        check(result["crc_missed_input_ids"] == 2, "undetected input count")
        if not AUDIT.exists():
            save(AUDIT, result)
        check(AUDIT.read_bytes() == encoded(result), "audit changed")
        print("Full audit SHA-256", sha(AUDIT), flush=True)
    print("Verified", len(cases), "/ 1920 cases through trial", through_trial, "probes", len(probes),
          "CRC missed input IDs", result["crc_missed_input_ids"], flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--shard", type=int, choices=range(3))
    parser.add_argument("--through-trial", type=int, choices=TRIALS)
    parser.add_argument("--max-new", type=int, help="Stop after N missing cases on this shard.")
    parser.add_argument("--seconds", type=int, help="Check wall-time limit between cases.")
    args = parser.parse_args(argv)
    if (args.max_new is not None or args.seconds is not None) and args.shard is None:
        parser.error("per-shard limits require --shard")
    if args.through_trial is not None and (args.prepare or args.check_inputs):
        parser.error("--through-trial applies only to --shard or --verify-only")
    if args.check_inputs:
        plan = expected_plan("read-only")
        print("Verified 40 images, 320 new receptions and", len(plan["cases"]), "cases. No model loaded.")
    elif args.prepare:
        prepare()
    elif args.verify_only:
        verify(args.through_trial or 4)
    else:
        run(args.shard, args.through_trial or 4, args.max_new, args.seconds)


if __name__ == "__main__":
    main()
