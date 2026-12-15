"""Reconstruct all Stage 84 generation receipts using public evidence only.

This checks the frozen experiment, mask schedule, reported probes, receipt hashes
and token accounting. Replaying the neural network or inspecting the original ID
arrays remains a separate local check. No model library is imported here.
"""
from bisect import bisect_left
from hashlib import sha256
from itertools import accumulate, product
import json
import math
from pathlib import Path
import re

import numpy as np

PLAN = "b655e548d87c2d9c41dee7a1b0db29a8dde784c83b574ad88ca7b0f20f47b65a"
ANALYSIS = "1d12edce3859753aca618a366c768d6248ad1e14b9b48e32c69300ca64f264d5"
PRIOR = "a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e"
RUNNER = "b0c6123e94148a45f654369707f14bf20d21d64bf345a2aff0e67850525c81dd"
SEEDS = (20261124, 20261125, 20261126)
SNRS = (6, 8)
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
ARMS = ("receiver_crc_without_cmi", "receiver_crc_with_cmi")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pin(value):
    check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "expected 64 hex characters")
    return value


def load(folder, name, expected):
    raw = (Path(folder) / (name + ".json")).read_bytes()
    check(sha256(raw).hexdigest() == expected, "changed " + name)
    return json.loads(raw)


def same(actual, expected, message):
    # Distinguish bool from int, and integer counts from floating point numbers.
    def canonical(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    check(canonical(actual) == canonical(expected), message)


def schedule():
    # Author's 32-step arccos scheduler. The last allocation absorbs rounding.
    values = [math.acos(1-i/31) for i in range(32)]
    sizes = [max(1, round(256*v/sum(values))) for v in values]
    sizes[-1] += 256 - sum(sizes)
    return tuple(accumulate(sizes))


BOUNDARIES = schedule()


def steps(masked):
    check(type(masked) is int and 0 <= masked <= 256, "invalid masked count")
    return 1 + bisect_left(BOUNDARIES, masked) if masked else 0


def check_image_grid(images, prior, plan):
    rows = images["rows"]
    check(images["stage"] == 84 and images["images"] == len(rows) == 40 and
          images["matched_historical_ids"] == 2560 and images["tokens_sha256"] == plan["tokens_sha256"]
          and images["vqgan_sha256"] == plan["weights"]["pretrained/official_tokcom/last.ckpt"],
          "image provenance")
    old_images = {c["image_sha256"] for c in prior["cases"]}
    check(len(old_images) == 10 and not old_images.intersection(r["image_sha256"] for r in rows),
          "image overlap with prior ten")
    for field in ("image_sha256", "pixel_sha256", "ids_sha256"):
        check(len({pin(r[field]) for r in rows}) == 40, "duplicate " + field)
    selected = []
    for i, row in enumerate(rows):
        rank, label = divmod(i, 10)
        expected = dict(image_index=i, source_index=10*label+rank+1, label=label,
                        imagenet_id=LABELS[label], image_sha256=row["image_sha256"], pixel_sha256=row["pixel_sha256"])
        same(row, dict(expected, ids_sha256=row["ids_sha256"]), "class or selection order")
        selected.append(expected)
    raw = json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
    check(sha256(raw).hexdigest() == images["selection_sha256"] == plan["selection_sha256"], "selection digest")


def reception(f, image, perm_base):
    i, db = image["image_index"], f["snr_db"]
    check(db in SNRS and f["image_index"] == i and f["stem"] == f"im{i:02d}_db{db}" and f["trial"] == 0 and
          f["image_sha256"] == image["image_sha256"] and f["tx_sha256"] == image["ids_sha256"], "PHY coordinate")
    order = np.random.Generator(np.random.PCG64(perm_base+i)).permutation(256)
    check(sha256(order.astype("<i8").tobytes()).hexdigest() == f["perm_sha256"], "packet permutation")

    def unpack(name):
        data = np.frombuffer(bytes.fromhex(pin(f[name])), dtype=np.uint8)
        return np.unpackbits(data, bitorder="big")[order].astype(bool).reshape(4, 64)

    before, crc, oracle = map(unpack, ("before_bits", "crc_bits", "oracle_bits"))
    check(np.all(crc == crc[0]) and np.all(oracle == before.any(axis=0)), "inconsistent packet masks")
    check(int(before.sum()) == f["before"] and int(crc.sum()) == f["crc_masked"] and
          int(oracle.sum()) == f["oracle_masked"] and int((before & ~crc).sum()) == f["crc_missed"],
          "inconsistent reception counts")
    check((pin(f["rx_sha256"]) == f["tx_sha256"]) == (f["before"] == 0), "received ID digest")


def inputs(folder):
    plan = load(folder, "stage84_plan", PLAN)
    protocol = load(folder, "stage84_analysis_plan", ANALYSIS)
    old = load(folder, "stage81_plan", PRIOR)
    images = load(folder, "stage84_images", plan["images_sha256"])
    phy = load(folder, "stage84_phy", plan["phy_manifest_sha256"])
    check(plan["stage"] == protocol["stage"] == 84 and plan["analysis_plan_sha256"] == ANALYSIS
          and plan["stage81_plan_sha256"] == PRIOR and plan["runner_sha256"] == RUNNER
          and plan["stage81_generator_sha256"] == old["runner_sha256"]
          and all(plan[k] == old[k] for k in ("stage79_runner_sha256", "author_source_sha256", "weights",
                                              "threads", "generation_parameters", "seeds")), "generation source")
    check(plan["images"] == protocol["image_count"] == 40 and plan["expected_cases"] ==
          protocol["expected_generations"] == 480 and plan["physical_receptions"] == protocol["baseline_receptions"] == 80
          and plan["paired_coordinates"] == 240 and plan["seeds"] == protocol["seeds"] == list(SEEDS)
          and plan["snr_db"] == protocol["snr_db"] == list(SNRS) and plan["paths"] == list(ARMS)
          and plan["class_modes"] == protocol["conditioning"] == [0, 1] and plan["dummy_label"] == 0
          and plan["mask_field"] == "crc_token_mask" and plan["shards"] == 3 and plan["probe_count"] == 2,
          "generation grid")
    check_image_grid(images, old, plan)
    check(phy["complete"] is True and phy["all_checks_passed"] is True and phy["stage"] == 84
          and phy["images_sha256"] == plan["images_sha256"] and phy["tokens_sha256"] == plan["tokens_sha256"]
          and len(phy["rows"]) == 80, "PHY provenance")
    links = {row["stem"]: row for row in phy["rows"]}
    check(set(links) == {f"im{i:02d}_db{s}" for i, s in product(range(40), SNRS)}, "PHY coverage")
    expected, probes = [], set()
    for i, db in product(range(40), SNRS):
        image = images["rows"][i]
        name = f"im{i:02d}_db{db}"
        f = links[name]
        reception(f, image, phy["protocol"]["perm_base"])
        for seed, mode in product(SEEDS, (0, 1)):
            probe = f["crc_masked"] > 0 and db not in probes and seed == SEEDS[0] and mode == 0
            if probe:
                probes.add(db)
            expected.append(dict(key=f"{name}_seed{seed}_c{mode}", stem=name, image_index=i, snr_db=db,
                                 image_sha256=image["image_sha256"], phy_sha256=pin(f["phy_sha256"]),
                                 seed=seed, class_mode=mode, imagenet_id=image["imagenet_id"], probe_999=probe))
    check(len(probes) == 2, "placeholder probe coverage")
    same(plan["cases"], expected, "inconsistent case mapping")
    return plan, links


def receipt_hash(case, f, actual):
    """Independent count balance and byte replay in the original field order."""
    key = case["key"]
    masked, before, missed = f["crc_masked"], f["before"], f["crc_missed"]
    wrong_inside = before - missed
    repaired, spoiled = actual["repaired"], actual["spoiled"]
    check(type(repaired) is type(spoiled) is int and 0 <= repaired <= wrong_inside <= masked
          and 0 <= spoiled <= masked - wrong_inside, "impossible token changes " + key)
    after = before - repaired + spoiled
    hits = masked - after + missed
    h = pin(actual["ids_sha256"])
    check((h == f["tx_sha256"]) == (after == 0) and
          (h != f["rx_sha256"] or (repaired == 0 and spoiled == 0)) and
          (masked or h == f["rx_sha256"]), "output ID identity " + key)
    pid, seconds = actual["worker_pid"], actual["elapsed_seconds"]
    check(type(pid) is int and pid > 0 and type(seconds) is float and math.isfinite(seconds)
          and seconds >= 0, "worker metadata " + key)
    mode, n = case["class_mode"], steps(masked)
    result = dict(case, plan_sha256=PLAN, ids_sha256=h, shard=SEEDS.index(case["seed"]), path=ARMS[mode],
                  origin="fresh" if n else "empty_crc_passthrough", masked=masked, before=before, after=after,
                  repaired=repaired, spoiled=spoiled, masked_correct=hits, ter_af=hits/256,
                  unmasked_errors=missed, steps=n, dropped_steps=n*(1-mode), conditioned_steps=n*mode,
                  dummy_label=None if mode else 0, provided_label=case["imagenet_id"] if mode else None,
                  probe_999_exact=True if case["probe_999"] else None, array_sha256=pin(actual["array_sha256"]),
                  torch_version="2.14.0+cpu" if n else None, worker_pid=pid, elapsed_seconds=seconds)
    same(actual, result, "generation receipt " + key)
    raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    return sha256(raw).hexdigest()


def verify(folder, document, audit):
    """Verify supplied Python dictionaries against the public JSON input files."""
    plan, links = inputs(folder)
    frames = document["frames"]
    check(isinstance(frames, dict) and set(frames) == set(links) and len(frames) == 80, "reception coverage")
    for stem, frame in frames.items():
        keys = {f"{stem}_seed{z}_c{m}" for z, m in product(SEEDS, (0, 1))}
        check(isinstance(frame["generated"], dict) and set(frame["generated"]) == keys, "generation coverage " + stem)
    hashes, probes = {}, []
    dropped = conditioned = empty = 0
    for case in plan["cases"]:
        stem, key = case["stem"], case["key"]
        actual = frames[stem]["generated"][key]
        hashes[key] = receipt_hash(case, links[stem], actual)
        if case["probe_999"]:
            probes.append(key)
        dropped += actual["dropped_steps"]
        conditioned += actual["conditioned_steps"]
        empty += int(not actual["masked"])
    check(len(hashes) == 480 and len(probes) == 2 and dropped == conditioned, "aggregate coverage")
    summary = dict(stage=84, complete=True, all_checks_passed=True, plan_sha256=PLAN,
                   analysis_plan_sha256=ANALYSIS, completed_cases=len(hashes), physical_receptions=80,
                   paired_coordinates=240, probe_999_exact=len(probes), probe_keys=probes, unmasked_edits=0,
                   empty_crc_passthrough=empty, fresh_cases=480-empty, reported_conditioned_steps=conditioned,
                   reported_dropped_steps=dropped, runner_sha256=RUNNER, images_sha256=plan["images_sha256"],
                   phy_manifest_sha256=plan["phy_manifest_sha256"])
    same(audit, dict(summary, case_sha256=hashes), "generation audit or receipt digests")
    return dict(summary, verified_generation_receipts=len(hashes))
