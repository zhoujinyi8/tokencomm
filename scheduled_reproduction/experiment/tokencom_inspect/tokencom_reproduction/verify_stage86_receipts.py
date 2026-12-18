"""Verify one complete Stage 86 channel trial using only the public JSON and NumPy.

An accepted trial has 80 receptions, 480 generated outputs and 160 derived votes.
The original score manifest binds all 640 receipts and the hashes of their parents.
Per-position equivalence codes permit checking token counts and receiver decisions.
The image decoder, generator and actual ID vectors are checked separately on the
machine holding those assets. This replay validates consistency of their records.
"""
import argparse
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np

import verify_stage84_controls as ctrl
import verify_stage84_generation as gen
import verify_stage84_public as first
import verify_stage85_phy as channel
import verify_stage85_scores as direct
from verify_stage84_controls import DEFAULT, NAMES, SEEDS, SNRS, bits, sha
from verify_stage84_generation import check, pin, same, steps

TRIALS = (1, 2, 3, 4)
PLAN = "a8e76fbf8d9cda980f2f99e4efc7cbfc25da2ba568427a73630a0b6d2d758c63"
ANALYSIS = "a0e9b6de6e2161449a99d3a9661b6823d9c8d44dd3396dc7ea3cfdd85ff91fdb"
LOCK = "df9c6d6abae08fdfa13eb7bf9a2480a22eb4bc75f5ae5d5f8a49cb0444ca9406"
RUNNER = "9e071c2cc4b0e8f2e1cb2fd7ca59893fcd0581bfee0277ff2edb321d06733668"
SCORER = "c3843ddd376415259a0e90e86dc9a94f30cc3075038ea02e01f1f68aaae8f1b0"
METRICS = (*NAMES[1:], "pixel_sha256")


def trial_id(trial):
    check(type(trial) is int and trial in TRIALS, "expected a new channel trial (1 through 4)")
    return trial


def keys(i, s, trial):
    stem = f"im{i:02d}_db{s}_t{trial}"
    return ([f"im{i:02d}_vq", stem]
            + [f"{stem}_seed{z}_c{m}" for m in (0, 1) for z in SEEDS]
            + [f"{stem}_vote_c{m}" for m in (0, 1)])


def plan_cases(plan, links, images):
    """Independently reconstruct coordinates and the first eligible probe per SNR and draw."""
    expected, probes = [], set()
    for t, i, s in product(TRIALS, range(40), SNRS):
        stem = f"im{i:02d}_db{s}_t{t}"
        f = links[stem]
        image = images[i]
        check((f["trial"], f["image_index"], f["snr_db"]) == (t, i, s)
              and f["image_sha256"] == image["image_sha256"] and f["tx_sha256"] == image["ids_sha256"],
              "image or link mismatch " + stem)
        for z, m in product(SEEDS, (0, 1)):
            probe = f["crc_masked"] > 0 and (t, s) not in probes and z == SEEDS[0] and m == 0
            if probe:
                probes.add((t, s))
            expected.append(dict(key=f"{stem}_seed{z}_c{m}", stem=stem, image_index=i, snr_db=s,
                                 trial=t, image_sha256=f["image_sha256"], phy_sha256=pin(f["phy_sha256"]),
                                 seed=z, class_mode=m, imagenet_id=image["imagenet_id"], probe_999=probe))
    check(len(probes) == 8 and len(links) == 320, "missing trial, probe or frame")
    same(plan["cases"], expected, "changed generation coordinates")
    return expected


def inputs(folder, trial):
    """Load the fixed inputs even while some generation or score files are still pending."""
    trial_id(trial)
    spec = gen.load(folder, "stage86_analysis_plan", ANALYSIS)
    plan = gen.load(folder, "stage86_plan", PLAN)
    lock = gen.load(folder, "stage86_score_lock", LOCK)
    previous, _ = gen.inputs(folder)
    controls = ctrl.verify(folder)
    check(controls["controls_sha256"] == first.CONTROL, "VQ controls changed")
    replay = channel.verify(folder, require_sionna=True)
    check(replay["sionna_receipt_verified"] and replay["all_trial_seeds"] == 25600, "channel replay")
    phy = gen.load(folder, "stage85_phy", channel.PANEL)
    gen.load(folder, "stage85_phy_lock", channel.LOCK)
    old_lock = gen.load(folder, "stage85_score_lock", lock["stage85_score_lock_sha256"])
    stored = gen.load(folder, "stage85_scores", lock["stage85_scores_sha256"])
    values = direct.check(folder)
    same(stored["lock"], old_lock, "direct score lock mismatch")
    check(spec["stage"] == plan["stage"] == lock["stage"] == 86 and
          spec["stage84_plan_sha256"] == plan["stage84_plan_sha256"] == gen.PLAN and
          spec["stage85_phy_sha256"] == plan["phy_manifest_sha256"] == channel.PANEL and
          plan["phy_lock_sha256"] == channel.LOCK and plan["analysis_plan_sha256"] == ANALYSIS and
          plan["stage84_runner_sha256"] == gen.RUNNER and plan["runner_sha256"] == RUNNER and
          plan["stage84_phy_sha256"] == ctrl.PINS["phy"] and plan["protocol"] == spec["receiver"] and
          plan["limits"] == spec["cost"], "plan lineage or protocol")
    for field in ("images", "class_modes", "seeds", "snr_db", "paths", "mask_field", "shards", "dummy_label",
                  "selection_sha256", "images_sha256", "tokens_sha256", "stage81_generator_sha256",
                  "stage81_plan_sha256", "stage79_runner_sha256", "weights", "author_source_sha256",
                  "generation_parameters", "threads"):
        same(plan[field], previous[field], "changed Stage 84 setting " + field)
    check(plan["trials"] == spec["trials"] == list(TRIALS) and
          spec["seeds"] == lock["seeds"] == list(SEEDS) and spec["snr_db"] == list(SNRS) and
          spec["conditioning"] == [0, 1] and spec["image_count"] == 40 and
          spec["receptions"] == plan["physical_receptions"] == lock["reference_direct"] == 320 and
          spec["expected_generations"] == plan["expected_cases"] == lock["generated"] == 1920 and
          spec["paired_coordinates"] == plan["paired_coordinates"] == 960 and
          spec["votes"] == lock["votes"] == 640 and plan["probe_count"] == 8, "trial configuration")
    check(lock["plan_sha256"] == PLAN and lock["scorer_sha256"] == SCORER and
          lock["stage84_scorer_sha256"] == controls["docs"]["score_lock"]["scorer_sha256"] and
          lock["vote"] == "unanimous within CRC" and lock["expected_new_records"] == 2560 and
          lock["convention"] == old_lock["convention"] and lock["threads"] == old_lock["threads"] == 4,
          "scoring protocol")
    images = controls["images"]
    links = {r["stem"]: r for r in phy["rows"]}
    cases = plan_cases(plan, links, images)
    scores = {k: [r[m] for m in NAMES] for k, r in values.items()}
    originals = {}
    for i in range(40):
        key = f"im{i:02d}_vq"
        scores[key] = controls["scores"][key]
        raw = controls["controls"]["records"][key]["score"]
        originals[key] = {m: raw[m] for m in METRICS}
    originals.update({k: r["score"] for k, r in stored["records"].items()})
    return dict(trial=trial, images=images, plan=plan, score_lock=lock, scores=scores, originals=originals,
                controls=stored["records"], cases={c["key"]: c for c in cases if c["trial"] == trial},
                phy={k: r for k, r in links.items() if r["trial"] == trial})


def receipt_hash(case, link, row):
    """Recreate the source receipt, including the order of fields in the runner's JSON."""
    key, mode = case["key"], case["class_mode"]
    masked, before, missed = link["crc_masked"], link["before"], link["crc_missed"]
    repaired, spoiled = row["repaired"], row["spoiled"]
    check(type(repaired) is type(spoiled) is int and 0 <= repaired <= before-missed <= masked
          and 0 <= spoiled <= masked-before+missed, "impossible transitions " + key)
    after = before-repaired+spoiled
    hits = masked-after+missed
    pid, elapsed = row["worker_pid"], row["elapsed_seconds"]
    check(type(pid) is int and pid > 0 and type(elapsed) is float and math.isfinite(elapsed) and elapsed >= 0,
          "generation process " + key)
    n = steps(masked)
    expected = dict(case, plan_sha256=PLAN, ids_sha256=pin(row["ids_sha256"]), shard=SEEDS.index(case["seed"]),
                    path=gen.ARMS[mode], origin="fresh" if n else "empty_crc_passthrough", masked=masked,
                    before=before, after=after, repaired=repaired, spoiled=spoiled, masked_correct=hits,
                    ter_af=hits/256, unmasked_errors=missed, steps=n, dropped_steps=n*(1-mode),
                    conditioned_steps=n*mode, dummy_label=None if mode else 0,
                    provided_label=case["imagenet_id"] if mode else None,
                    probe_999_exact=True if case["probe_999"] else None,
                    array_sha256=pin(row["array_sha256"]), torch_version="2.14.0+cpu" if n else None,
                    worker_pid=pid, elapsed_seconds=elapsed)
    same(row, expected, "generation receipt " + key)
    return sha((json.dumps(expected, indent=2, allow_nan=False) + "\n").encode())


def score_values(item, score_pin, key, role, parents, image, ids_pin, errors):
    score = item["score"]
    check(set(score) == set(METRICS) and all(type(score[m]) is float and math.isfinite(score[m]) for m in NAMES[1:])
          and abs(score["clip_clipped"]) <= 1.00001 and score["lpips_normalized"] >= 0, "score range " + key)
    pin(score["pixel_sha256"])
    expected = dict(stage=86, lock_sha256=LOCK, key=key, image_index=image["image_index"], role=role,
                    parents=parents, ids_sha256=pin(ids_pin), errors=errors, source_sha256=image["image_sha256"],
                    score=score, score_sha256=direct.record_hash(score))
    same(item, expected, "score receipt " + key)
    check(direct.record_hash(expected) == score_pin, "score digest " + key)
    return [errors/256] + [score[k] for k in NAMES[1:]]


def frame(i, s, packet, document, score_pins):
    """Audit a single reception and return the 10 x 4 score matrix and eight ID transitions."""
    order = keys(i, s, packet["trial"])
    stem = order[1]
    link, image = packet["phy"][stem], packet["images"][i]
    data = document["frames"][stem]
    check(set(data) == {"equal", "generated"} and set(data["generated"]) == set(order[2:8]),
          "generation keys " + stem)
    a = first.decode_equal(data["equal"])
    mask = bits(link["crc_bits"])
    selected = first.receiver_checks(a, mask, bits(link["before_bits"]))
    values = [packet["scores"][k] for k in order[:2]]
    scores = [packet["originals"][k] for k in order[:2]]
    ids = [link["tx_sha256"], link["rx_sha256"]]
    changes, hashes = [], {}
    for j, key in enumerate(order[2:], 2):
        item = document["scores"][key]
        counter = first.counts(a, j, mask, None if j < 8 else selected[j-8])
        check(counter["unmasked_errors"] == link["crc_missed"], "dropped undetected errors " + key)
        if j < 8:
            row = data["generated"][key]
            check(all(counter[k] == row[k] for k in counter if k not in ("selected", "changed")),
                  "transition mismatch " + key)
            hashes[key] = receipt_hash(packet["cases"][key], link, row)
            role, parents = "generated", [hashes[key]]
            ids_pin = row["ids_sha256"]
        else:
            start = 2+3*(j-8)
            role = "unanimous"
            parents = [link["phy_sha256"]] + [hashes[k] for k in order[start:start+3]]
            ids_pin = item["ids_sha256"]
        values.append(score_values(item, score_pins[key], key, role, parents, image, ids_pin, counter["after"]))
        changes.append(counter)
        ids.append(ids_pin)
        scores.append(item["score"])
    for j, k in combinations(range(10), 2):
        equal = np.array_equal(a[j], a[k])
        check(equal == (ids[j] == ids[k]), "vector equivalence " + stem)
        if equal:
            same(scores[j], scores[k], "repeated ID metrics " + stem)
    return np.asarray(values, dtype=float), changes


def tally(packet, frames):
    """Account for actual model invocations, including extra calls for label probes."""
    probes = []
    dropped = conditioned = empty = extra = retained = 0
    for key, case in packet["cases"].items():
        row = frames[case["stem"]]["generated"][key]
        dropped += row["dropped_steps"]
        conditioned += row["conditioned_steps"]
        retained += row["unmasked_errors"]
        empty += int(row["steps"] == 0)
        if case["probe_999"]:
            probes.append(key)
            extra += row["steps"]
    missed = sum(f["crc_missed"] for f in packet["phy"].values())
    check(len(packet["cases"]) == 480 and len(frames) == 80 and len(probes) == 2 and
          conditioned == dropped and retained == 6*missed, "trial aggregate")
    return dict(stage=86, trial=packet["trial"], complete=True, all_checks_passed=True,
                completed_cases=480, verified_generation_receipts=480, physical_receptions=80,
                paired_coordinates=240, verified_scores=640, unanimous_outputs=160, unmasked_edits=0,
                probe_999_exact=len(probes), probe_keys=probes, crc_missed_input_ids=missed,
                retained_unmasked_errors=retained, retained_vote_errors=2*missed, empty_crc_passthrough=empty,
                fresh_cases=480-empty, reported_conditioned_steps=conditioned, reported_dropped_steps=dropped,
                probe_steps=extra, decoding_calls=480-empty+len(probes), transformer_calls=conditioned+dropped+extra)


def check_summary(summary, trial, expected):
    pins = summary["case_sha256"]
    check(isinstance(pins, dict) and set(pins) == expected and len(pins) == 640, "score manifest coverage")
    header = dict(stage=86, trial=trial, complete=True, lock_sha256=LOCK, generated=480, unanimous=160,
                  direct_reference=80, case_sha256=pins)
    same(summary, header, "score manifest")
    return pins


def analyze(packet, document, summary):
    trial = trial_id(packet["trial"])
    grid = {k for i, s in product(range(40), SNRS) for k in keys(i, s, trial)[2:]}
    score_pins = check_summary(summary, trial, grid)
    check(set(document["frames"]) == set(packet["phy"]) and set(document["scores"]) == grid,
          "frame or score coverage")
    # Mirror the scorer cache across distinct receptions and SNRs of the same image.
    cache = {}
    for r in list(packet["controls"].values()) + list(document["scores"].values()):
        k = r["image_index"], r["ids_sha256"]
        same(cache.setdefault(k, r["score"]), r["score"], "inconsistent shared decoder output")
    grids = {s: np.empty((40, 10, 4)) for s in SNRS}
    changes = {s: [] for s in SNRS}
    for i, s in product(range(40), SNRS):
        grids[s][i], change = frame(i, s, packet, document, score_pins)
        changes[s].append(change)
    checks = tally(packet, document["frames"])
    check(sum(r["unmasked_errors"] for seq in changes.values() for group in seq for r in group[6:]) ==
          checks["retained_vote_errors"], "undetected error count in votes")
    return dict(grids=grids, changes=changes, checks=checks, document=document)


def load_public(folder, stem):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), "duplicate JSON key " + stem)
        return result
    raw = (Path(folder)/(stem+".json")).read_bytes()
    return json.loads(raw, object_pairs_hook=unique), sha(raw)


def verify(folder=DEFAULT, trial=1):
    """Read one complete trial. Other trials may be absent or still in progress."""
    packet = inputs(folder, trial)
    prefix = f"stage86_t{trial}_"
    summary, summary_pin = load_public(folder, prefix+"score_summary")
    check(direct.record_hash(summary) == summary_pin, "noncanonical score manifest")
    scores, score_pin = load_public(folder, prefix+"score_rows")
    data, public_pin = load_public(folder, prefix+"public_rows")
    same({k: v for k, v in scores.items() if k != "scores"},
         dict(stage=86, trial=trial), "score row metadata")
    same({k: v for k, v in data.items() if k != "frames"},
         dict(stage=86, trial=trial, plan_sha256=PLAN, score_rows_sha256=score_pin,
              score_summary_sha256=summary_pin), "public row metadata")
    result = analyze(packet, dict(data, scores=scores["scores"]), summary)
    result["digests"] = dict(plan=PLAN, analysis_plan=ANALYSIS, score_lock=LOCK,
                             score_summary=summary_pin, score_rows=score_pin, public_rows=public_pin,
                             stage84_controls=first.CONTROL, stage85_phy=channel.PANEL,
                             stage85_scores=packet["score_lock"]["stage85_scores_sha256"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    cli.add_argument("--trial", type=int, choices=TRIALS, required=True)
    args = cli.parse_args()
    report = verify(args.evidence, args.trial)
    print(f"Verified stage86 trial {args.trial}: 480 generations, 160 unanimous outputs, 640 score receipts")
    print(json.dumps(report["checks"], indent=2))
