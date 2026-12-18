"""Export de-identified, paired records after local verification of raw model outputs."""
import argparse
import json
from pathlib import Path
import numpy as np

import run_stage87_masks as job
from run_stage87_masks import RUN, SEEDS, check, digest, sha, read_archive
from score_stage79 import validate_score
from score_stage85 import encode, ensure

COUNTS = ("after", "masked", "steps", "repaired", "spoiled", "ter_af", "ids_sha256")
QUALITY = ("clip_clipped", "lpips_normalized", "psnr_raw")


def bitmap(values):
    return np.packbits(values, bitorder="big").tobytes().hex()


def arm(meta, score):
    check(meta["after"] == score["errors"] and meta["key"] == score["key"]
          and score["role"] == "generated", "score identity")
    validate_score(score["score"])
    return {**{k: meta[k] for k in COUNTS}, **{k: score["score"][k] for k in QUALITY}}


def pair(c, pin, ls, old, scores):
    key, stem = c["key"], c["stem"]
    h = job.frame(c)
    path = job.OUT / (key + ".json")
    row, parent = job.verified_case(path, c, pin, h)
    ids = read_archive(path.with_suffix(".npz"), row["array_sha256"], ["ids"])["ids"]
    raw = (RUN / "stage87_scores" / path.name).read_bytes()
    score = json.loads(raw)
    check(raw == encode(score) and score["parents"] == [parent] and score["lock_sha256"] == ls
          and score["ids_sha256"] == row["ids_sha256"] and score["image_index"] == c["image_index"]
          and score["source_sha256"] == c["image_sha256"] and score["stage"] == 87 and
          score["score_sha256"] == digest(encode(score["score"])), "score provenance")
    alternate = arm(row, score)
    changed = ids != h.tx
    prior = h.rx != h.tx
    alternate.update(masked_correct=row["masked_correct"], unmasked_errors=row["unmasked_errors"],
                     pixel_sha256=score["score"]["pixel_sha256"], case_sha256=parent,
                     score_sha256=digest(raw), repair_bits=bitmap(prior & ~changed),
                     spoil_bits=bitmap(~prior & changed))
    crc = old[stem]["generated"][key]
    baseline = scores[key]
    check(crc["phy_sha256"] == row["phy_sha256"] and crc["provided_label"] == row["provided_label"]
          and crc["seed"] == c["seed"] and crc["before"] == row["before"]
          and crc["ids_sha256"] == c["crc_ids_sha256"] == baseline.get("ids_sha256", baseline["score"].get("ids_sha256")),
          "CRC mismatch")
    return dict(key=key, stem=stem, phy_sha256=c["phy_sha256"], trial=c["trial"], image_index=c["image_index"],
                snr_db=c["snr_db"], seed=c["seed"], before=row["before"], crc=arm(crc, baseline), oracle=alternate)


def export(t, n, out):
    check(n in (10, 20, 30, 40) and (t == 1 or n == 40), "balanced coverage")
    plan, pin = job.read_plan()
    lock = RUN / "stage87_score_lock.json"
    check(json.loads(lock.read_bytes())["plan_sha256"] == pin, "score setup")
    ls = sha(lock)
    tag = "stage86_t" + str(t) if t else "stage84"
    old = json.loads((RUN / f"{tag}_public_rows.json").read_bytes())["frames"]
    scores = json.loads((RUN / f"{tag}_score_rows.json").read_bytes())["scores"]
    rows = [pair(c, pin, ls, old, scores) for c in plan["cases"] if c["trial"] == t and c["image_index"] < n]
    check(len(rows) == n * 2 * len(SEEDS), "incomplete")
    data = dict(stage=87, trial=t, rows=rows, analysis_plan_sha256=job.SPEC_PIN, plan_sha256=pin, score_lock_sha256=ls)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"stage87_t{t}_paired.json"
    ensure(dest, data, False)
    print("Checked", len(rows), "paired outputs", dest.name, sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=int, choices=job.TRIALS, required=True)
    parser.add_argument("--images", type=int, choices=(10,20,30,40), default=40)
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    if args.images < 40 and args.out.resolve() == RUN.resolve():
        parser.error("Use a dedicated --out directory for a partial draw.")
    export(args.trial, args.images, args.out)
