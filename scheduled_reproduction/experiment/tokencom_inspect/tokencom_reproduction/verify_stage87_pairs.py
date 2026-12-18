"""Independent public audit of one Stage 87 paired document before analysis.

Pinned PHY bitmaps and CRC generation/score rows anchor all comparisons.
Repair and spoil maps describe error-state transitions in source-token order.
They cannot attest neural inference, wrong-ID to wrong-ID changes, or image
scores. Oracle array, pixel, generation and score digests are format-checked
only. The original private arrays and models are not required by this audit.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

from verify_stage87_design import LABELS, SEEDS, SNRS, TRIALS, steps

ANALYSIS = "a1e20579116eee01e3098843b195e9a3b0d9aa06e4834f6b9fd7c434f7848d3c"
PHY = {84: "dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8",
       85: "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"}
# The generation records bind the corresponding public score files by SHA-256.
PUBLIC = {
    0: "85e18baaeea34a31bdf05f288e8c3fb492b3396704ba579b31652a2f6b198da3",
    1: "19d7fbabcb70bfd6e569221eda4c2d3546dd22ebd7ca8755d70f651bac9a9314",
    2: "9571540680e80eabffea09e2053606f76cf34c6e558703e407571e1906b08637",
    3: "96276588dc57012aa0cb69df8fe59647562f79fe62e7937fdf57d829b58c1274",
    4: "8bb25aeb837542351a90cef5f98ffd017a20ba84d8cb65c5c6bf7c2ac55b3168",
}
METRICS = ("clip_clipped", "lpips_normalized", "psnr_raw")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def hex64(value, name):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "invalid " + name)
    return value


def unique(pairs):
    record = dict(pairs)
    require(len(record) == len(pairs), "duplicate JSON member")
    return record


def read_pinned(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "changed " + path.name)
    return json.loads(raw, object_pairs_hook=unique)


def same(actual, expected, reason):
    for k, value in expected.items():
        require(k in actual and type(actual[k]) is type(value) and actual[k] == value, reason + " " + k)


def sources(folder, trial):
    stage, run = (85, f"stage86_t{trial}") if trial else (84, "stage84")
    phy = read_pinned(folder/f"stage{stage}_phy.json", PHY[stage])
    generated = read_pinned(folder/f"{run}_public_rows.json", PUBLIC[trial])
    scores = read_pinned(folder/f"{run}_score_rows.json", generated["score_rows_sha256"])
    frames = {f["stem"]: f for f in phy["rows"] if f["trial"] == trial}
    require(len(frames) == len(generated["frames"]) == 80, "expected 80 source frames")
    return frames, generated["frames"], scores["scores"]


def check_crc(row, frame, control, score):
    key = row["key"]
    label = LABELS[row["image_index"] % 10]
    same(control, dict(key=key, stem=frame["stem"], seed=row["seed"], image_index=row["image_index"],
                       snr_db=row["snr_db"], class_mode=1, provided_label=label,
                       phy_sha256=frame["phy_sha256"], before=frame["before"], masked=frame["crc_masked"],
                       unmasked_errors=frame["crc_missed"], steps=steps(frame["crc_masked"])), "CRC source " + key)
    same(score, dict(key=key, role="generated", errors=control["after"]), "CRC score " + key)
    meta = score if row["trial"] else score["score"]
    same(meta, dict(ids_sha256=control["ids_sha256"], source_sha256=frame["image_sha256"]), "CRC IDs " + key)
    expected = {k: control[k] for k in ("ids_sha256", "after", "masked", "steps", "repaired", "spoiled", "ter_af")}
    expected.update({k: score["score"][k] for k in METRICS})
    same(row["crc"], expected, "CRC mismatch " + key)


def check_oracle(arm, frame):
    for field in ("ids_sha256", "pixel_sha256", "case_sha256", "score_sha256"):
        hex64(arm[field], field)
    for metric in METRICS:
        require(type(arm[metric]) in (float, int) and math.isfinite(arm[metric]), "non-finite " + metric)
    require(-1.00001 <= arm["clip_clipped"] <= 1.00001, "CLIP cosine")
    # Positions 0..255 correspond to the most through least significant bits
    # of each 64-character hex string, as in np.packbits(..., bitorder="big").
    errors = int(hex64(frame["before_bits"], "before_bits"), 16)
    mask = int(hex64(frame["oracle_bits"], "oracle_bits"), 16)
    fixed = int(hex64(arm["repair_bits"], "repair_bits"), 16)
    damaged = int(hex64(arm["spoil_bits"], "spoil_bits"), 16)
    masked = mask.bit_count()
    require(errors.bit_count() == frame["before"] and masked == frame["oracle_masked"] and
            masked % 4 == 0 and not errors & ~mask, "invalid offline mask")
    require(not (fixed | damaged) & ~mask, "transition outside offline mask")
    require(not fixed & ~errors and not damaged & errors, "wrong source error state")
    remaining = (errors & ~fixed) | damaged
    hits = (mask & ~remaining).bit_count()
    same(arm, dict(repaired=fixed.bit_count(), spoiled=damaged.bit_count(), masked=masked,
                   after=remaining.bit_count(), masked_correct=hits, unmasked_errors=0, steps=steps(masked),
                   ter_af=hits/256), "offline transitions")


def validate(document, trial, frames, generated, scores):
    same(document, dict(stage=87, trial=trial, analysis_plan_sha256=ANALYSIS), "trial document")
    rows = document["rows"]
    n, remainder = divmod(len(rows), len(SNRS)*len(SEEDS))
    require(isinstance(rows, list) and not remainder and n in ((10, 20, 30, 40) if trial == 1 else (40,)),
            "unbalanced trial")
    expected = set(product(range(n), SNRS, SEEDS))
    for row in rows:
        i, db, seed = (row[k] for k in ("image_index", "snr_db", "seed"))
        coords = i, db, seed
        require(all(type(v) is int for v in coords) and coords in expected, "duplicate or invalid coordinate")
        expected.remove(coords)
        stem = f"im{i:02d}_db{db}" + (f"_t{trial}" if trial else "")
        key = f"{stem}_seed{seed}_c1"
        frame = frames[stem]
        same(frame, dict(image_index=i, snr_db=db, trial=trial), "physical coordinate")
        same(row, dict(trial=trial, stem=stem, key=key, before=frame["before"],
                       phy_sha256=frame["phy_sha256"]), "pair " + key)
        for obj in (row, row["crc"], row["oracle"]):
            optional = dict(trial=trial, image_index=i, snr_db=db, seed=seed, class_mode=1,
                            imagenet_id=LABELS[i % 10], provided_label=LABELS[i % 10],
                            supplied_label=LABELS[i % 10], phy_sha256=frame["phy_sha256"],
                            before=frame["before"], crc_missed=frame["crc_missed"])
            same(obj, {k: v for k, v in optional.items() if k in obj}, "pair metadata " + key)
        check_crc(row, frame, generated[stem]["generated"][key], scores[key])
        check_oracle(row["oracle"], frame)
    require(not expected, "missing pair")


def verify(evidence, trial):
    """Return the original validated document and its byte-level digest."""
    require(type(trial) is int and trial in TRIALS, "trial must be 1, 2, 3, 4 or 0")
    folder = Path(evidence)
    read_pinned(folder / "stage87_analysis_plan.json", ANALYSIS)
    raw = (folder / f"stage87_t{trial}_paired.json").read_bytes()
    doc = json.loads(raw, object_pairs_hook=unique)
    for name in ("plan", "score_lock"):
        key = name + "_sha256"
        value = hex64(doc[key], key)
        path = folder / ("stage87_" + name + ".json")
        if path.exists():
            read_pinned(path, value)
    validate(doc, trial, *sources(folder, trial))
    return doc, sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--trial", required=True, type=int, choices=TRIALS)
    args = parser.parse_args()
    doc, digest = verify(args.evidence, args.trial)
    count = len(doc["rows"])
    print(f"Verified stage87 trial {args.trial}: {count//6} images, {count//3} frames, "
          f"{count} pairs, {count} repair/spoil bitmap pairs. SHA-256 {digest}")


if __name__ == "__main__":
    main()
