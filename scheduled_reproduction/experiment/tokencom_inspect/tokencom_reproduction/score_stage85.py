"""Score direct decoding on the 320 additional 6/8 dB channel draws.

Run --check-inputs first, then run without flags to resume. --verify-only
requires all outputs. Both verification modes avoid model imports and writes.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import score_stage79 as metrics
import score_stage84 as prior
from score_stage79 import RUN, arrays, digest, ids_hash, load, sha, validate_score


PHY = RUN / "stage85_phy.json"
INPUTS = RUN / "stage85_phy"
LOCK = RUN / "stage85_score_lock.json"
SCORES = RUN / "stage85_scores"
SUMMARY = RUN / "stage85_scores.json"
PIN84 = "67047db8fdb785b55a48d648c84171577f693e902d64ea5d26e14a6a86891cff"
IMAGES = "fcf5193ef5bc81c6477d79bcfdc5bce7d5469846bc66b8a3a733ba1d70a8e01a"
METRICS = ("psnr_raw", "lpips_normalized", "clip_clipped", "pixel_sha256")


def require(ok, reason):
    if not ok:
        raise ValueError("Stage85: " + reason)


def encode(document):
    return (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def ensure(path, document, readonly):
    """Install a complete file by hard link. Never overwrite a prior receipt."""
    data = encode(document)
    if not path.exists():
        require(not readonly, "missing " + path.name)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            source = Path(tmp) / path.name
            source.write_bytes(data)
            try:
                os.link(source, path)
            except FileExistsError:
                pass
    require(path.read_bytes() == data, "existing receipt differs " + path.name)
    return digest(data)


def frame(row, tokens, sources):
    i, db, trial = row["image_index"], row["snr_db"], row["trial"]
    stem = f"im{i:02d}_db{db}_t{trial}"
    require(type(i) is type(db) is type(trial) is int and 0 <= i < 40 and db in (6, 8)
            and 1 <= trial <= 4 and row["stem"] == stem, "frame coordinate")
    require(row["image_sha256"] == sources[i]["source_sha256"], "image identity " + stem)
    archive = arrays(INPUTS / (stem + ".npz"), row["phy_sha256"])
    require(set(archive) == {"received", "transmitted", "crc_token_mask", "oracle_token_mask"}, stem)
    tx, rx = archive["transmitted"], archive["received"]
    require(tx.dtype == rx.dtype == np.dtype("<i4") and np.array_equal(tx, tokens[i]) and
            ids_hash(tx) == row["tx_sha256"] and ids_hash(rx) == row["rx_sha256"], "ID mismatch " + stem)
    errors = tx != rx
    require(prior.bitmap(errors) == row["before_bits"] and row["before"] == int(errors.sum()),
            "error count " + stem)
    for k in ("crc", "oracle"):
        mask = archive[k + "_token_mask"]
        require(prior.bitmap(mask) == row[k + "_bits"] and int(mask.sum()) == row[k + "_masked"],
                "packet mask " + stem)
    require(not (errors & ~archive["oracle_token_mask"]).any() and
            int((errors & ~archive["crc_token_mask"]).sum()) == row["crc_missed"], "coverage " + stem)
    return rx


def setup():
    old = load(RUN / "stage84_score_lock.json", PIN84)
    require(sha(Path(prior.__file__)) == old["scorer_sha256"] and
            sha(Path(metrics.__file__)) == old["stage79_scorer_sha256"], "scoring source changed")
    # Recompute the original lock, including runtime versions, VQGAN source,
    # VQGAN/CLIP/LPIPS/AlexNet files, 40 originals and their transmitted IDs.
    rebuilt, files, tokens, sources, _, _ = prior.setup()
    require(encode(rebuilt) == encode(old) and old["threads"] == metrics.THREADS == 4, "scoring lock changed")
    image_doc = load(RUN / "stage84_images.json", IMAGES)
    raw = PHY.read_bytes()
    data = json.loads(raw)
    require(data["stage"] == 85 and data["complete"] is True and data["all_checks_passed"] is True and
            data["images_sha256"] == IMAGES and data["tokens_sha256"] == image_doc["tokens_sha256"],
            "channel provenance")
    frames = {}
    for row in data["rows"]:
        stem = row["stem"]
        require(stem not in frames, "duplicate " + stem)
        frames[stem] = (row, frame(row, tokens, sources))
    require(len(frames) == 320, "incomplete panel")
    lock = dict(stage=85, stage84_score_lock_sha256=PIN84, stage79_scorer_sha256=old["stage79_scorer_sha256"],
                scorer_sha256=sha(Path(__file__)), images_sha256=IMAGES, phy_manifest_sha256=digest(raw),
                tokens_sha256=image_doc["tokens_sha256"], threads=4, expected_records=320,
                role="direct", trials=[1, 2, 3, 4], snr_db=[6, 8], convention=old["convention"])
    return lock, files, sources, frames


def receipt(row, lock_pin, score):
    validate_score(score)
    require(set(score) == set(METRICS) and all(type(score[m]) is float for m in METRICS[:3]),
            "unexpected score fields")
    return dict(stem=row["stem"], stage=85, role="direct", image_index=row["image_index"],
                snr_db=row["snr_db"], trial=row["trial"], image_sha256=row["image_sha256"],
                phy_sha256=row["phy_sha256"], ids_sha256=row["rx_sha256"], errors=row["before"],
                lock_sha256=lock_pin, score=score, score_sha256=digest(encode(score)))


def execute(check_inputs=False, verify_only=False):
    require(not (check_inputs and verify_only), "mode")
    lock, files, sources, frames = setup()
    readonly = check_inputs or verify_only
    lock_pin = digest(encode(lock))
    if not readonly:
        SCORES.mkdir(exist_ok=True)
    saved = {path.stem for path in SCORES.glob("*.json")}
    require(saved <= set(frames), "unexpected score file")
    if LOCK.exists() or not check_inputs or saved or SUMMARY.exists():
        ensure(LOCK, lock, readonly)
    require(not (verify_only or SUMMARY.exists()) or len(saved) == 320, "incomplete direct scores")
    print("Verified 40 sources and 320 additional receptions. Existing scores:", len(saved), flush=True)
    records, pins = {}, {}
    model = None
    # Validate all existing results before computing any missing one.
    order = sorted(frames, key=lambda s: (s not in saved, frames[s][0]["trial"], s))
    for stem in order:
        row, rx = frames[stem]
        path = SCORES / (stem + ".json")
        if path.exists():
            score = load(path)["score"]
        elif check_inputs:
            continue
        else:
            require(not readonly, "missing receipt " + stem)
            if model is None:
                model = metrics.Models(files)
            score = model.score(sources[row["image_index"]], rx)
        rec = receipt(row, lock_pin, score)
        pins[stem] = ensure(path, rec, readonly)
        records[stem] = rec
        if not readonly and (len(records) == 1 or len(records) % 10 == 0):
            print(f"Stage85 direct {len(records)}/320 {stem}", flush=True)
    if check_inputs and not SUMMARY.exists():
        print("Existing direct scores verified:", len(records), flush=True)
        return
    require(len(records) == 320 and sha(PHY) == lock["phy_manifest_sha256"] and
            sha(Path(__file__)) == lock["scorer_sha256"] and sha(LOCK) == lock_pin, "final input drift")
    require(all(sha(SCORES / (stem + ".json")) == pin for stem, pin in pins.items()), "score drift")
    summary = dict(stage=85, complete=True, role="direct", cases=320, lock=lock, lock_sha256=lock_pin,
                   records=records, case_sha256=pins)
    pin = ensure(SUMMARY, summary, readonly)
    print("Verified 320 new direct scores. SHA-256", pin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    execute(**vars(parser.parse_args()))
