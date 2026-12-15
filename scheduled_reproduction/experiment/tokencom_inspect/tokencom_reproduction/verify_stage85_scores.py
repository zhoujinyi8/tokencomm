"""Asset-free replay of 320 Stage 85 direct-decoding receipts, without model imports."""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

PIN84 = "67047db8fdb785b55a48d648c84171577f693e902d64ea5d26e14a6a86891cff"
IMAGES = "fcf5193ef5bc81c6477d79bcfdc5bce7d5469846bc66b8a3a733ba1d70a8e01a"
SCORER = "91420363362240c7e08f5b6390fb864922e96a5faa70ebf1bff430ca2024a371"
METRICS = ("psnr_raw", "lpips_normalized", "clip_clipped")
HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError("Stage85 direct: " + reason)


def canonical(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8")


def record_hash(obj):
    return sha256(canonical(obj)).hexdigest()


def pin(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "SHA-256 format")
    return value


def read(folder, name, expected=None):
    raw = (Path(folder) / (name + ".json")).read_bytes()
    h = sha256(raw).hexdigest()
    require(expected is None or h == expected, "changed " + name)
    return json.loads(raw), h


def expected_lock(old, images, phy_digest):
    require(old["stage"] == 84 and old["threads"] == 4 and old["weight_sha256"]["vq"] == images["vqgan_sha256"],
            "baseline score lock")
    return dict(stage=85, stage84_score_lock_sha256=PIN84, stage79_scorer_sha256=old["stage79_scorer_sha256"],
                scorer_sha256=SCORER, images_sha256=IMAGES, phy_manifest_sha256=phy_digest,
                tokens_sha256=images["tokens_sha256"], threads=4, expected_records=320,
                role="direct", trials=[1, 2, 3, 4], snr_db=[6, 8], convention=old["convention"])


def validate(row, original, lock_pin, actual, expected_hash):
    i, s, t = row["image_index"], row["snr_db"], row["trial"]
    stem = row["stem"]
    require(type(i) is type(s) is type(t) is int and stem == f"im{i:02d}_db{s}_t{t}" and
            i == original["image_index"] and row["image_sha256"] == original["image_sha256"] and
            row["tx_sha256"] == original["ids_sha256"], "source identity " + stem)
    errors = int(pin(row["before_bits"]), 16).bit_count()
    require(type(row["before"]) is int and row["before"] == errors and
            (pin(row["rx_sha256"]) == row["tx_sha256"]) == (errors == 0), "received mismatch " + stem)
    score = actual["score"]
    require(set(score) == {*METRICS, "pixel_sha256"} and all(type(score[k]) is float and math.isfinite(score[k])
            for k in METRICS) and score["lpips_normalized"] >= 0 and abs(score["clip_clipped"]) <= 1.00001,
            "score fields or range " + stem)
    pin(score["pixel_sha256"])
    expected = dict(stem=stem, stage=85, role="direct", image_index=i, snr_db=s, trial=t,
                    image_sha256=row["image_sha256"], phy_sha256=pin(row["phy_sha256"]),
                    ids_sha256=row["rx_sha256"], errors=errors, lock_sha256=lock_pin,
                    score=score, score_sha256=record_hash(score))
    require(canonical(expected) == canonical(actual) and record_hash(expected) == expected_hash, "receipt " + stem)
    return dict(residual_ter=errors/256, **{k: score[k] for k in METRICS})


def check(folder):
    old, _ = read(folder, "stage84_score_lock", PIN84)
    images, _ = read(folder, "stage84_images", IMAGES)
    phy, phy_pin = read(folder, "stage85_phy")
    require(phy["stage"] == 85 and phy["complete"] is True and phy["all_checks_passed"] is True and
            phy["images_sha256"] == IMAGES and phy["tokens_sha256"] == images["tokens_sha256"],
            "channel inputs changed")
    lock = expected_lock(old, images, phy_pin)
    lock_pin = record_hash(lock)
    if (Path(folder) / "stage85_score_lock.json").is_file():
        read(folder, "stage85_score_lock", lock_pin)
    document, _ = read(folder, "stage85_scores")
    expected = dict(stage=85, complete=True, role="direct", cases=320, lock=lock, lock_sha256=lock_pin)
    metadata = {k: v for k, v in document.items() if k not in ("records", "case_sha256")}
    require(canonical(expected) == canonical(metadata), "score protocol or summary")
    rows = {r["stem"]: r for r in phy["rows"]}
    grid = {f"im{i:02d}_db{s}_t{t}" for i, s, t in product(range(40), (6, 8), range(1, 5))}
    records, pins = document["records"], document["case_sha256"]
    require(len(phy["rows"]) == 320 and set(rows) == set(records) == set(pins) == grid,
            "missing or duplicated frame")
    return {stem: validate(row, images["rows"][row["image_index"]], lock_pin, records[stem], pins[stem])
            for stem, row in rows.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=HERE / "evidence" if (HERE / "evidence").exists()
                     else HERE.parents[2] / "evidence")
    rows = check(cli.parse_args().evidence)
    print("Verified", len(rows), "new direct scores and receipt digests")
