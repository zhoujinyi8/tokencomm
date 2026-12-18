"""Read-only stage85 replay with the original TensorFlow/Sionna backend.

This comparison never writes transmission inputs or modifies the NumPy study.
It produces a separate diagnostic receipt, retaining all mismatches if present.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import cache_stage84_phy as phy
import cache_stage85_phy as extra

PHY = "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"
KEYS = ("transmitted", "received", "crc_token_mask", "oracle_token_mask")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1 << 20):
            h.update(data)
    return h.hexdigest()


def compare(values, official):
    phy.check(set(values) == set(official) == set(KEYS), "case fields")
    result = {}
    for key in KEYS:
        a, b = values[key], official[key]
        phy.check(a.shape == b.shape == (256,) and a.dtype == b.dtype, "case shape or dtype")
        result[key] = int((a != b).sum())
    return result


def main():
    start = time.monotonic()
    phy.check(phy.file_sha(extra.SUMMARY) == PHY, "stage85 evidence changed")
    source = json.loads(extra.SUMMARY.read_bytes())
    phy.check(source["complete"] and source["backend"] == "numpy_reference"
              and source["runner_sha256"] == phy.file_sha(Path(extra.__file__)), "source backend")
    image_hash, token_hash, images, tokens = phy.inputs()
    phy.check(source["images_sha256"] == image_hash and source["tokens_sha256"] == token_hash, "inputs")
    phy.check(len(source["rows"]) == 320 and {(v["image_index"],v["snr_db"],v["trial"]) for v in source["rows"]}
              == {(i, db, t) for i in range(40) for db in (6,8) for t in (1,2,3,4)}, "grid")
    link = phy.Link()
    tf = link.tf
    phy.check(not tf.config.list_physical_devices("GPU"), "CPU only")
    controls = phy.historical(link)
    phy.check(controls == source["controls"], "control receipts")
    binary = Path(sys.modules["tensorflow.python._pywrap_tensorflow_internal"].__file__)
    runtime = digest(binary)
    rows = []
    for row in source["rows"]:
        i, db = row["image_index"], row["snr_db"]
        trial = row["trial"]
        stem = f"im{i:02d}_db{db}_t{trial}"
        archive = extra.DEST / (stem + ".npz")
        phy.check(row["stem"] == stem and row["image_sha256"] == images[i]["image_sha256"]
                  and phy.file_sha(archive) == row["phy_sha256"], "changed frame " + stem)
        with np.load(archive, allow_pickle=False) as f:
            values = {k: f[k] for k in f}
        phy.check(np.array_equal(values["transmitted"], tokens[i]), "source IDs")
        actual = link.receive(tokens[i], i, db, noise_base=84_000_000_000+trial*100_001_000)
        diff = compare(values, actual)
        rows.append(dict(stem=stem, phy_sha256=row["phy_sha256"], mismatches=diff,
                         rx_sha256=phy.sha(actual["received"].tobytes()),
                         crc_bits=phy.bitmap(actual["crc_token_mask"]), oracle_bits=phy.bitmap(actual["oracle_token_mask"]),
                         before_bits=phy.bitmap(actual["transmitted"] != actual["received"])))
        if len(rows) % 10 == 0:
            print("Compared", len(rows), "of 320", round(time.monotonic()-start,2), "seconds", flush=True)
    counts = {k: sum(row["mismatches"][k] for row in rows) for k in KEYS}
    passed = not any(counts.values())
    phy.check(phy.file_sha(extra.SUMMARY) == PHY, "input summary changed")
    report = dict(stage=85, comparison="numpy_reference vs sionna", complete=True, all_checks_passed=passed,
                  versions=phy.VERSIONS, cpu_only=True, threads=1, source_phy_sha256=PHY, controls=controls,
                  replay_sha256=phy.file_sha(Path(__file__)), tf_internal_sha256=runtime,
                  frames=len(rows), positions_per_array=256*len(rows), mismatches=counts, rows=rows)
    pin = phy.publish(phy.RUN/"stage85_sionna_check.json", report)
    print("Stage85 Sionna comparison", pin, counts, "elapsed", round(time.monotonic()-start,2), flush=True)
    phy.check(passed, "Sionna mismatch recorded in a separate receipt")


if __name__ == "__main__":
    main()
