"""Stage 85. Four extra single-pass padded receptions per existing image and SNR."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import cache_stage84_phy as base
from reference_stage84_phy import Reference

ROOT, RUN = base.ROOT, base.RUN
DEST = RUN / "stage85_phy"
LOCK = RUN / "stage85_phy_lock.json"
SUMMARY = RUN / "stage85_phy.json"
OLD = "dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8"
CHECK84 = "89155f83c1f4b5153e9fde3f42404d6b963379593558b6aeb363f8325b6fce1e"
TRIALS = [1,2,3,4]
STRIDE = 100_001_000


def noise_base(trial):
    base.check(type(trial) is int and trial in TRIALS, "new trial ID")
    return base.NOISE_BASE + STRIDE * trial


def name(i, db, t):
    return f"im{i:02d}_db{db}_t{t}"


def prepare():
    old = json.loads(base.SUMMARY.read_bytes())
    base.check(base.file_sha(base.SUMMARY) == OLD and base.file_sha(RUN/"stage84_sionna_check.json") == CHECK84,
               "reference evidence changed")
    base.check(base.file_sha(ROOT/"cache_stage84_phy.py") == old["runner_sha256"]
               and np.__version__ == old["versions"]["numpy"], "reference engine")
    for fn, h in old["source_sha256"].items():
        base.check(base.file_sha(ROOT/fn) == h, fn)
    images_sha, tokens_sha, images, tokens = base.inputs()
    base.check(images_sha == old["images_sha256"] and tokens_sha == old["tokens_sha256"], "input identity")
    protocol = base.protocol()
    base.check(protocol == old["protocol"], "original protocol drift")
    protocol.update(trials=TRIALS, noise_trial_stride=STRIDE,
                    packet_seed="noise_base + 100001000*trial + 10**6*image + 10**4*snr_index + 100*packet + 1")
    seeds = {base.NOISE_BASE + STRIDE*t + 1_000_000*i + 10_000*si + 100*p + 1
             for t in [0]+TRIALS for i in range(40) for si in base.SNR_INDEX.values() for p in range(64)}
    base.check(len(seeds) == 25600 and seeds.isdisjoint(range(base.PERM_BASE,base.PERM_BASE+40)), "noise collision")
    link = Reference()
    controls = base.historical(link)
    base.check(controls == old["controls"], "historical controls")
    identity = dict(stage=85, images_sha256=images_sha, tokens_sha256=tokens_sha, protocol=protocol,
                    backend=old["backend"], versions=old["versions"],
                    source_sha256=dict(old["source_sha256"], **{"cache_stage84_phy.py":old["runner_sha256"]}),
                    runner_sha256=base.file_sha(Path(__file__)), stage61_audit_sha256=base.OLD_AUDIT,
                    stage84_phy_sha256=OLD, stage84_sionna_sha256=CHECK84, controls=controls)
    return identity, link, images, tokens


def run():
    start = time.monotonic()
    identity, link, images, tokens = prepare()
    lock = base.publish(LOCK, identity)
    DEST.mkdir(exist_ok=True)
    rows = []
    for trial in TRIALS:
        for i, image in enumerate(images):
            for db in base.SNR_INDEX:
                stem = name(i, db, trial)
                values = link.receive(tokens[i], i, db, noise_base=noise_base(trial))
                receipt = base.pack(DEST / (stem+".npz"), values)
                row = base.summarize(image,db,values,receipt)
                row.update(stem=stem,trial=trial)
                rows.append(row)
        print("New receptions", len(rows), round(time.monotonic()-start, 2), "seconds", flush=True)
    base.check({p.stem for p in DEST.glob("*.npz")} == {r["stem"] for r in rows} and len(rows)==320, "new grid")
    base.check(identity["images_sha256"] == base.file_sha(base.IMAGES)
               and identity["tokens_sha256"] == base.file_sha(base.TOKENS)
               and base.file_sha(LOCK) == lock, "input changed")
    totals = dict(frames=len(rows), packets=64*len(rows), symbols=1664*len(rows), transmitted_ids=256*len(rows))
    doc = dict(**identity, phy_lock_sha256=lock, rows=rows, complete=True, all_checks_passed=True, totals=totals)
    print("Verified", totals, "summary", base.publish(SUMMARY,doc), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args()
    run()
