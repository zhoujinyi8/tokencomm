"""Verify stage 85 physical evidence from public JSON only.

Reuse stage 84's source-order map audit and verify all five receptions use
disjoint channel seeds. Returned by_snr values cover ONLY the four new trials.
The optional Sionna check compares independent local replay receipts.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import verify_stage84_phy as base

check = base.check
DEFAULT = base.DEFAULT
TRIALS = (1, 2, 3, 4)
STRIDE = 100_001_000
PANEL = "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"
LOCK = "64e236163b911fa4fe311195b4ed3517a35a42161fa43742c9433f9d83718491"
RUNNER = "9a56e5e2e87e298b2da3820a342b94641d1cdea6953997269d711f389cd992b0"
REPLAY = "5d226b86feeb9dedbd71df07a0be99795f91f85850e941aff0b57e1ee0e17afa"
SIONNA = "550bff547f48e1cdd117e25c02b83e79124d0d61e662e697a1ebe9e4e557fd9a"
TOTALS = {"frames": 320, "packets": 20480, "symbols": 532480, "transmitted_ids": 81920}


def check_seeds(stride):
    seeds = {base.NOISE + stride*t + 1_000_000*i + 10_000*si + 100*p + 1
             for t in (0, *TRIALS) for i in range(40) for si in base.SNR_INDEX.values() for p in range(64)}
    check(len(seeds) == 25600, "repeated packet noise")
    check(seeds.isdisjoint(range(base.PERMUTATIONS, base.PERMUTATIONS+40)), "noise and permutation collision")
    check(type(stride) is int and stride == STRIDE, "unplanned trial stride")
    return len(seeds)


def verify_budget(protocol, prior):
    count = check_seeds(protocol["noise_trial_stride"])
    expected = dict(prior, trials=list(TRIALS), noise_trial_stride=STRIDE,
                    packet_seed="noise_base + 100001000*trial + 10**6*image + 10**4*snr_index + 100*packet + 1")
    check(protocol == expected, "changed packet layout or trial protocol")
    check(base.verify_budget(prior) + TOTALS["packets"] == count, "packet budget")
    return count


def check_row(row, source):
    i, s, t = (row[k] for k in ("image_index", "snr_db", "trial"))
    check(type(t) is int and t in TRIALS, "new trial required")
    check(row["stem"] == f"im{i:02d}_db{s}_t{t}", "new frame identity")
    # The only row fields specific to the new draw are the stem and trial.
    # Reuse the old packet constraints with its original coordinate format.
    return base.check_row(dict(row, trial=0, stem=f"im{i:02d}_db{s}"), source)


def verify_grid(rows, prior, images):
    keys = {(i, s, t) for i in range(40) for s in base.SNR_INDEX for t in TRIALS}
    check(len(rows) == 320 and {(r["image_index"], r["snr_db"], r["trial"]) for r in rows} == keys,
          "320 unique receptions")
    check(len(prior) == 80 and all(x["trial"] == 0 for x in prior), "initial trial")
    check(len({x["phy_sha256"] for x in (*prior, *rows)}) == 400, "reused transmission archive")
    baseline = {(r["image_index"],r["snr_db"]):r for r in prior}
    sums = {s: Counter() for s in base.SNR_INDEX}
    for row in rows:
        i, s = row["image_index"], row["snr_db"]
        earlier = baseline[i, s]
        check(all(row[k] == earlier[k] for k in ("image_sha256", "tx_sha256", "perm_sha256", "symbols")),
              "transmitter, order or budget changed")
        sums[s].update(check_row(row, images[i]))
    for c in sums.values():
        check(c["frames"] == 160 and c["positions"] == 40960 and c["symbols"] == 266240
              and c["packets"] == 10240 and c["encoded_bits"] + c["padding_bits"] == c["wire_bits"] == 4*c["symbols"],
              "per-SNR packet accounting")
    return {str(s):dict(c) for s,c in sums.items()}


def check_replay(doc, panel):
    check(doc["stage"] == 85 and doc["complete"] and doc["all_checks_passed"] and doc["cpu_only"] is True
          and doc["threads"] == 1 and doc["versions"] == dict(numpy="1.26.4", tensorflow="2.15.1", sionna="0.19.2"),
          "Sionna runtime")
    check(doc["source_phy_sha256"] == PANEL and doc["controls"] == panel["controls"]
          and doc["replay_sha256"] == REPLAY and doc["tf_internal_sha256"] == base.TF_MODULE,
          "replay provenance")
    rows = {r["stem"]:r for r in panel["rows"]}
    check(doc["frames"] == len(doc["rows"]) == len(rows) == 320
          and doc["positions_per_array"] == 81920 and {r["stem"] for r in doc["rows"]} == set(rows),
          "replay coverage")
    zero = dict.fromkeys(base.KEYS, 0)
    check(doc["mismatches"] == zero, "replay disagreement")
    for row in doc["rows"]:
        stem = row["stem"]
        check(row["mismatches"] == zero and all(row[k] == rows[stem][k] for k in
              ("phy_sha256", "rx_sha256", "crc_bits", "oracle_bits", "before_bits")), "Sionna row " + stem)
    return True


def verify(folder=DEFAULT, require_sionna=True):
    folder = Path(folder)
    earlier = base.verify(folder, require_sionna)
    images = base.read(folder/"stage84_images.json", base.SOURCE)
    prior = base.read(folder/"stage84_phy.json", base.PANEL)
    panel = base.read(folder/"stage85_phy.json", PANEL)
    lock = {k:v for k,v in panel.items() if k not in ("phy_lock_sha256", "rows", "complete", "all_checks_passed", "totals")}
    payload = (json.dumps(lock, indent=2, allow_nan=False)+"\n").encode()
    check(sha256(payload).hexdigest() == panel["phy_lock_sha256"] == LOCK, "transmission lock")
    check(panel["stage"] == 85 and panel["complete"] and panel["all_checks_passed"]
          and panel["totals"] == TOTALS and panel["stage84_phy_sha256"] == base.PANEL
          and panel["stage84_sionna_sha256"] == base.SIONNA and panel["runner_sha256"] == RUNNER,
          "study provenance")
    check(all(panel[k] == prior[k] for k in ("images_sha256", "tokens_sha256", "backend", "versions",
                                             "stage61_audit_sha256", "controls")), "source or engine changed")
    check(panel["source_sha256"] == {**prior["source_sha256"], "cache_stage84_phy.py":prior["runner_sha256"]},
          "helper identity")
    count = verify_budget(panel["protocol"], prior["protocol"])
    summary = verify_grid(panel["rows"], prior["rows"], images["rows"])
    path = folder/"stage85_sionna_check.json"
    checked = False
    if require_sionna or path.exists():
        checked = check_replay(base.read(path, SIONNA), panel)
    return dict(stage=85, source_phy_sha256=PANEL, frames=320, per_packet_seeds=20480, symbols=532480,
                by_snr=summary, sionna_receipt_verified=checked, all_trial_seeds=count,
                all_trial_frames=earlier["frames"]+320, all_trial_symbols=earlier["symbols"]+532480)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    cli.add_argument("--require-sionna", action="store_true")
    args = cli.parse_args()
    result = verify(args.evidence, args.require_sionna)
    print("Verified stage85 PHY: 320 new frames, 20480 packets, 532480 forward symbols")
    if result["sionna_receipt_verified"]:
        print("Verified Sionna replay receipt for 81920 new IDs and both packet masks")
    print(json.dumps(result, indent=2))
