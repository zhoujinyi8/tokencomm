"""Recount public stage84 packet outcomes, masks and fixed symbol budgets.

This NumPy-only audit operates on position maps and signed-off digests. The
Sionna receipt comes from a separate local replay on the original ID vectors.
Running this public audit does not re-run Sionna or decode any image.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "evidence" if (HERE / "evidence").is_dir() else HERE.parents[2] / "evidence"
SOURCE = "fcf5193ef5bc81c6477d79bcfdc5bce7d5469846bc66b8a3a733ba1d70a8e01a"
LOCK = "4013fd03f0460f191776b3805561a457cb4fa541960eb8aa6b31e76dfa52173c"
PANEL = "dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8"
SIONNA = "89155f83c1f4b5153e9fde3f42404d6b963379593558b6aeb363f8325b6fce1e"
REPLAY = "65a9314109a8eb6707b2636076fd7d57d55a1e48ea433c195f8293855a0437cd"
TF_MODULE = "9c6972819b0fab64fbb7526292e9420b13cc9b6a9b82a61f08015992f4aa429d"
PERMUTATIONS = 84_100_000_000
NOISE = 84_000_000_000
SNR_INDEX = {6: 0, 8: 4}
KEYS = ("transmitted", "received", "crc_token_mask", "oracle_token_mask")
TOTALS = {"frames": 80, "packets": 5120, "symbols": 133120, "transmitted_ids": 20480}
CONTROL = {
    6: ("2daf97a3f28927c06b73d640789d5f174714367986917c66c0d01360f9d9d07b", 33),
    8: ("c15e479dd20d61d683ce64ba9584a9ff24e615b8237a3d35daadb2188ceb7e6b", 6),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, expected):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == expected, "file digest " + path.name)
    return json.loads(data)


def valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s) is not None


def bits(s):
    check(valid_hash(s), "256-bit map")
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), dtype=np.uint8), bitorder="big").astype(bool)


def verify_budget(p):
    check(p["images"] == 40 and p["snr_db"] == list(SNR_INDEX) and p["trials"] == [0]
          and p["snr_indices"] == [0, 4] and p["single_pass"] is True, "transmission grid")
    check(p["packets"] == 64 and p["tokens_per_packet"] == 4 and p["payload_bits"] == 40
          and p["crc"] == "CRC11" and p["convolution"] == ["101", "111"] and p["termination"] is False
          and p["modulation"] == "16-QAM" and p["demapping"] == "APP", "coding settings")
    check(p["perm_base"] == PERMUTATIONS and p["noise_base"] == NOISE, "seed families")
    check(all(p[k] is False for k in ("label_airtime_included", "feedback_included", "header_included")),
          "unmodelled airtime")
    coded = (p["payload_bits"] + 11) * 2
    padding = -coded % 4
    symbols = (coded + padding) // 4
    check(coded == p["coded_bits"] and padding == p["padding_bits"]
          and symbols == p["channel_symbols_per_packet"]
          and symbols * 64 == p["forward_symbols_per_frame"] == 1664, "padded symbol budget")
    seeds = {NOISE + 1_000_000 * i + 10_000 * si + 100 * packet + 1
             for i in range(40) for si in SNR_INDEX.values() for packet in range(64)}
    check(len(seeds) == TOTALS["packets"] and max(seeds) < PERMUTATIONS, "noise seed collision")
    return len(seeds)


def check_row(row, image):
    i, db = row["image_index"], row["snr_db"]
    check(type(i) is int and 0 <= i < 40 and type(db) is int and db in SNR_INDEX, "coordinate")
    check(row["stem"] == f"im{i:02d}_db{db}" and row["trial"] == 0 and row["symbols"] == 1664,
          "stem, trial or symbols")
    check(i == image["image_index"] and row["image_sha256"] == image["image_sha256"]
          and row["tx_sha256"] == image["ids_sha256"], "unmatched image or source IDs")
    check(all(valid_hash(row[k]) for k in ("phy_sha256", "tx_sha256", "rx_sha256", "image_sha256")),
          "frame digest")
    order = np.random.Generator(np.random.PCG64(PERMUTATIONS + i)).permutation(256)
    check(sha256(order.astype("<i8").tobytes()).hexdigest() == row["perm_sha256"], "permutation")
    # Row j of these masks is a token slot. Column k is the entire kth packet.
    err, crc, oracle = (bits(row[k])[order].reshape(4, 64) for k in ("before_bits", "crc_bits", "oracle_bits"))
    damaged = err.any(axis=0)
    flagged = crc[0]
    check((oracle == damaged).all(), "oracle differs from actual packet errors")
    check((crc == flagged).all(), "CRC flag must cover the entire packet")
    check((row["tx_sha256"] != row["rx_sha256"]) == bool(err.any()), "exact-ID consistency")
    counts = dict(before=int(err.sum()), crc_masked=int(crc.sum()), oracle_masked=int(oracle.sum()),
                  crc_missed=int((err & ~crc).sum()))
    check(all(type(row[k]) is int and row[k] == v for k, v in counts.items()), "position counts")
    return dict(**counts, frames=1, positions=256, packets=64, symbols=1664, payload_bits=2560,
                crc_bits=704, encoded_bits=6528, padding_bits=128, wire_bits=6656,
                crc_intact_positions=int((crc & ~err).sum()), flagged_damaged=int((flagged & damaged).sum()),
                flagged_clean=int((flagged & ~damaged).sum()), passed_damaged=int((~flagged & damaged).sum()),
                passed_clean=int((~flagged & ~damaged).sum()))


def verify_grid(rows, images):
    check(len(images) == 40 and len(rows) == 80 and
          {(r["image_index"], r["snr_db"]) for r in rows} == {(i, s) for i in range(40) for s in SNR_INDEX},
          "80 unique receptions")
    check(len({x["phy_sha256"] for x in rows}) == 80, "repeated archive")
    totals = {db: Counter() for db in SNR_INDEX}
    for r in rows:
        totals[r["snr_db"]].update(check_row(r, images[r["image_index"]]))
    for c in totals.values():
        check(c["frames"] == 40 and c["symbols"] == 66560 and c["positions"] == 10240
              and c["packets"] == sum(c[k] for k in ("flagged_damaged", "flagged_clean", "passed_damaged", "passed_clean"))
              and c["encoded_bits"] + c["padding_bits"] == c["wire_bits"] == 4*c["symbols"], "SNR totals")
    return {str(db): dict(c) for db, c in totals.items()}


def check_replay(d, panel):
    check(d["stage"] == 84 and d["complete"] and d["all_checks_passed"]
          and d["versions"] == dict(numpy="1.26.4", tensorflow="2.15.1", sionna="0.19.2")
          and d["threads"] == 1 and d["cpu_only"] is True, "cross-check environment")
    check(d["source_phy_sha256"] == PANEL and d["frames"] == len(d["rows"]) == 80
          and d["positions_per_array"] == 20480 and d["controls"] == panel["controls"]
          and d["replay_sha256"] == REPLAY and d["tf_internal_sha256"] == TF_MODULE, "Sionna provenance")
    zero = dict.fromkeys(KEYS, 0)
    check(d["mismatches"] == zero, "backend disagreements")
    rows = {r["stem"]: r for r in panel["rows"]}
    check(len(d["rows"]) == len(rows) and {s["stem"] for s in d["rows"]} == set(rows), "Sionna grid")
    for r in d["rows"]:
        original = rows[r["stem"]]
        check(r["mismatches"] == zero and all(r[k] == original[k] for k in
              ("phy_sha256", "rx_sha256", "crc_bits", "oracle_bits", "before_bits")), "Sionna row " + r["stem"])
    return True


def verify(folder=DEFAULT, require_sionna=False):
    folder = Path(folder)
    sources = read(folder/"stage84_images.json", SOURCE)
    panel = read(folder/"stage84_phy.json", PANEL)
    lock = {k: v for k, v in panel.items() if k not in ("phy_lock_sha256", "rows", "complete",
                                                        "all_checks_passed", "totals")}
    payload = (json.dumps(lock, indent=2, allow_nan=False) + "\n").encode()
    check(sha256(payload).hexdigest() == panel["phy_lock_sha256"] == LOCK, "transmission lock")
    check(panel["stage"] == 84 and panel["backend"] == "numpy_reference" and panel["complete"]
          and panel["all_checks_passed"] and panel["totals"] == TOTALS, "incomplete or altered grid")
    check(panel["images_sha256"] == SOURCE and panel["tokens_sha256"] == sources["tokens_sha256"], "input pins")
    check(len(panel["controls"]) == 2 and {c["snr_db"] for c in panel["controls"]} == set(SNR_INDEX), "controls")
    for c in panel["controls"]:
        check((c["stage61_phy_sha256"], c["before"]) == CONTROL[c["snr_db"]]
              and all(c[k] == 256 for k in ("noiseless_id_matches", "replay_id_matches", "crc_matches", "oracle_matches")),
              "archived checks")
    seeds = verify_budget(panel["protocol"])
    by_snr = verify_grid(panel["rows"], sources["rows"])
    path = folder/"stage84_sionna_check.json"
    validated = False
    if require_sionna or path.exists():
        validated = check_replay(read(path, SIONNA), panel)
    return dict(stage=84, source_phy_sha256=PANEL, frames=80, per_packet_seeds=seeds,
                symbols=133120, by_snr=by_snr, sionna_receipt_verified=validated)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    cli.add_argument("--require-sionna", action="store_true")
    args = cli.parse_args()
    result = verify(args.evidence, args.require_sionna)
    print("Verified stage84 PHY: 80 frames, 5120 packets, 133120 forward symbols")
    if result["sionna_receipt_verified"]:
        print("Verified Sionna replay receipt for 20480 IDs and both packet masks")
    print(json.dumps(result, indent=2))
