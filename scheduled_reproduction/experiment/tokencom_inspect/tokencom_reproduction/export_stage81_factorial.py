"""Publish boolean comparisons and stored scores from the frozen stage-62 archive.

Run with Python and NumPy on the archive host. No model, unpickling or new
inference. The sole output is a write-once public JSON file. Re-running checks
the entire source archive and requires an existing export to match bytewise.
"""
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import isfinite
from pathlib import Path

import numpy as np


RUN = Path(__file__).resolve().parent / "runs"
OUTPUT = RUN / "stage81_factorial_rows.json"
PLAN_SHA = "a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e"
AUDIT_SHA = "c43928646826dad4a0a564dbdb6ac633272cf0607a6fc820d94d3273b12781ed"
SNR = (6, 6.5, 7, 7.5, 8, 9)
SEED = 20261124
COUNTS = {str(float(s)): 50 for s in SNR}
CASES = {f"snr{j}_image{i:02d}_trial{t}": (j, SNR[j], i, t)
         for j, i, t in product(range(6), range(10), range(5))}
PATHS = ("direct", "receiver_crc_with_cmi", "receiver_crc_without_cmi",
         "oracle_with_cmi", "oracle_without_cmi")
SCORES = ("psnr_raw", "lpips_normalized", "clip_clipped")
DIFFS = {"crc_cmi": (1, 2), "oracle_cmi": (3, 4), "mask_with": (1, 3), "mask_without": (2, 4)}
PLAN61 = "stage61_matched_padded_recovery_plan.json"
LOCK62 = "stage62_matched_recovery_lock.json"
PROGRESS = "stage62_matched_recovery_progress.json"
DEMO = "stage26_official_demo_tokens.npz"
METRIC = "stage47_metrics_lock.json"
ENV = "stage46_environment.json"
FROZEN = "stage44_frozen_protocol.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read(name, expected):
    raw = (RUN/name).read_bytes()
    check(digest(raw) == expected, "Archive digest mismatch")
    return raw


def loads(raw):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "Duplicate JSON key")
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def arrays(raw):
    # Hashing and decoding use the same bytes.
    return np.load(BytesIO(raw), allow_pickle=False)


def flags(values):
    check(values.shape == (256,) and values.dtype == np.bool_, "Expected 256 Boolean flags")
    return np.packbits(values, bitorder="big").tobytes().hex()


def valid_ids(values):
    check(values.shape == (256,) and values.dtype.kind in "iu"
          and values.min() >= 0 and values.max() < 1024, "Invalid archived token vector")
    return values


def inventory():
    plan = loads(read("stage81_plan.json", PLAN_SHA))
    pins = plan["source_sha256"]
    check(plan["stage"] == 81 and plan["seeds"][0] == SEED and
          set(pins) == {PLAN61, LOCK62, PROGRESS, DEMO, METRIC, ENV, FROZEN}, "Study identity")
    source = {name: read(name, pin) for name, pin in pins.items()}
    p, lock, progress = (loads(source[k]) for k in (PLAN61, LOCK62, PROGRESS))
    check(p["generation_seed"] == SEED and tuple(p["snr_db"]) == SNR and
          p["class_modes"] == {"without_cmi": 0, "with_cmi": 1} and
          (p["images"], p["trials"], p["expected_frames"]) == (10, 5, 300)
          and p["generation_parameters"] == plan["generation_parameters"], "Frozen generation parameters")
    check(lock["plan_sha256"] == lock["preregistered_plan_sha256"] == pins[PLAN61]
          and lock["author_environment_sha256"] == pins[ENV]
          and lock["metric_lock_sha256"] == pins[METRIC] == p["input_sha256"]["runs/"+METRIC]
          and p["input_sha256"]["runs/"+DEMO] == pins[DEMO]
          and loads(source[METRIC])["protocol_sha256"] == pins[FROZEN], "Lock chain")
    audit = loads(read("stage62_matched_recovery_audit.json", AUDIT_SHA))
    for obj in (progress, audit):
        check(obj["complete"] is True and obj["expected_cases"] == obj["completed_cases"] == 300
              and obj["counts_by_snr"] == COUNTS and obj["lock_sha256"] == pins[LOCK62]
              and obj["plan_sha256"] == pins[PLAN61], "Incomplete recovery archive")
    check(audit["all_checks_passed"] is True and audit["input_audit_sha256"] ==
          lock["input_audit_sha256"] == lock["phy_audit_sha256"]
          and audit["audit_script_sha256"] == lock["auditor_sha256"], "Stage 62 audit identity")
    check(set(progress["case_sha256"]) == {x+".json" for x in CASES}
          and audit.get("case_sha256", progress["case_sha256"]) == progress["case_sha256"], "Receipt set")
    phy = loads(read("stage61_matched_padded_input_audit.json", lock["input_audit_sha256"]))
    phy_lock = loads(read("stage61_matched_padded_input_lock.json", phy["lock_sha256"]))
    arq = loads(read("stage61_packet_arq_audit.json", p["source_arq_audit_sha256"]))
    check(phy["complete"] is True and phy["all_checks_passed"] is True and phy["counts_by_snr"] == COUNTS
          and phy["expected_inputs"] == phy["completed_inputs"] == 300
          and set(phy["case_sha256"]) == {x+".npz" for x in CASES}
          and all(phy[k] == v for k, v in phy_lock.items())
          and phy["plan_sha256"] == pins[PLAN61] and phy["source_arq_audit_sha256"] == p["source_arq_audit_sha256"],
          "Stage 61 input archive")
    check(arq["all_checks_passed"] is True and arq["complete"] is True and arq["counts_by_snr"] == COUNTS
          and arq["plan_sha256"] == p["source_arq_plan_sha256"]
          and set(arq["case_sha256"]) == set(progress["case_sha256"]), "Stage 61 packet receipts")
    mapping = loads(read("stage59_randomized_packetization_plan.json", p["source_randomization_plan_sha256"]))
    perms = []
    for item in mapping["permutations"]:
        perm = np.asarray(item["permutation"], dtype="<i8")
        check(np.array_equal(np.sort(perm), np.arange(256)) and
              digest(perm.tobytes()) == item["int64_little_endian_sha256"], "Packet permutation")
        perms.append(perm)
    check(len(perms) == 10, "Unexpected image count")
    with arrays(source[DEMO]) as demo:
        tx = demo["tokens"]
        meta = loads(demo["metadata"].item())["rows"]
    check(tx.shape == (10, 256) and len(meta) == 10, "Transmitter inventory")
    public = dict(stage81_plan_sha256=PLAN_SHA, stage62_progress_sha256=pins[PROGRESS],
                  stage62_lock_sha256=pins[LOCK62], stage62_audit_sha256=AUDIT_SHA,
                  stage61_plan_sha256=pins[PLAN61], stage61_inputs_sha256=lock["input_audit_sha256"],
                  stage61_packet_audit_sha256=p["source_arq_audit_sha256"],
                  permutation_plan_sha256=p["source_randomization_plan_sha256"])
    return public, progress, phy, arq, perms, tx, meta, p["paths"]


def export_case(stem, coords, refs):
    public, progress, phy, arq, perms, tx_all, meta, order = refs
    j, snr, i, t = coords
    rec_hash = progress["case_sha256"][stem+".json"]
    phy_hash = phy["case_sha256"][stem+".npz"]
    trace_hash = arq["case_sha256"][stem+".json"]
    r = loads(read("stage62_matched_recovery/"+stem+".json", rec_hash))
    q = loads(read("stage61_packet_arq/"+stem+".json", trace_hash))
    for entry in (r, q):
        check(tuple(entry[k] for k in ("snr_index", "snr_db", "image_index", "trial")) == coords
              and entry["source_sha256"] == meta[i]["image_sha256"], "Receipt coordinate "+stem)
    check(r["source_phy_sha256"] == phy_hash and r["lock_sha256"] == progress["lock_sha256"]
          and q["plan_sha256"] == arq["plan_sha256"] and q["lock_sha256"] == arq["lock_sha256"],
          "Receipt provenance "+stem)
    with arrays(read("stage61_matched_padded_inputs/"+stem+".npz", phy_hash)) as src:
        check((src["snr_db"].item(), src["image_index"].item(), src["trial"].item()) == (snr, i, t)
              and src["source_image_sha256"].item() == r["source_sha256"]
              and src["source_arq_case_sha256"].item() == trace_hash
              and src["source_trace_arrays_sha256"].item() == q["trace_arrays_sha256"]
              and src["plan_sha256"].item() == public["stage61_plan_sha256"]
              and src["lock_sha256"].item() == phy["lock_sha256"], "Reception provenance "+stem)
        tx, rx = valid_ids(src["transmitted"]), valid_ids(src["received"])
        oracle, crc = src["oracle_token_mask"], src["crc_token_mask"]
    check(np.array_equal(tx, tx_all[i]) and r["masked_tokens"] ==
          {"oracle": int(oracle.sum()), "receiver_crc": int(crc.sum())}, "Input consistency "+stem)
    # Reconstruct both whole-packet masks from the first attempt, before retransmissions.
    perm = perms[i]
    tx_packets, rx_packets = (v[perm].reshape(4, 64).T for v in (tx, rx))
    with arrays(read("stage61_packet_arq/"+stem+".npz", q["trace_arrays_sha256"])) as trace:
        check(np.array_equal(tx_packets, trace["transmitted_packets"])
              and np.array_equal(rx_packets, trace["trace_received"][0])
              and np.array_equal(rx, trace["final_single_pass_padded"]), "First attempt packets "+stem)
        failed_crc = ~trace["trace_crc_valid"][0].astype(bool)
    wrong = np.any(tx_packets != rx_packets, axis=1)
    check(np.array_equal(oracle[perm], np.tile(wrong, 4)) and
          np.array_equal(crc[perm], np.tile(failed_crc, 4)), "Invalid packet masks "+stem)
    check([item["path"] for item in r["rows"]] == order, "Metric row order "+stem)
    stored = {item["path"]: item for item in r["rows"]}
    with arrays(read("stage62_matched_recovery/"+stem+".npz", r["latent_sha256"])) as z:
        check(set(z.files) == set(order), "Archive endpoints "+stem)
        ids = {name: valid_ids(z[name]) for name in PATHS}
    check(np.array_equal(ids["direct"], rx), "Direct reception "+stem)
    paths = {}
    for name, final in ids.items():
        mask = crc if name.startswith("receiver_crc") else oracle
        check(np.array_equal(final[~mask], rx[~mask]), "Unmasked position changed "+stem)
        errors = final != tx
        row = stored[name]
        check(row["correct_tokens"] == 256-int(errors.sum()) and row["whole_image_ter"] == errors.mean()
              and all(type(row[k]) in (float, int) and isfinite(row[k]) for k in SCORES), "Stored metrics "+stem)
        paths[name] = {"after_bits": flags(errors), **{k: row[k] for k in SCORES}}
    diffs = {key: flags(ids[PATHS[a]] != ids[PATHS[b]]) for key, (a, b) in DIFFS.items()}
    return dict(snr_db=snr, image_index=i, trial=t, stem=stem, mask_crc=flags(crc),
                mask_oracle=flags(oracle), paths=paths, diffs=diffs)


def export():
    refs = inventory()
    rows = [export_case(stem, coords, refs) for stem, coords in CASES.items()]
    outside = sum(bin(int(r["paths"]["direct"]["after_bits"], 16) & ~int(r["mask_crc"], 16)).count("1")
                  for r in rows)
    check(outside == refs[2]["crc_mask_unmasked_wrong_tokens"], "Unmasked CRC error count")
    result = dict(stage=81, seed=SEED, snr_db=list(SNR), rows=rows, provenance=refs[0],
                  source="Stage 62 single-seed archive. First padded transmission only. No new inference.",
                  encoding="Each hex string is 256 flags in original image order, MSB first. after_bits marks ID errors. "
                           "diffs marks actual ID differences, including changes between two wrong IDs.",
                  mask_definition="Oracle marks all four positions of a packet when any received ID differs from truth. "
                                  "CRC marks all four positions on receiver checksum failure. Both are packet-level.",
                  crc_unmasked_wrong_tokens=outside)
    raw = (json.dumps(result, separators=(",", ":"), ensure_ascii=True, allow_nan=False)+"\n").encode()
    if not OUTPUT.exists():
        with OUTPUT.open("xb") as dest:
            dest.write(raw)
    check(OUTPUT.read_bytes() == raw, "Existing export differs, refusing to overwrite")
    print(json.dumps(dict(rows=len(rows), methods=len(PATHS), crc_unmasked_errors=outside,
                          sha256=digest(raw), bytes=len(raw))))


if __name__ == "__main__":
    export()
