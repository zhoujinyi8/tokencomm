"""Export the no-class packet-mask diagnostic after completing both local audits.

Only equality maps, counts, cryptographic digests and scores are published. This is
the sole public-export step that needs the local token arrays and score receipts.
The separate verify_stage82_public.py uses only the resulting public evidence.
"""
import argparse
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import verify_stage82_public as public
from verify_multiseed import check, NAMES, SEEDS, validate

RUN = Path(__file__).resolve().parent / "runs"


def bitmap(array):
    check(array.dtype == np.bool_ and array.shape == (256,), "bitmap shape")
    return np.packbits(array, bitorder="big").tobytes().hex()


def raw_ids(array):
    check(array.dtype.kind in "iu" and array.shape == (256,)
          and array.min() >= 0 and array.max() < 1024, "token array")
    return array.astype("<i4", copy=False)


def archive(path, digest):
    data = path.read_bytes()
    check(public.sha(data) == digest, "array digest")
    return np.load(BytesIO(data), allow_pickle=False)


def local_case(folder, stage, case, docs, pins):
    name = case["key"]
    prefix = f"stage{stage}_"
    target = folder / (prefix+"cases") / (name+".json")
    row, receipt = public.read(target, docs[prefix+"token_audit"]["case_sha256"][name])
    score, _ = public.read(folder / (prefix+"scores") / target.name,
                           docs[prefix+"score_summary"]["case_sha256"][target.name])
    check(all(row[k] == v for k, v in case.items()) and all(score[k] == case[k] for k in public.COORD)
          and score["generation_receipt_sha256"] == receipt
          and score["plan_sha256"] == row["plan_sha256"] == pins[prefix+"plan"], "receipt identity")
    check(row["origin"] == score["origin"] == "fresh" and score["class_mode"] == score["dummy_label"] == 0
          and score["path"] == docs[prefix+"plan"]["path"]
          and score["score_lock_sha256"] == pins[prefix+"score_lock"], "wrong scoring path")
    with archive(target.with_suffix(".npz"), row["array_sha256"]) as a:
        check(a.files == ["ids"] and a["ids"].dtype == np.dtype("<i4"), "ID encoding")
        ids = raw_ids(a["ids"])
    check(public.sha(ids.tobytes()) == row["ids_sha256"] == score["ids_sha256"]
          == score["generated"]["ids_sha256"], "ID digest")
    return ids, row, score


def frame(folder, c):
    p = folder / "stage61_matched_padded_inputs" / (c["stem"]+".npz")
    with archive(p, c["phy_sha256"]) as a:
        check(all(a[k].item() == c[k] for k in ("snr_db", "trial", "image_index"))
              and a["source_image_sha256"].item() == c["image_sha256"], "reception identity")
        tx, rx = raw_ids(a["transmitted"]), raw_ids(a["received"])
        cm, om = a["crc_token_mask"], a["oracle_token_mask"]
        check(all(m.dtype == np.bool_ and m.shape == (256,) for m in (cm, om)), "masks")
        return tx, rx, cm, om


def extract(folder, docs, pins):
    crc = docs["stage81_public_rows"]
    validate(crc, 81)
    by_key = {r["key"]: r for r in crc["rows"]}
    signals, rows, groups, inputs = {}, [], {}, {}
    for case in docs["stage82_plan"]["cases"]:
        key, stem = case["key"], case["stem"]
        if stem not in inputs:
            inputs[stem] = frame(folder, case)
        tx, rx, cm, om = inputs[stem]
        x, a, prev = local_case(folder, 81, case, docs, pins)
        y, b, score = local_case(folder, 82, case, docs, pins)
        check(np.array_equal(x[~cm], rx[~cm]) and np.array_equal(y[~om], rx[~om]), "unmasked ID")
        check(public.sha(rx.tobytes()) == prev["direct"]["ids_sha256"] == score["direct"]["ids_sha256"],
              "direct ID hash")
        frame_crc = crc["signals"][stem]
        row_crc = by_key[key]
        check(frame_crc["before"] == bitmap(rx != tx) and frame_crc["mask"] == bitmap(cm)
              and row_crc["after_bits"] == bitmap(x != tx)
              and all(row_crc[k] == a[k] for k in public.ROW_KEYS), "CRC inputs or outputs changed")
        info = dict(before=bitmap(rx != tx), mask=bitmap(om),
                    direct_hashes={k: score["direct"][k] for k in (*public.HASHES, "stage80_cache_sha256")})
        check(signals.setdefault(stem, info) == info, "inconsistent direct controls")
        groups.setdefault(stem, {})[case["seed"]] = (x, y)
        result = {k: b[k] for k in public.ROW_KEYS}
        for kind in ("direct", "generated"):
            check(all(row_crc[kind][m] == prev[kind][m] for m in NAMES[1:]), "CRC score drift")
            result[kind] = {m: score[kind][m] for m in NAMES[1:]}
        result.update(after_bits=bitmap(y != tx), changed_vs_crc_bits=bitmap(x != y),
                      changed_crc_vs_rx_bits=bitmap(x != rx), changed_oracle_vs_rx_bits=bitmap(y != rx),
                      crc_hashes={k: prev["generated"][k] for k in public.HASHES},
                      oracle_hashes={k: score["generated"][k] for k in public.HASHES})
        rows.append(result)
    for stem, bank in groups.items():
        check(sorted(bank) == SEEDS, "missing seed")
        for j in (0, 1):
            deltas = {f"{a}_vs_{b}": bitmap(bank[a][j] != bank[b][j]) for a, b in combinations(SEEDS, 2)}
            if j == 0:
                check(deltas == crc["signals"][stem]["changed"], "CRC seed transitions")
            else:
                signals[stem]["changed"] = deltas
    return dict(stage=82, path=public.ORACLE, class_mode=0, plan_sha256=pins["stage82_plan"],
                input_sha256=pins, seeds=SEEDS, trials=public.TRIALS, rows=rows, signals=signals,
                source="No class in either arm. Stage82 uses an unavailable sender-reference mask of entire "
                       "four-token packets. Paired receiver CRC controls come from stage81. MSB-first 256-bit "
                       "maps mark masks, errors or ID changes. Score metadata retains SHA-256 digests only.")


def export(folder=RUN):
    folder = Path(folder)
    docs, pins = public.evidence(folder)
    doc = extract(folder, docs, pins)
    public.analyze(doc, docs, pins)
    payload = (json.dumps(doc, allow_nan=False, separators=(",", ":"))+"\n").encode()
    path = folder / "stage82_public_rows.json"
    if path.exists():
        check(path.read_bytes() == payload, "existing public export differs")
    else:
        with path.open("xb") as target:
            target.write(payload)
    print("Exported 300 paired no-class rows from 100 receptions", public.sha(payload))
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=RUN)
    export(cli.parse_args().runs)
