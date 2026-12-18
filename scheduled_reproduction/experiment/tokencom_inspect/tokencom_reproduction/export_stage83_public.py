"""Export stage83's class-supplied reference-mask arm and complete the 2 x 2 panel.

Local-only step. Read all four arms' raw arrays and receipts, then emit fixed-size
equality maps, score metadata and counts without raw IDs, images or local paths.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import export_stage82_public as old
import verify_stage82_public as prev
import verify_stage83_public as public
from verify_multiseed import check, NAMES, SEEDS

RUN = Path(__file__).resolve().parent / "runs"


def hashes(cache):
    return {k: cache[k] for k in (*prev.HASHES, "stage79_cache_sha256") if k in cache}


def supplied(folder, stage, case, docs, pins):
    check(stage in (80, 83), "wrong stage")
    key = case["key"]
    tag = f"stage{stage}_"
    path = folder / (tag+"cases") / (key+".json")
    row, receipt = prev.read(path, docs[tag+"token_audit"]["case_sha256"][key])
    score, _ = prev.read(folder/(tag+"scores")/path.name, docs[tag+"score_summary"]["case_sha256"][path.name])
    check(all(row[k] == v for k, v in case.items()) and all(score[k] == case[k] for k in prev.COORD)
          and row["plan_sha256"] == score["plan_sha256"] == pins[tag+"plan"]
          and score["generation_receipt_sha256"] == receipt and score["score_lock_sha256"] == pins[tag+"score_lock"],
          "generation or score identity")
    origin = "stage79" if stage == 80 and case["trial"] == 1 else "fresh"
    check(row["origin"] == score["origin"] == origin, "generation origin")
    if stage == 83:
        public.check_class(case, row)
        check(row["dummy_label"] is None and row["probe_999_exact"] is None
              and score["class_mode"] == 1 and score["path"] == public.O1, "wrong score condition")
    with old.archive(path.with_suffix(".npz"), row["array_sha256"]) as a:
        check(a.files == ["ids"] and a["ids"].dtype == np.dtype("<i4"), "ID encoding")
        ids = old.raw_ids(a["ids"])
    check(prev.sha(ids.tobytes()) == row["ids_sha256"] == score["ids_sha256"]
          == score["generated"]["ids_sha256"], "ID digest")
    return ids, row, score


def extract(folder, docs, pins):
    prior = {st: {r["key"]: r for r in docs[f"stage{st}_public_rows"]["rows"]} for st in (80, 81, 82)}
    groups, inputs, signals, rows = {}, {}, {}, []
    for case in docs["stage83_plan"]["cases"]:
        key, stem = case["key"], case["stem"]
        if stem not in inputs:
            inputs[stem] = old.frame(folder, case)
        tx, rx, cm, om = inputs[stem]
        banks, scores = {}, {}
        for st in (80, 81, 82, 83):
            load = supplied if st in (80, 83) else old.local_case
            ids, receipt, score = load(folder, st, case, docs, pins)
            mask = cm if st in (80, 81) else om
            check(np.array_equal(ids[~mask], rx[~mask]), "unmasked edit")
            check(prev.sha(rx.tobytes()) == score["direct"]["ids_sha256"], "direct ID digest")
            banks[st], scores[st] = ids, score
            if st == 83:
                result = {k: receipt[k] for k in public.ROW_KEYS}
                continue
            data = prior[st][key]
            signal = docs[f"stage{st}_public_rows"]["signals"][stem]
            check(signal["before"] == old.bitmap(rx != tx) and signal["mask"] == old.bitmap(mask)
                  and data["after_bits"] == old.bitmap(ids != tx)
                  and all(data[k] == receipt[k] for k in (*prev.COORD, *prev.COUNTS, "steps",
                                                           "changed_vs_historical", "ter_af") if k != "stem"),
                  "previous ID counts changed")
            for metric in NAMES[1:]:
                check(all(data[j][metric] == score[j][metric] for j in ("direct", "generated")),
                      "previous scores changed")
        x, y, a, b = (banks[st] for st in (80, 81, 82, 83))
        row82 = prior[82][key]
        flags82 = docs["stage82_public_rows"]["signals"][stem]
        check(row82["crc_hashes"] == hashes(scores[81]["generated"])
              and row82["oracle_hashes"] == hashes(scores[82]["generated"])
              and prior[81][key]["changed_vs_cmi_bits"] == old.bitmap(x != y)
              and row82["changed_vs_crc_bits"] == old.bitmap(y != a)
              and row82["changed_crc_vs_rx_bits"] == old.bitmap(rx != y)
              and row82["changed_oracle_vs_rx_bits"] == old.bitmap(rx != a), "previous transition changed")
        check(all(scores[83]["direct"][k] == v for k, v in flags82["direct_hashes"].items()), "direct identity")
        info = dict(before=old.bitmap(rx != tx), mask=old.bitmap(om), received_hashes=hashes(scores[80]["direct"]))
        check(signals.setdefault(stem, info) == info, "inconsistent direct controls")
        for j in ("direct", "generated"):
            result[j] = {m: scores[83][j][m] for m in NAMES[1:]}
        result.update(after_bits=old.bitmap(b != tx), changed_vs_crc_with_bits=old.bitmap(b != x),
                      changed_vs_oracle_without_bits=old.bitmap(b != a), changed_crc_with_vs_rx_bits=old.bitmap(x != rx),
                      changed_oracle_with_vs_rx_bits=old.bitmap(b != rx), crc_with_hashes=hashes(scores[80]["generated"]),
                      oracle_with_hashes=hashes(scores[83]["generated"]))
        rows.append(result)
        groups.setdefault(stem, {})[case["seed"]] = banks
    for stem, by_seed in groups.items():
        check(sorted(by_seed) == SEEDS, "seed coverage")
        for st in (80, 81, 82, 83):
            changes = {f"{j}_vs_{k}": old.bitmap(by_seed[j][st] != by_seed[k][st])
                       for j, k in combinations(SEEDS, 2)}
            if st == 83:
                signals[stem]["changed"] = changes
            else:
                check(changes == docs[f"stage{st}_public_rows"]["signals"][stem]["changed"], "seed transition")
    return dict(stage=83, path=public.O1, class_mode=1, plan_sha256=pins["stage83_plan"],
                input_sha256=pins, seeds=SEEDS, trials=public.TRIALS, rows=rows, signals=signals,
                source="Supplied class and sender-reference packet mask. Four matched arms share each reception. "
                       "256-bit MSB-first maps encode errors, masks and ID changes. Requires sender truth. "
                       "Diagnostic only, without class transmission cost.")


def export(folder=RUN):
    folder = Path(folder)
    docs, pins = public.evidence(folder)
    doc = extract(folder, docs, pins)
    public.analyze(doc, docs, pins)
    payload = (json.dumps(doc, allow_nan=False, separators=(",", ":"))+"\n").encode()
    path = folder / "stage83_public_rows.json"
    if path.exists():
        check(path.read_bytes() == payload, "existing public export differs")
    else:
        with path.open("xb") as target:
            target.write(payload)
    print("Exported 300 matched rows from 100 receptions", prev.sha(payload))
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=RUN)
    export(cli.parse_args().runs)
