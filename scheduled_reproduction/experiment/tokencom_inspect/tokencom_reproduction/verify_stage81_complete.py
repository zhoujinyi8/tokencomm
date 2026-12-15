"""Reconcile the five sealed blocks with the full panel, scores, controls, and CSV."""
from pathlib import Path
import argparse
import hashlib
import json

import export_stage81_pairs_csv as tables
import verify_stage81_prefix as prefix
import verify_stage81_cmi as cmi
from verify_multiseed import check, compare

PRIOR_ZERO = "db71156ce0d4e39acd52b43f5a7d0fb1cab0fac9ad8ee1cd0bf3c2753bf5d31c"
PRIOR_CSV = "66a9e8f76295f5a62220ca9637f9e519a7a75824dd6253794a64b55a0f7eee4e"


def reconcile(merged, full, token_blocks, score_blocks, token_full, score_full):
    check(merged["signals"] == full["signals"], "received mask or channel bitmap differs")
    for name in ("trials", "seeds", "stage", "plan_sha256", "stage80_public_sha256"):
        check(merged[name] == full[name], "different panel " + name)
    expected = {r["key"]: r for r in merged["rows"]}
    actual = {r["key"]: r for r in full["rows"]}
    check(len(expected) == len(merged["rows"]) == len(actual) == len(full["rows"]) == 300 and
          expected == actual, "missing, duplicate, or changed generation")
    for blocks, combined in ((token_blocks, token_full), (score_blocks, score_full)):
        check(len(blocks) == 5 and all(len(x["case_sha256"]) == 60 for x in blocks), "block coverage")
        hashes = {k: h for x in blocks for k, h in x["case_sha256"].items()}
        check(len(hashes) == 300 and hashes == combined["case_sha256"], "receipt mismatch")
    check(sum(x["historical_frames"] for x in token_blocks) == 100 and
          sum(x["matched_historical_ids"] for x in token_blocks) == 25600, "reference totals")
    check(sum(x["dropped_steps"] for x in token_blocks) == token_full["reported_dropped_steps"] and
          sum(x["placeholder_probes"] for x in token_blocks) == token_full["reported_probe_999_exact"] == 2,
          "condition checks")
    check(score_full["stage62_seed_exact_ids"] == 100 and score_full["complete"] and
          score_full["score_lock_sha256"] == prefix.SCORE_LOCK, "score identities")


def verify(folder):
    full_result = cmi.verify(folder)
    result = prefix.verify(folder, 5)
    check(result["pending_cases"] == 0 and result["physical_receptions"] == 100 and
          result["complete_cases"] == 300 and result["subset_only"] is False, "panel scope")
    for snr in ("6", "8"):
        for key, value in full_result["by_snr"][snr].items():
            compare(value, result["by_snr"][snr][key])
    compare(result["class_effect_8_minus_6"], full_result["class_effect_8_minus_6"])
    tags = [f"stage81_trial{i}" for i in range(5)]
    def read(tag, suffix):
        return cmi.load(folder / (tag + "_" + suffix + ".json"))
    blocks = [read(t, "public_rows") for t in tags]
    check(cmi.digest(folder / "stage81_trial0_public_rows.json") == PRIOR_ZERO, "trial 0 changed")
    reconcile(prefix.join(blocks), read("stage81", "public_rows"),
              [read(t, "token_audit") for t in tags], [read(t, "score_summary") for t in tags],
              read("stage81", "token_audit"), read("stage81", "score_summary"))
    rows = tables.build_pairs(dict(enumerate(blocks)), tables.load(folder, tables.STAGE80_FILE),
                              tables.load(folder, tables.ARCHIVE_FILE))
    check(len(rows) == 300 and hashlib.sha256(tables.encode_csv(rows[:120])).hexdigest() == PRIOR_CSV,
          "previous 120 paired rows changed")
    print("Reconciled 300 paired rows, 100 receptions, 600 receipts and 25600 reference IDs.")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=prefix.DEFAULT)
    verify(cli.parse_args().evidence)
