"""Offline tests against the real trial 1 public records. No generated evidence files."""
import copy
import csv
import hashlib
import io
import unittest
from unittest.mock import patch

import export_stage81_pairs_csv as pairs


class PairedCSV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = pairs.evidence_dir()
        cls.original = pairs.load(directory, "stage81_trial1_public_rows.json")
        cls.supplied = pairs.load(directory, pairs.STAGE80_FILE)
        cls.archive = pairs.load(directory, pairs.ARCHIVE_FILE)

    def setUp(self):
        self.absent = copy.deepcopy(self.original)

    def rows(self):
        return pairs.build_pairs({1: self.absent}, self.supplied, self.archive)

    def test_matches_original_export_byte_for_byte(self):
        # SHA-256 of the original independently exported TokCom_stage81_60_pairs.csv.
        payload = pairs.encode_csv(self.rows())
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "4f8d8ab42aa9c35d3102e98ed0e10b8e811909817b966cfb0c71922f862dc3fa")
        rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
        self.assertEqual((len(rows), len(rows[0])), (60, 25))
        self.assertEqual(len({(v["image_index"], v["snr_db"], v["trial"]) for v in rows}), 20)
        self.assertEqual([sum(int(row[k]) for row in rows) for k in
                          ("changed", "fixed", "spoiled", "changed_both_wrong")], [2780, 146, 117, 2517])
        for row in rows:
            self.assertEqual(256 * float(row["supplied_minus_absent_residual_ter"]),
                             int(row["spoiled"]) - int(row["fixed"]))

    def test_matching_does_not_depend_on_order(self):
        before = self.rows()
        self.absent["rows"].reverse()
        self.assertEqual(before, self.rows())

    def test_trial1_only_never_exported_as_full_result(self):
        with patch.object(pairs, "load", side_effect=FileNotFoundError("trial 0 absent")), \
                patch.object(pairs.tempfile, "NamedTemporaryFile") as writer:
            with self.assertRaises(FileNotFoundError):
                pairs.export(pairs.ROOT, pairs.ROOT / "unused.csv")
            writer.assert_not_called()

    def test_duplicate_or_missing_seed_rejected(self):
        self.absent["rows"].pop()
        with self.assertRaisesRegex(ValueError, "missing generation"):
            self.rows()
        self.absent["rows"].append(self.absent["rows"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.rows()

    def test_mismatched_reception_rejected(self):
        key = pairs.stem(6, 0, 1)
        self.absent["signals"][key]["before"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "CRC input"):
            self.rows()

    def test_first_seed_metric_drift_rejected_in_all_arms(self):
        for path in ("direct", pairs.ABSENT, pairs.SUPPLIED):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "drift"):
                archive = copy.deepcopy(self.archive)
                row = next(v for v in archive["rows"] if v["stem"] == pairs.stem(6, 0, 1))
                row["paths"][path]["psnr_raw"] += .01
                pairs.build_pairs({1: self.absent}, self.supplied, archive)

    def test_impossible_historical_difference_rejected(self):
        self.absent["rows"][0]["changed_vs_cmi_bits"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "historical class difference"):
            self.rows()

    def test_nonfinite_scores_and_invalid_counts_rejected(self):
        with self.assertRaisesRegex(ValueError, "snr"):
            self.absent["rows"][-1]["generated"]["clip_clipped"] = float("nan")
            self.rows()
        self.absent = copy.deepcopy(self.original)
        self.absent["rows"][3]["masked_correct"] += 1
        with self.assertRaisesRegex(ValueError, "masked_correct"):
            self.rows()

    def test_hidden_label_and_probe_checked(self):
        self.absent["rows"][0]["probe_999_exact"] = False
        with self.assertRaisesRegex(ValueError, "class suppression"):
            self.rows()

    def test_transitivity_across_seeds_and_conditions(self):
        # Each equality holds for every position. A single claimed difference
        # closing the six-edge chain is impossible, even if both IDs are wrong.
        chain = [(u, v, 0) for u, v in ((0, 1), (1, 2), (2, 5), (5, 4), (4, 3))]
        pairs.verify_equalities(chain + [(0, 3, 0)], "same")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            pairs.verify_equalities(chain + [(0, 3, 1)], "different")

    def test_full_export_when_input_is_available(self):
        directory = pairs.evidence_dir()
        if not (directory / "stage81_trial0_public_rows.json").exists():
            self.skipTest("trial 0 not published")
        rows = pairs.build_pairs({0: pairs.load(directory, "stage81_trial0_public_rows.json"), 1: self.absent},
                                 self.supplied, self.archive)
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({(v["image_index"], v["snr_db"], v["trial"]) for v in rows}), 40)
        self.assertEqual(rows[60:], self.rows())


if __name__ == "__main__":
    unittest.main()
