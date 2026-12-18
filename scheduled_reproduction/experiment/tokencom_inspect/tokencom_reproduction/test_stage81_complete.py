"""Coverage, interval and tamper regressions for the five-block release."""
import copy
import unittest
from pathlib import Path
import tempfile

import numpy as np

import export_stage81_pairs_csv as csv
import verify_stage81_complete as final
import verify_stage81_followup as follow


class FullTests(unittest.TestCase):
    def setUp(self):
        self.full = dict(seeds=[1, 2, 3], trials=list(range(5)), plan_sha256="test", stage=81,
                         stage80_public_sha256="x", rows=[{"key": str(i)} for i in range(300)], signals={})
        self.base = copy.deepcopy(self.full)
        self.blocks = [dict(case_sha256={str(k): str(k) for k in range(i*60, i*60+60)}, historical_frames=20,
                            matched_historical_ids=5120, dropped_steps=800, placeholder_probes=2*(i == 1))
                       for i in range(5)]
        self.audit = dict(case_sha256={str(k): str(k) for k in range(300)}, reported_dropped_steps=4000,
                          reported_probe_999_exact=2, stage62_seed_exact_ids=100, complete=True,
                          score_lock_sha256=final.prefix.SCORE_LOCK)

    def verify(self):
        final.reconcile(self.base, self.full, self.blocks, self.blocks, self.audit, self.audit)

    def test_order_independent(self):
        self.full["rows"].reverse()
        self.verify()

    def test_reject_duplicate(self):
        self.full["rows"][1]["key"] = "0"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify()

    def test_reject_score_change(self):
        self.full["rows"][66]["score"] = 1
        with self.assertRaisesRegex(ValueError, "changed generation"):
            self.verify()

    def test_reject_wrong_mask(self):
        self.full["signals"]["tag"] = "other"
        with self.assertRaisesRegex(ValueError, "bitmap"):
            self.verify()

    def test_reject_receipt_change(self):
        self.blocks[4]["case_sha256"]["299"] = "wrong"
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            self.verify()

    def test_reference_count(self):
        self.audit["stage62_seed_exact_ids"] = 99
        with self.assertRaisesRegex(ValueError, "score identities"):
            self.verify()

    def test_csv_prefix(self):
        for indices in ([0, 2], [1, 2, 3], list(range(6))):
            with self.assertRaisesRegex(ValueError, "no gaps"):
                csv.build_pairs(dict.fromkeys(indices), None, None)

    def test_reject_invalid_count_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp) / "results.csv"
            for value in (0, True, 6, 2.5):
                with self.assertRaisesRegex(ValueError, "invalid trial count"):
                    csv.export(Path(tmp), filename, value)
                self.assertFalse(filename.exists())


class FollowTests(unittest.TestCase):
    def setUp(self):
        self.draws = np.random.default_rng(1).integers(0, 10, size=(200, 10))
        self.y = np.ones((10, 3, 4))
        self.base = self.y * .5
        self.before = np.zeros((10, 3, 3, 4))

    def test_direction_and_seed_mean(self):
        self.before[:, :, 0, :] = 3
        g = follow.panel_stats(self.y, self.base, self.before, self.draws)
        for key in follow.NAMES:
            self.assertEqual(g["minus_direct"][key]["mean"], .5)
            self.assertEqual(g["minus_original"][key]["mean"], 0)
        self.assertEqual(len(g["trial_delta"]), 3)

    def test_average_within_image(self):
        self.y[0, 0, :] += 3
        g = follow.panel_stats(self.y, self.base, self.before, self.draws)
        self.assertEqual(g["unanimous"][follow.CLIP]["by_image"], [2] + [1]*9)

    def test_reject_nonnumeric(self):
        self.y[0, 0, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            follow.panel_stats(self.y, self.base, self.before, self.draws)

    def test_shape(self):
        with self.assertRaisesRegex(ValueError, "axes"):
            follow.panel_stats(self.y, self.base, self.before[:, :, :2], self.draws)

    def test_no_overlap(self):
        with self.assertRaisesRegex(ValueError, "wrong follow-up"):
            follow.check_block({}, {"trials": [1], "rule": "unanimous"}, {}, {}, {})

    def test_score_hash(self):
        r = dict(image_index=2, ids_sha256="a", source_sha256="b", pixel_sha256="c",
                 psnr_raw=12, lpips_normalized=.3, clip_clipped=.4)
        h = follow.cache_digest(r, "q")
        self.assertNotEqual(h, follow.cache_digest(r, "p"))
        r["clip_clipped"] += .00001
        self.assertNotEqual(h, follow.cache_digest(r, "q"))


if __name__ == "__main__":
    unittest.main()
