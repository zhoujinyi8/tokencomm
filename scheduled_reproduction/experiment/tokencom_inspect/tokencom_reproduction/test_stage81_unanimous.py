"""In-memory checks for public unanimous score validation and paired analyses."""
from itertools import product
import unittest

import numpy as np

import verify_stage81_unanimous as u


class Unanimous(unittest.TestCase):
    def setUp(self):
        self.sources = {i: f"{i+1:064x}" for i in range(10)}
        self.runner = "e" * 64
        self.votes, rows = [], []
        for j, (snr, i, t, a) in enumerate(product(u.SNRS, range(10), u.TRIALS, u.ARMS)):
            vote = dict(snr_db=snr, image_index=i, trial=t, arm=a, rule="unanimous",
                        masked=8, before=3, accepted=2, repaired=1, spoiled=0, after=2)
            self.votes.append(vote)
            row = dict(vote, ids_sha256=f"{100+j:064x}", pixel_sha256=f"{200+j:064x}",
                       source_sha256=self.sources[i], psnr_raw=20., lpips_normalized=.1, clip_clipped=.8)
            row["cache_sha256"] = u.cache_hash(row, self.runner)
            rows.append(row)
        self.data = dict(rule="unanimous", trials=[0, 1], plan_sha256=u.PLAN, score_lock_sha256=u.prefix.SCORE_LOCK,
                         runner_sha256=self.runner, rows=rows)

    def validate(self):
        return u.validate_scores(self.data, self.votes, self.sources, self.runner)

    def test_exact_grid_unordered(self):
        self.data["rows"].reverse()
        self.assertEqual(len(self.validate()), 80)

    def test_duplicate_rejected(self):
        self.data["rows"][-1] = self.data["rows"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.validate()

    def test_binding_to_vote_counts(self):
        self.data["rows"][0]["accepted"] += 1
        with self.assertRaisesRegex(ValueError, "vote mismatch"):
            self.validate()

    def test_wrong_runner_or_plan(self):
        for k in ("runner_sha256", "plan_sha256", "score_lock_sha256", "rule", "trials"):
            value = self.data[k]
            self.data[k] = "changed"
            with self.subTest(field=k), self.assertRaises(ValueError):
                self.validate()
            self.data[k] = value

    def test_invalid_hash_or_source(self):
        row = self.data["rows"][0]
        for field in u.HASH_KEYS:
            value = row[field]
            row[field] = "Z" * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate()
            row[field] = value
        row["source_sha256"] = self.sources[1]
        with self.assertRaisesRegex(ValueError, "source"):
            self.validate()

    def test_changed_score_without_matching_receipt(self):
        self.data["rows"][1][u.PSNR] += 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.validate()

    def test_bad_metric_domain(self):
        for k, value in ((u.PSNR, float("inf")), (u.CLIP, 1.1), (u.LPIPS, -.2)):
            row = self.data["rows"][0]
            old, row[k] = row[k], value
            with self.subTest(metric=k), self.assertRaisesRegex(ValueError, "invalid score"):
                self.validate()
            row[k] = old

    def test_same_ids_different_pixels(self):
        first, second = self.data["rows"][:2]
        second["ids_sha256"] = first["ids_sha256"]
        second["cache_sha256"] = u.cache_hash(second, self.runner)
        with self.assertRaisesRegex(ValueError, "different output pixels"):
            self.validate()

    def test_paired_by_image_keeps_seeds_and_trials_together(self):
        draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
        vote = np.zeros((10, 2, 4))
        direct = np.zeros_like(vote)
        vote[:, 0, 1] = np.arange(10)
        vote[:, 1, 1] = np.arange(10) + 4
        direct[:, :, 1] = 1
        original = np.zeros((10, 2, 3, 4))
        original[..., 1] = [1, 2, 6]
        result = u.paired_stats(vote, direct, original, draws)
        for key, offset in (("unanimous", 2), ("minus_direct", 1), ("minus_original", -1)):
            expected = np.arange(10) + offset
            got = result[key][u.PSNR]
            self.assertEqual(got["by_image"], expected.tolist())
            self.assertEqual(got["mean"], expected.mean())
            np.testing.assert_allclose(got["ci95"], np.quantile(expected[draws].mean(1), [.025, .975]))

    def test_incomplete_seed_panel(self):
        with self.assertRaisesRegex(ValueError, "three original seeds"):
            u.paired_stats(np.zeros((10, 2, 4)), np.zeros((10, 2, 4)), np.zeros((10, 2, 2, 4)), None)


if __name__ == "__main__":
    unittest.main()
