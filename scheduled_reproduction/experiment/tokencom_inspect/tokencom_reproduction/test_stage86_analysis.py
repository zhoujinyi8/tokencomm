"""Synthetic, asset-free checks of the repeated channel analysis."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import analyze_stage86 as a
import verify_stage84_controls as prior


CLIP = "clip_clipped"
TER = "residual_ter"


def example(n=4):
    """Each metric is affine in one simple, fully crossed synthetic response."""
    rank, category = np.divmod(np.arange(40), 10)
    direction = np.array([-1., 10., -.5, 1.])
    offset = np.array([.50, 14., .40, .25])
    panel = {}
    for t in range(n+1):
        panel[t] = {}
        for s in (6, 8):
            high = int(s == 8)
            direct = .17 + .005*t + .0005*category + .001*rank - .02*high
            effect = (.01*t if t else -.05) + .002*category + .003*rank + .005*high
            y = np.zeros((40, 10))
            y[:, 1] = direct
            for j, z in enumerate((-1, 0, 1)):
                y[:, 2+j] = direct + .02 + .004*z
                y[:, 5+j] = y[:, 2+j] + effect + .004*z
            y[:, 8] = direct + .005
            y[:, 9] = direct - .005
            g = y[:, :, None]*direction + offset
            g[:, 0] = [0, 20, .20, .84]
            g.flags.writeable = False
            panel[t][s] = g
    return panel


class RepeatedPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = example()
        cls.doc = a.aggregate(cls.source)
        cls.follow = cls.doc["additional"]
        cls.six = cls.follow["by_snr"]["6"]
        cls.effect = cls.six["effects"]["class_effect"][CLIP]

    def test_design(self):
        self.assertEqual(self.doc["trials"], [1, 2, 3, 4])
        self.assertEqual(self.doc["planned_trials"], 4)
        self.assertTrue(self.doc["complete"])
        self.assertEqual(self.doc["images"], 40)
        self.assertEqual(self.doc["seeds"], [20261124, 20261125, 20261126])
        self.assertEqual(self.doc["snr_db"], [6, 8])
        self.assertEqual(set(self.six["means"]), set(a.ARMS))
        self.assertEqual(set(self.six["effects"]), set(a.DIFFS))

    def test_first_draw_does_not_enter_followup(self):
        groups = self.doc["by_trial"]
        self.assertEqual(list(groups), ["0", "1", "2", "3", "4"])
        # Seed average is zero. Class mean contributes .009, rank contributes .0045.
        for t in range(5):
            r = groups[str(t)]["by_snr"]["6"]["effects"]["class_effect"][CLIP]
            self.assertAlmostEqual(r["mean"], (.01*t if t else -.05) + .0135)
        self.assertEqual(self.effect["mean"], .0385)
        both = self.doc["combined"]["by_snr"]["6"]
        self.assertEqual(both["effects"]["class_effect"][CLIP]["mean"], .0235)

    def test_same_image_across_trials(self):
        # The image effect cancels in the difference and its whole CI.
        panel = self.doc["additional_minus_trial0"]
        change = panel["by_snr"]["6"]["effects"]["class_effect"][CLIP]
        self.assertEqual(change["mean"], .075)
        self.assertEqual(change["ci95"], [.075, .075])
        self.assertEqual(panel["eight_minus_six"]["class_effect"][CLIP]["ci95"], [0., 0.])
        self.assertEqual(panel["by_snr"]["6"]["means"]["direct"][CLIP], .0125)

    def test_same_image_across_snrs(self):
        result = self.follow["eight_minus_six"]["class_effect"][CLIP]
        self.assertEqual(result["mean"], .005)
        self.assertEqual(result["ci95"], [.005, .005])
        self.assertEqual(result["improved_images"], 40)
        interactions = self.follow["eight_minus_six"]
        self.assertEqual(interactions["vote_class_effect"][CLIP]["improved_images"], 0)

    def test_means_and_signed_contrasts(self):
        effects = self.six["effects"]
        expected = dict(class_effect=.0385, no_class_direct=.02, supplied_direct=.0585,
                        vote_no_class_direct=.005, vote_supplied_direct=-.005,
                        vote_no_class_full=-.015, vote_supplied_full=-.0635, vote_class_effect=-.01)
        for key, clip in expected.items():
            self.assertEqual(effects[key][CLIP]["mean"], clip)
            for m, scale in zip(a.NAMES, [-1., 10., -.5, 1.]):
                self.assertAlmostEqual(effects[key][m]["mean"], clip*scale)
                self.assertEqual(effects[key][m]["improved_images"], 40 if clip > 0 else 0)
        self.assertEqual(self.six["means"]["vq_only"][TER], 0)
        self.assertEqual(self.six["means"]["supplied"][CLIP], .49475)

    def test_per_seed_pairing(self):
        for j, seed in enumerate(a.SEEDS):
            by_seed = self.six["by_seed"][str(seed)]
            self.assertEqual(set(by_seed), {"class_effect", "no_class_direct", "supplied_direct"})
            self.assertAlmostEqual(by_seed["class_effect"][CLIP], .0385+.004*(j-1))
            self.assertAlmostEqual(by_seed["supplied_direct"][CLIP], .0585+.008*(j-1))
            current = self.doc["by_trial"]["2"]["by_snr"]["8"]["by_seed"][str(seed)]
            self.assertAlmostEqual(current["class_effect"][CLIP], .0385+.004*(j-1))

    def test_channel_and_seed_variation(self):
        v = self.six["variability"]
        self.assertAlmostEqual(v["direct"][TER]["channel_sd"], .005*np.sqrt(5/3))
        self.assertAlmostEqual(v["class_effect"][CLIP]["channel_sd"], .01*np.sqrt(5/3))
        self.assertEqual(v["class_effect"][CLIP]["seed_sd"], .004)
        self.assertEqual(v["supplied"][CLIP]["seed_sd"], .008)
        self.assertEqual(v["no_class"][CLIP]["seed_sd"], .004)
        for label in ("direct", "vote_no_class", "vote_supplied", "vote_class_effect"):
            self.assertIsNone(v[label][CLIP]["seed_sd"])
        self.assertEqual(v["vq_only"][CLIP]["channel_sd"], 0.)

    def test_bootstrap_indices(self):
        indices = a._draws()
        self.assertEqual(indices.shape, (20_000, 40))
        np.testing.assert_array_equal(indices, prior.draws())
        self.assertTrue(((indices % 10) == np.arange(40) % 10).all())
        self.assertLessEqual(indices.max(), 39)

    def test_image_bootstrap_against_closed_form(self):
        # Every resample has exactly four images per class. Only the rank term varies.
        rng = np.random.Generator(np.random.PCG64(8406))
        ranks = rng.integers(4, size=(20_000, 40))
        averages = .025 + .009 + .003*ranks.mean(axis=1)
        expected = np.percentile(averages, [2.5, 97.5])
        np.testing.assert_allclose(self.effect["ci95"], expected, rtol=0, atol=1e-12)

    def test_leave_one_class_out(self):
        classes = .025 + .0045 + np.arange(10)*.002
        omitted = [np.delete(classes, k).mean() for k in range(10)]
        np.testing.assert_allclose(self.effect["by_class"], classes, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.effect["without_class"], omitted, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.effect["leave_one_class_out"],
                                   [min(omitted), max(omitted)], rtol=0, atol=1e-12)

    def test_interim_keeps_undefined_sd_distinct_from_zero(self):
        single = example(1)
        reverse = {t: {s: np.asfortranarray(single[t][s]) for s in (8, 6)} for t in (1, 0)}
        with patch.object(a, "_draws", return_value=prior.draws()[:100]):
            interim = a.aggregate(single)
            check = a.aggregate(reverse)
        self.assertEqual(json.dumps(interim), json.dumps(check))
        self.assertFalse(interim["complete"])
        self.assertEqual(interim["trials"], [1])
        self.assertEqual(interim["planned_trials"], 4)
        v = interim["additional"]["by_snr"]["6"]["variability"]
        self.assertIsNone(v["class_effect"][CLIP]["channel_sd"])
        self.assertEqual(v["class_effect"][CLIP]["seed_sd"], .004)
        self.assertEqual(interim["additional"]["by_snr"]["6"]["effects"]["class_effect"][CLIP]["mean"],
                         .0235)

    def test_json_is_plain_and_bounded(self):
        raw = json.dumps(self.doc, allow_nan=False, indent=2)
        self.assertLess(len(raw), 650_000)
        self.assertEqual(self.doc, json.loads(raw))


class InvalidPanelTests(unittest.TestCase):
    def test_missing_extra_or_aliased_trials(self):
        row = example(1)[1]
        for item in ({}, {0: row}, {0: row, 2: row}, {1: row, 2: row},
                     {False: row, 1: row}, {0: row, "1": row}, {i: row for i in range(6)}):
            with self.assertRaisesRegex(ValueError, "contiguous"):
                a.aggregate(item)

    def test_mismatched_snr(self):
        rows = example(1)
        x = rows[1][6]
        for spec in ({6: x}, {"6": x, 8: x}, {6: x, 8: x, 10: x}, {6.: x, 8: x}):
            with self.assertRaisesRegex(ValueError, "SNR"):
                a.aggregate({0: rows[0], 1: spec})

    def test_invalid_grids(self):
        rows = example(1)
        x = rows[1][8]
        for missing in (x[:39], x[:, :9], x[:, :, :3], x.astype(str), x.astype(bool),
                        np.ma.masked_array(x), np.full_like(x, np.inf), np.full_like(x, np.nan)):
            rows[1][8] = missing
            with self.assertRaisesRegex(ValueError, "finite"):
                a.aggregate(rows)


if __name__ == "__main__":
    unittest.main()
