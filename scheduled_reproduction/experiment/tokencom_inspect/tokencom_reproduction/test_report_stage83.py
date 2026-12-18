"""Test paired inference separately from public evidence and neural inference."""
import math
import unittest

from report_stage83_public import sensitivity, holm
from verify_stage83_public import token_balance


class SmallSampleChecks(unittest.TestCase):
    def test_repaired_and_masked_correct_are_different(self):
        row = dict(before=5, after=11, masked=12, masked_correct=2, unmasked_errors=1, repaired=1, spoiled=7)
        result = token_balance([row], 12, 1)
        self.assertEqual(result["retained_intact"], 1)
        self.assertEqual(result["ter_af"], 2/256)
        self.assertEqual(result["residual_ter"], 11/256)
        self.assertEqual(result["masked_accuracy"], 2/12)

    def test_reject_mask_and_accounting_errors(self):
        row = dict(before=5, after=11, masked=12, masked_correct=2, unmasked_errors=1, repaired=1, spoiled=7)
        for change in (dict(masked=16), dict(after=12), dict(unmasked_errors=0), dict(spoiled=8),
                       dict(repaired=3, spoiled=9)):
            with self.assertRaises(ValueError):
                token_balance([dict(row, **change)], 12, 1)

    def test_all_positive(self):
        self.assertEqual(sensitivity([1.] * 10), (1., 1., 2/1024))

    def test_all_ties(self):
        self.assertEqual(sensitivity([0.] * 10), (0., 0., 1.))

    def test_balanced(self):
        self.assertEqual(sensitivity([-1., 1.] * 5), (-1/9, 1/9, 1.))

    def test_one_outlier(self):
        self.assertEqual(sensitivity([1.] * 9 + [-18.]), (-10/9, 1., 1.))

    def test_sign_invariance(self):
        x = [1., -.4, 1., 0., .9, .4, .2, .1, -.9, .01]
        lo, hi, p = sensitivity(x)
        self.assertEqual(sensitivity([-v for v in x]), (-hi, -lo, p))

    def test_no_fake_replication(self):
        for values in ([1.] * 9, [1.] * 150, [0.] * 9 + [math.inf], [0.] * 9 + [math.nan]):
            with self.assertRaises(ValueError):
                sensitivity(values)

    def test_holm_monotone_including_ties(self):
        p = dict(a=.04, b=.001, c=.04, d=.05)
        self.assertEqual(holm(p), dict(a=.12, b=.004, c=.12, d=.12))
        self.assertEqual(p["b"], .001)

    def test_cap_and_validation(self):
        self.assertEqual(holm({"a": .8, "b": .9}), {"a": 1., "b": 1.})
        for value in (-1., math.inf, math.nan, 1.01):
            with self.assertRaises(ValueError):
                holm({"a": value})


if __name__ == "__main__":
    unittest.main()
