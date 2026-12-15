"""Lightweight tests for the three-to-five reception report. No model imports."""
from pathlib import Path
import unittest

import numpy as np

import report_stage81_trials012 as report


def rows(matrix):
    """In-memory columns for arithmetic tests, not experiment files."""
    return {m: {"by_image": matrix[:, j].tolist()} for j, m in enumerate(report.NAMES)}


def group(*matrices):
    trials = {str(i): {"paired": rows(matrix)} for i, matrix in enumerate(matrices)}
    return {"class_sensitivity": {"by_trial": trials},
            "supplied_minus_absent": rows(np.mean(matrices, axis=0))}


class IncrementTests(unittest.TestCase):
    def setUp(self):
        self.base = np.arange(40, dtype=float).reshape(10, 4)
        self.old = group(self.base - 1, self.base + 1)

    def test_three_receptions_count_first_two_twice(self):
        current = group(self.base - 1, self.base + 1, self.base + 9)
        added, delta = report.additional_effects(self.old, current, 3)
        np.testing.assert_array_equal(added, self.base + 9)
        np.testing.assert_array_equal(delta, np.full_like(self.base, 9))

    def test_four_receptions_keep_the_image_pairing(self):
        offset = np.arange(10).reshape(10, 1)
        current = group(self.base - 1, self.base + 1, self.base + offset, self.base - 3 * offset)
        added, delta = report.additional_effects(self.old, current, 4)
        np.testing.assert_array_equal(added, self.base - offset)
        np.testing.assert_array_equal(delta, self.base * 0 - offset)

    def test_five_receptions_average_only_the_last_three(self):
        current = group(self.base - 1, self.base + 1, self.base + 5, self.base + 13, self.base - 3)
        added, delta = report.additional_effects(self.old, current, 5)
        np.testing.assert_array_equal(added, self.base + 5)
        np.testing.assert_array_equal(delta, np.full_like(self.base, 5))

    def test_reordering_previous_trials_is_rejected(self):
        current = group(self.base + 1, self.base - 1, self.base)
        with self.assertRaises(ValueError):
            report.additional_effects(self.old, current, 3)

    def test_equal_panel_weight_is_not_equal_trial_weight(self):
        with self.assertRaisesRegex(ValueError, "trial weighting"):
            report.check_pool(self.base, self.base + 4, self.base + 2, 5)

    def test_invalid_image_matrix(self):
        for data in (self.base[:9], np.full_like(self.base, np.nan)):
            with self.assertRaisesRegex(ValueError, "image effects"):
                report.image_effects(rows(data))


class ReportingTests(unittest.TestCase):
    def test_names_match_reception_indices(self):
        for n, suffix in ((3, "012"), (4, "0123"), (5, "01234")):
            self.assertEqual(report.filename(n), "TokCom_stage81_trials" + suffix)
        for n in (2, 6):
            with self.assertRaises(ValueError):
                report.filename(n)

    def test_percentage_points_and_signs(self):
        row = {"mean": -0.015620, "ci95": [-0.02, 0.01]}
        self.assertEqual(report.interval(report.TER, row), "-1.562 [-2.000, +1.000]")
        self.assertEqual(report.fmt(report.PSNR, 13.125, False), "13.125")
        self.assertEqual(report.fmt(report.CLIP, 0.01234), "+0.01234")

    def test_zero_at_either_boundary_is_inconclusive(self):
        for bounds in ((-1, 0), (0, 1), (-1, 1)):
            row = {"ci95": bounds}
            self.assertIn("包含零", report.direction(row))
            self.assertIn("尚不确定", report.finding(row))
        self.assertIn("提高", report.finding({"ci95": [0.1, 0.3]}))
        self.assertIn("降低", report.finding({"ci95": [-0.3, -0.1]}))

    def test_pinned_previous_summary_cannot_be_republished_as_new(self):
        folder = Path(__file__).resolve().parent / "runs"
        if not (folder / report.PRIOR).is_file():
            folder = report.prefix.DEFAULT
        previous = report.prefix.load(folder / report.PRIOR, report.PRIOR_SHA256)
        self.assertEqual(previous["complete_cases"], 120)
        with self.assertRaisesRegex(ValueError, "incomplete trial panel"):
            report.check_panels(previous, previous, 3)


if __name__ == "__main__":
    unittest.main()
