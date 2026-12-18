"""Synthetic checks for three paired generation seeds on the same received frame."""
import math
import unittest

from report_stage87_seeds import frame_stats, summarize


class FrameStatsTest(unittest.TestCase):
    def test_ranges_and_signed_means(self):
        frame = frame_stats([0.125, 0.75, 0.375], [0.25, 0.5, 0.375], 0.375)
        self.assertEqual(frame["crc_range"], 0.625)
        self.assertEqual(frame["oracle_range"], 0.25)
        self.assertAlmostEqual(frame["vs_crc_mean"], -0.125 / 3)
        self.assertEqual(frame["vs_direct_mean"], 0.0)
        for ref in ("crc", "direct"):
            self.assertEqual(frame[f"vs_{ref}_wins"], 1)
            self.assertEqual(frame[f"vs_{ref}_ties"], 1)

    def test_pair_by_seed_instead_of_reordering_samples(self):
        crc = [0.25, 0.5, 0.75]
        paired = frame_stats(crc, [0.5, 0.75, 0.25], 0.5)
        self.assertEqual(paired["vs_crc_wins"], 1)
        self.assertEqual(paired["vs_crc_ties"], 0)
        self.assertEqual(paired["vs_crc_mean"], 0.0)
        identical = frame_stats(crc, crc.copy(), 0.5)
        self.assertEqual(identical["vs_crc_wins"], 0)
        self.assertEqual(identical["vs_crc_ties"], 3)

    def test_all_exact_ties(self):
        frame = frame_stats([0.375]*3, [0.375]*3, 0.375)
        self.assertEqual(frame["oracle_range"], 0)
        self.assertEqual(frame["crc_range"], 0)
        for ref in ("crc", "direct"):
            self.assertEqual(frame[f"vs_{ref}_wins"], 0)
            self.assertEqual(frame[f"vs_{ref}_ties"], 3)
            self.assertEqual(frame[f"vs_{ref}_mean"], 0)

    def test_adjacent_floats_are_not_ties(self):
        values = [math.nextafter(0.5, 0.0), 0.5, math.nextafter(0.5, 1.0)]
        frame = frame_stats([0.5]*3, values, 0.5)
        for ref in ("crc", "direct"):
            self.assertEqual(frame[f"vs_{ref}_wins"], 1)
            self.assertEqual(frame[f"vs_{ref}_ties"], 1)

    def test_crc_and_direct_can_have_opposite_directions(self):
        frame = frame_stats([0.75]*3, [0.5]*3, 0.25)
        self.assertEqual(frame["vs_crc_wins"], 3)
        self.assertEqual(frame["vs_direct_wins"], 0)
        self.assertEqual(frame["vs_crc_mean"], -0.25)
        self.assertEqual(frame["vs_direct_mean"], 0.25)

    def test_exactly_three_scores_per_arm(self):
        three = [0.25]*3
        for bad in ([], [0.5], [0.5]*2, [0.5]*4):
            for left, right in ((bad, three), (three, bad), (bad, bad)):
                with self.subTest(left=len(left), right=len(right)), self.assertRaises(ValueError):
                    frame_stats(left, right, 0.25)

    def test_nonfinite_scores_in_each_input(self):
        for bad in (math.nan, math.inf, -math.inf):
            for slot in range(7):
                values = [0.5]*7
                values[slot] = bad
                with self.subTest(value=bad, slot=slot), self.assertRaises(ValueError):
                    frame_stats(values[:3], values[3:6], values[6])


class SummaryTest(unittest.TestCase):
    def test_seed_majority_and_mean_can_disagree_both_ways(self):
        two = frame_stats([0.5]*3, [0.4375, 0.4375, 0.875], 0.5)
        one = frame_stats([0.5]*3, [0.125, 0.5625, 0.5625], 0.5)
        for ref in ("crc", "direct"):
            self.assertAlmostEqual(two[f"vs_{ref}_mean"], 0.25/3)
            self.assertAlmostEqual(one[f"vs_{ref}_mean"], -0.25/3)
            self.assertEqual(summarize([two], ref)["mean_wins"], 0)
            self.assertEqual(summarize([one], ref)["mean_wins"], 1)
            self.assertEqual(summarize([two], ref)["histogram"], [0, 0, 1, 0])
            self.assertEqual(summarize([one], ref)["histogram"], [0, 1, 0, 0])

    def test_histogram_is_in_ascending_win_count_order(self):
        frames = []
        for wins in range(4):
            for _ in range(wins+1):
                frames.append(frame_stats([0.5]*3, [0.25]*wins + [0.75]*(3-wins), 0.5))
        for ref in ("crc", "direct"):
            result = summarize(frames, ref)
            self.assertEqual(result["histogram"], [1, 2, 3, 4])
            self.assertEqual(result["wins"], 20)
            self.assertEqual(result["ties"], 0)
            self.assertEqual(result["mean_wins"], 7)

    def test_tied_frame_mean_is_not_a_win(self):
        frames = [
            frame_stats([0.5]*3, [0.5]*3, 0.5),
            frame_stats([0.5]*3, [0.25, 0.5, 0.75], 0.875),
            frame_stats([0.5]*3, [0.25, 0.25, 0.75], 0.25),
            frame_stats([0.5]*3, [0.25]*3, 0.125),
            frame_stats([0.25]*3, [0.125]*3, 0.25),
        ]
        for ref, bins, wins, ties, improved in (
                ("crc", [1, 1, 1, 2], 9, 4, 3), ("direct", [3, 0, 0, 2], 6, 5, 2)):
            result = summarize(frames, ref)
            self.assertEqual(result["histogram"], bins)
            self.assertEqual(result["wins"], wins)
            self.assertEqual(result["ties"], ties)
            self.assertEqual(result["mean_wins"], improved)

    def test_empty_frames(self):
        for ref in ("crc", "direct"):
            with self.assertRaises(ValueError):
                summarize([], ref)

    def test_unknown_reference(self):
        frame = frame_stats([0.5]*3, [0.25]*3, 0.25)
        with self.assertRaises(ValueError):
            summarize([frame], "oracle")


if __name__ == "__main__":
    unittest.main()
