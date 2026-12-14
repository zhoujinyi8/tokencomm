"""Offline summary and failure-path tests. No model imports or downloads."""
import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_stage74_perceptual as ev


def cases(prefix):
    return [dict(image_index=i // 5, case_index=i, snr_db=7., trial=i % 5, received_sha256=f"{prefix}{i}",
                 outcome="boundary_eof") for i in range(50)]


class Perceptual(unittest.TestCase):
    def test_finite_mean_keeps_full_frame_count(self):
        rows = cases("a")
        for i in range(2):
            rows[i]["outcome"] = "decoded_finite"
        scores = {(0, "a0"): dict(lpips_normalized=.5, clip_clipped=.75),
                  (0, "a1"): dict(lpips_normalized=.25, clip_clipped=-.25)}
        summary = ev.summarize(rows, scores)
        self.assertEqual((summary["frames"], summary["decoded"], summary["erasures"]), (50, 2, 48))
        self.assertEqual(summary["conditional_mean"], dict(lpips_normalized=.375, clip_clipped=.25))

    def test_missing_or_unobserved_scores_are_never_filled(self):
        rows = cases("a")
        self.assertEqual(ev.summarize(rows, {})["conditional_mean"], dict.fromkeys(ev.NAMES))
        rows[0]["outcome"] = "decoded_finite"
        with self.assertRaises(KeyError):
            ev.summarize(rows, {})

    def test_matching_hashes_do_not_inflate_changed_subset(self):
        a, b = cases("a"), cases("b")
        for row in itertools.chain(a[:3], b[:2]):
            row["outcome"] = "decoded_finite"
        b[0]["received_sha256"] = a[0]["received_sha256"]
        scores = {(0, "a0"): dict(lpips_normalized=.25, clip_clipped=.875),
                  (0, "a1"): dict(lpips_normalized=.5, clip_clipped=.75),
                  (0, "b1"): dict(lpips_normalized=.25, clip_clipped=.875)}
        changes = ev.paired(a, b, scores)
        self.assertEqual((changes["jointly_finite"], changes["changed_jointly_finite"]), (2, 1))
        self.assertEqual(changes["mean_delta"], dict(lpips_normalized=-.125, clip_clipped=.0625))
        self.assertEqual(changes["changed_input_mean_delta"], dict(lpips_normalized=-.25, clip_clipped=.125))

    def test_no_network_or_model_when_cache_incomplete(self):
        with patch.object(ev, "frozen_inputs", return_value=({}, {}, {})), \
                patch.object(ev, "check_weights", return_value=({}, {"ready": False})), \
                patch.object(ev, "offline_score") as evaluate, patch.object(ev, "inventory") as load:
            with self.assertRaisesRegex(RuntimeError, "Cannot score offline"):
                ev.evaluate(cache=Path("."), batch=1)
            evaluate.assert_not_called()
            load.assert_not_called()

    def test_overlap_only_requires_actual_pixel_match(self):
        jobs = {(0, "one"): ({"image_index": 0}, {"pixel_sha256": "match"}, None, 25.),
                (0, "two"): ({"image_index": 0}, {"pixel_sha256": "different"}, None, 25.)}
        old = {(0, "match"): ("stage67", {"psnr_decoded": 25.})}
        base = {"metric_lock_sha256": "lock", "checkpoint_sha256": "selected"}
        with patch.object(ev, "frozen_inputs", return_value=({}, base, {})), \
                patch.object(ev, "check_weights", return_value=({}, {"ready": False})), \
                patch.object(ev, "offline_score") as evaluate, \
                patch.object(ev, "inventory", return_value=({}, jobs, "audit", "detail")), \
                patch.object(ev, "historical", return_value=old), patch("builtins.print"):
            info = ev.evaluate(cache=Path("."), batch=1, coverage=True)
            self.assertFalse(info["complete"])
            self.assertEqual(info["new_scores_required_for_full_coverage"], 1)
            self.assertEqual(info["historical_pixel_matches"], {"stage67": 1})
            evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
