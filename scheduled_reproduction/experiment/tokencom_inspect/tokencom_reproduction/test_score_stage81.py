"""Small in-memory checks for the stage81 scorer. No model initialization."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import score_stage81 as sc

ARM = "receiver_crc_without_cmi"
IDENTITY = dict(path=ARM, stage=81, plan_sha256="p", stage62_seed=20261124, class_mode=0)
LOC = SimpleNamespace(cases=Path("."), stage=81)
IDS = np.arange(256, dtype="<i4")
METRIC = dict(psnr_raw=20., lpips_normalized=.25, clip_clipped=.75, pixel_sha256="0" * 64)


def coordinate(i=0, t=1, snr=6., seed=20261124):
    return dict(image_index=i, trial=t, snr_db=snr, seed=seed, stem=f"{snr}_{i}_{t}", key=f"{snr}_{i}_{t}_{seed}")


def valid_event(ids):
    return dict(coordinate(), plan_sha256="p", origin="fresh", masked=2, dummy_label=0,
                dropped_steps=2, steps=2, probe_999_exact=True, changed_vs_historical=int(np.sum(ids != IDS)),
                ids_sha256=sc.ids_hash(ids), array_sha256="test")


class Scores(unittest.TestCase):
    def check_event(self, ids, **edit):
        row = {**valid_event(ids), **edit}
        hist = dict(mask=IDS < 2, rx=IDS, historical=IDS)
        with patch.object(Path, "read_bytes", return_value=json.dumps(row).encode()), \
                patch.object(sc, "arrays", return_value={"ids": ids}):
            return sc.read_generated(LOC, coordinate(), IDENTITY, hist)

    def test_class_suppression(self):
        self.check_event(IDS)
        for key, value in (("dropped_steps", 1), ("probe_999_exact", False), ("dummy_label", 999),
                           ("origin", "stage80"), ("plan_sha256", "changed"), ("ids_sha256", "changed")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check_event(IDS, **{key: value})

    def test_crc_and_id_integrity(self):
        ids = IDS.copy()
        ids[0] += 2
        self.check_event(ids)
        ids[10] += 1
        with self.assertRaises(ValueError):
            self.check_event(ids)
        with self.assertRaises(ValueError):
            self.check_event(IDS.astype("<i8"))

    def test_drift_rejection(self):
        for k, eps in sc.TOL.items():
            with self.subTest(metric=k), self.assertRaises(ValueError):
                sc.drift(METRIC, {**METRIC, k: METRIC[k] + 2 * eps}, "test")

    def test_direct_and_generated_are_separate_even_for_same_ids(self):
        cache = {}
        direct = dict(METRIC, ids_sha256=sc.ids_hash(IDS), cache_sha256="from80")
        hist = dict(source_sha256="img", image_index=0, prior_direct=direct)
        loc = SimpleNamespace(score_lock=Path("test"), score_cache=Path("cache"))
        with patch.object(sc, "sha", return_value="hash"), \
                patch.object(sc, "save", side_effect=lambda p, row: cache.update({p: dict(row)})), \
                patch.object(sc, "load", side_effect=lambda p: dict(cache[p])), \
                patch.object(Path, "exists", return_value=False), patch.object(sc.metrics, "Models") as model:
            scorer = sc.Scorer(loc, {}, False)
            first = scorer.get(hist, IDS, direct=True)
            model.assert_not_called()
            model.return_value.score.return_value = METRIC
            second = scorer.get(hist, IDS)
            self.assertIn("stage80_cache_sha256", first)
            self.assertNotIn("stage80_cache_sha256", second)
            self.assertEqual(scorer.get(hist, IDS), second)
            model.return_value.score.assert_called_once()
            self.assertEqual((len(cache), scorer.reused), (2, 1))

    def test_balanced_summary_uses_actual_control_name(self):
        scorer = SimpleNamespace(lock_sha="test", entries=range(400), reused=100)
        historical = sc.drift(METRIC, METRIC, "baseline")
        rows = []
        for i in range(10):
            for t in range(5):
                for snr in (6., 8.):
                    for seed in range(20261124, 20261127):
                        score = dict(METRIC, psnr_raw=20. + i + t + seed - 20261124)
                        rows.append(dict(coordinate(i, t, snr, seed), plan_sha256="p", score_lock_sha256="test", changed_ids_vs_stage62=0,
                                         direct=historical, generated=score, **{ARM: historical}))
        result = sc.summarize(rows, IDENTITY, scorer)
        self.assertEqual(result["stage"], 81)
        self.assertEqual(result["stage62_seed_exact_ids"], 100)
        self.assertEqual(result["per_snr"]["6.0"]["paired_delta"]["psnr_raw"], 7.5)
        self.assertEqual(result["per_snr"]["8.0"]["seed_range"]["psnr_raw"], 2.)
        self.assertEqual(set(result["max_absolute_drift"]), {"direct", ARM})
        self.assertNotIn("receiver_crc_with_cmi", json.dumps(result))
        self.assertEqual(result["reused_stage80_direct_scores"], 100)


if __name__ == "__main__":
    unittest.main()
