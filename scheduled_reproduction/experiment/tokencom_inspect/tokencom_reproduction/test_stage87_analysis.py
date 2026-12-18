"""Synthetic stage 87 grids. No neural outputs, stored images or private data."""
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import analyze_stage87 as a


def trial(t=1, n=40):
    rows = []
    for i, db, seed in product(range(n), a.SNRS, a.SEEDS):
        key = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "") + f"_seed{seed}_c1"
        # A missing pair of erroneous IDs in trial 2 must remain in CRC residual TER.
        missed = 2 if (t, i, db) == (2, 0, 6) else 0
        impact = ((-1 if db == 6 else 2) * (1+t+i//10+seed-20261125)/128) if t else 0.375
        crc = dict(after=4, ter_af=(12+missed)/256, masked=16, steps=6, repaired=1,
                   spoiled=2, clip_clipped=0.75, lpips_normalized=0.25, psnr_raw=17)
        oracle = dict(after=2, ter_af=6/256, masked=8, steps=4, repaired=2, spoiled=1,
                      clip_clipped=0.8125, lpips_normalized=0.25+impact, psnr_raw=18)
        rows.append(dict(key=key, image_index=i, trial=t, snr_db=db, seed=seed,
                         before=3, crc_missed=missed, crc=crc, oracle=oracle))
    return dict(stage=87, trial=t, rows=rows)


class GridTest(unittest.TestCase):
    def test_legal_prefixes_and_order(self):
        for n in (10, 20, 30, 40):
            doc = trial(1, n)
            expected = a.normalize([doc])
            doc["rows"].reverse()
            self.assertEqual(a.normalize([doc]), expected)
            self.assertEqual(len(expected), 6*n)
            self.assertEqual(expected[0]["key"], "im00_db6_t1_seed20261124_c1")

    def test_mixed_prefixes_or_wrong_trial(self):
        for docs in ([trial(1, 30), trial(2)], [trial(0)], [trial(1), trial(3)], [trial(1, 11)]):
            with self.assertRaises(ValueError):
                a.normalize(docs)

    def test_duplicate_out_of_range_missing_seed(self):
        for field, wrong in (("image_index", 10), ("image_index", False), ("seed", 5),
                             ("trial", 0), ("snr_db", 8.0), ("key", "im00_db6_t1_seed20261124_c0")):
            doc = trial(1, 10)
            doc["rows"][0][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                a.normalize([doc])
        doc = trial(1, 10)
        doc["rows"][0] = doc["rows"][1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            a.normalize([doc])
        doc["rows"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            a.normalize([doc])

    def test_invalid_score_or_arm_metadata(self):
        for k, bad in (("after", 3), ("steps", True), ("masked", 18), ("lpips_normalized", float("nan")),
                       ("provided_label", 217), ("seed", 20261125), ("class_mode", 0), ("ter_af", 0.01)):
            doc = trial(1, 10)
            doc["rows"][0]["crc"][k] = bad
            with self.subTest(k=k), self.assertRaises(ValueError):
                a.normalize([doc])

    def test_undetected_ids_and_oracle(self):
        docs = [trial(1), trial(2)]
        row = a.normalize(docs)[240]
        self.assertEqual(row["crc"]["unmasked_errors"], 2)
        self.assertEqual(row["crc"]["residual_ter"], 4/256)
        self.assertEqual(row["crc"]["ter_af"], 14/256)
        docs[1]["rows"][0]["oracle"]["ter_af"] = 7/256
        with self.assertRaisesRegex(ValueError, "oracle misses"):
            a.normalize(docs)

    def test_seeds_share_same_physical_mask(self):
        doc = trial(1, 10)
        doc["rows"][0]["oracle"].update(masked=12, ter_af=10/256)
        with self.assertRaisesRegex(ValueError, "frame changes"):
            a.normalize([doc])


class StatisticsTest(unittest.TestCase):
    def test_ten_images_have_no_interval(self):
        s = a.summarize(a.normalize([trial(1, 10)]))
        self.assertIsNone(s["reference"])
        for db in a.SNRS:
            for effect in s["by_snr"][str(db)]["effects"].values():
                self.assertIsNone(effect["ci95"])
        self.assertEqual(s["by_snr"]["6"]["effects"][a.PRIMARY]["mean"], -2/128)

    def test_prefix_sampling_and_linear_percentiles(self):
        for n in (20, 30, 40):
            rng = random.Random(8406)
            it = a.resamples(n)
            for _ in range(3):
                expected = [label + 10*rng.randrange(n//10) for rank in range(n//10) for label in range(10)]
                self.assertEqual(list(next(it)), expected)
        self.assertAlmostEqual(a.percentile([0, 2, 8], 0.975), 7.7)
        self.assertAlmostEqual(a.percentile([0, 2, 8], 0.025), 0.1)

    def test_complete_paired_analysis(self):
        rows = a.normalize([trial(t) for t in (1, 2, 3, 4, 0)])
        result = a.summarize(rows)
        self.assertEqual((result["images"], result["main_pairs"], result["reference_pairs"]), (40, 960, 240))
        self.assertEqual(result["reference"]["6"]["effects"][a.PRIMARY]["mean"], 0.375)
        self.assertIsNone(result["reference"]["6"]["effects"][a.PRIMARY]["ci95"])
        six = result["by_snr"]["6"]["effects"]
        eight = result["by_snr"]["8"]["effects"]
        self.assertEqual(six[a.PRIMARY]["mean"], -5/128)
        self.assertEqual(eight[a.PRIMARY]["mean"], 10/128)
        self.assertEqual(six["residual_ter"]["mean"], -2/256)
        self.assertEqual(six["clip_clipped"]["improved_images"], 40)
        self.assertEqual(six[a.PRIMARY]["improved_images"], 40)
        self.assertEqual(eight[a.PRIMARY]["improved_images"], 0)
        self.assertEqual(six["steps"]["ci95"], [-2, -2])
        self.assertEqual(result["sensitivity"]["trial"]["4"]["6"], -6.5/128)
        self.assertEqual(result["sensitivity"]["seed"]["20261124"]["6"], -4/128)
        # Independent scalar replication: the only resampled variation here is the rank within class.
        rng = random.Random(8406)
        samples = sorted(-(3.5 + sum(rng.randrange(4) for _ in range(40))/40)/128 for _ in range(20000))
        lo, hi = 0.025*19999, 0.975*19999
        expected = [samples[int(x)] + (x-int(x))*(samples[int(x)+1]-samples[int(x)]) for x in (lo, hi)]
        for actual, target in zip(six[a.PRIMARY]["ci95"], expected):
            self.assertAlmostEqual(actual, target, places=14)
        for actual, target in zip(eight[a.PRIMARY]["ci95"], reversed(expected)):
            self.assertAlmostEqual(actual, -2*target, places=14)

    def test_summary_counts_image_means_not_seed_wins(self):
        doc = trial(1, 10)
        for row in doc["rows"]:
            if row["image_index"] == 0 and row["snr_db"] == 6:
                row["oracle"]["lpips_normalized"] = 0.25
        s = a.summarize(a.normalize([doc]))
        eff = s["by_snr"]["6"]["effects"][a.PRIMARY]
        self.assertEqual((eff["lower_images"], eff["tied_images"], eff["higher_images"]), (9, 1, 0))


class ArtifactsTest(unittest.TestCase):
    def test_immutable_csv_and_markdown(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            raw = b"synthetic placeholder"
            (root/"stage87_analysis_plan.json").write_bytes(raw)
            (root/"stage87_t1_paired.json").write_text(json.dumps(trial(1, 10)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen"):
                a.load_inputs(root, 1)
            with patch.object(a, "PLAN", sha256(raw).hexdigest()):
                rows, summary = a.load_inputs(root, 1)
                for _ in range(2):
                    a.write_outputs(root, 1, rows, summary)
            text = (root/"TokCom_stage87_n1_results.md").read_text(encoding="utf-8")
            self.assertIn("不报告区间", text)
            path = root/"TokCom_stage87_n1_pairs.csv"
            table = list(csv.DictReader(StringIO(path.read_text(encoding="utf-8-sig"))))
            self.assertEqual(len(table), 60)
            self.assertEqual(float(table[0]["oracle_minus_crc_residual_ter"]), -2/256)
            self.assertEqual(table[0]["is_followup"], "1")
            path.write_bytes(b"other data")
            with self.assertRaisesRegex(ValueError, "refusing"):
                a.write_outputs(root, 1, rows, summary)
            self.assertEqual(path.read_bytes(), b"other data")

    def test_duplicate_json_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"rows": [], "rows": []}', object_pairs_hook=a.unique_object)


if __name__ == "__main__":
    unittest.main()
