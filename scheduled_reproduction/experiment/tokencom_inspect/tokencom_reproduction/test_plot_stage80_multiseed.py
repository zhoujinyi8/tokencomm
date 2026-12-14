"""Fast in-memory checks for the public stage 79 and 80 plots. No saved experiment data needed."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import plot_stage79_multiseed as prior
import plot_stage80_multiseed as chart


def sample():
    rows = []
    for s, (j, seed), i, t in product((6, 8), enumerate((20261124, 20261125, 20261126)), range(10), range(5)):
        before = 6+t
        outside = 1+i%2
        fixed, harmed = 1, j
        after = before-fixed+harmed
        hits = 24+outside-after
        direct = dict(psnr_raw=10+i+t/2+s/2, lpips_normalized=.375, clip_clipped=.75)
        delta = 1 if i < 3 else -1 if i < 6 else 0 if i == 9 else (-1, 1, 1)[j]
        generated = dict(psnr_raw=direct["psnr_raw"]+delta, lpips_normalized=.375-delta/64, clip_clipped=.75)
        rows.append(dict(snr_db=s, seed=seed, image_index=i, trial=t, before=before, after=after,
                         repaired=fixed, spoiled=harmed, masked=24, masked_correct=hits,
                         unmasked_errors=outside, ter_af=hits/256, direct=direct, generated=generated))
    return {"rows": rows}


def stage79(data):
    return {"rows": [r for r in data["rows"] if r["trial"] == 1]}


class PlotTest(unittest.TestCase):
    def setUp(self):
        self.data = sample()

    def test_two_level_averaging_and_differences(self):
        means, images, paired = chart.summarize(self.data)
        self.assertEqual((len(means), len(images), len(paired)), (32, 320, 240))
        self.assertEqual(images[6, None, 0, "psnr_raw"], 14)
        self.assertEqual(means[6, None, "psnr_raw"], 18.5)
        self.assertEqual(means[8, None, "psnr_raw"], 19.5)
        self.assertAlmostEqual(means[6, 20261124, "psnr_raw"], 18.2)
        self.assertAlmostEqual(means[6, 20261125, "psnr_raw"], 18.8)
        self.assertEqual(paired[8, 20261125, 7, "psnr_raw"], 1)
        self.assertEqual(paired[8, 20261124, 7, "psnr_raw"], -1)
        self.assertEqual(chart.directions(paired, 6, "psnr_raw"), (3, 3, 4))
        self.assertEqual(chart.directions(paired, 8, "lpips_normalized"), (3, 3, 4))
        self.assertEqual(chart.directions(paired, 8, "clip_clipped"), (0, 0, 10))
        self.data["rows"].reverse()
        self.assertEqual(chart.summarize(self.data), (means, images, paired))

    def test_token_rate_includes_unmasked_errors(self):
        means, _, _ = chart.summarize(self.data)
        for seed, n in [(None, 8), (20261124, 7), (20261125, 8), (20261126, 9)]:
            self.assertEqual(means[6, seed, "token_error_pct"], n*100/256)
        one = stage79(self.data)
        self.assertEqual(prior.summarize(one)[6, 20261124, "token_error_pct"], 6*100/256)
        legacy = deepcopy(one)
        for row in legacy["rows"]:
            del row["unmasked_errors"]
        self.assertEqual(prior.summarize(one), prior.summarize(legacy))
        self.assertEqual(ET.fromstring(prior.build_svg(one, "in-memory")).get("width"), "1920")
        one["rows"][0]["unmasked_errors"] = 0
        for module, data in [(prior, one), (chart, self.data)]:
            with self.assertRaises(ValueError):
                module.build_svg(data, "invalid")

    def test_no_mask_still_has_errors(self):
        for r in self.data["rows"]:
            r.update(masked=0, masked_correct=0, ter_af=0, unmasked_errors=r["before"],
                     after=r["before"], spoiled=0, repaired=0)
        for module, data in [(prior, stage79(self.data)), (chart, self.data)]:
            values = module.summarize(data)
            values = values if module is prior else values[0]
            for s in (6, 8):
                self.assertGreater(values[s, None, "token_error_pct"], 0)
                self.assertEqual(values[s, None, "token_error_pct"], values[s, 20261126, "token_error_pct"])

    def test_reject_incomplete_unmatched_or_invalid(self):
        for key, value in [("trial", 5), ("trial", True), ("seed", 20261127), ("image_index", -1),
                           ("snr_db", 7), ("before", 9), ("unmasked_errors", 0), ("repaired", 3),
                           ("masked_correct", 0), ("ter_af", .2), ("spoiled", -1), ("generated", None)]:
            with self.subTest(key=key, value=value):
                bad = deepcopy(self.data)
                bad["rows"][0][key] = value
                with self.assertRaises(ValueError):
                    chart.build_svg(bad, "invalid")
        for case in ("partial", "duplicate", "missed", "score", "nan", "control", "mask"):
            with self.subTest(case=case):
                bad = deepcopy(self.data)
                rows = bad["rows"]
                if case == "partial":
                    rows.pop()
                elif case == "duplicate":
                    rows[0] = rows[1]
                elif case == "missed":
                    del rows[0]["unmasked_errors"]
                elif case == "score":
                    del rows[-1]["generated"]["clip_clipped"]
                elif case == "nan":
                    rows[-1]["direct"]["lpips_normalized"] = float("nan")
                elif case == "control":
                    rows[-1]["direct"]["clip_clipped"] += .02
                else:
                    # A valid isolated row with a different CRC mask for the same reception.
                    r = rows[-1]
                    r.update(masked=r["masked"]+4, masked_correct=r["masked_correct"]+4,
                             ter_af=(r["masked_correct"]+4)/256)
                with self.assertRaises(ValueError):
                    chart.build_svg(bad, "invalid")

    def test_no_write_on_invalid_input(self):
        self.data["rows"].pop()
        for raw in [b'{"rows": [], "rows": []}', json.dumps(self.data).encode()]:
            with patch.object(Path, "read_bytes", return_value=raw), patch.object(Path, "write_bytes") as write:
                with self.assertRaises(ValueError):
                    chart.render()
                write.assert_not_called()

    def test_svg_all_paired_cells(self):
        raw = chart.build_svg(self.data, "in-memory")
        root = ET.fromstring(raw)
        self.assertEqual(root.get("viewBox"), "0 0 1920 1080")
        markers = root.findall(".//*[@class='paired-image']")
        self.assertEqual(len(markers), 240)
        self.assertEqual(len({m[0].text for m in markers}), 240)
        self.assertIn("均改善 3 张    均退化 3 张    其他 4 张", "".join(root.itertext()))
        self.assertEqual(raw, chart.build_svg(self.data, "in-memory"))


if __name__ == "__main__":
    unittest.main()
