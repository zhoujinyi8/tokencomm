"""Standard-library, in-memory tests for the public paired CMI plot."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import plot_stage81_cmi as chart


def packed(*positions):
    return f"{sum(1 << (255-i) for i in positions):064x}"


def sample():
    """One error at position 255 persists outside the mask in both arms."""
    yes, no = ({"stage": s, "rows": [], "signals": {}} for s in (80, 81))
    for s, i, trial, (j, seed) in product((6, 8), range(10), range(5),
                                         enumerate((20261124, 20261125, 20261126))):
        stem = f"snr{0 if s == 6 else 4}_image{i:02d}_trial{trial}"
        for arm in (yes, no):
            arm["signals"][stem] = dict(mask=packed(0, 1, 2, 3, 4), before=packed(0, 2, 255))
        direct = dict(psnr_raw=15+i+s/2+trial/2, lpips_normalized=.25, clip_clipped=.75)
        common = dict(snr_db=s, image_index=i, trial=trial, seed=seed, masked=5,
                      before=3, unmasked_errors=1, direct=direct)
        psnr = direct["psnr_raw"] + .5 + j/4
        d = 1 if i < 6 else -1 if i < 9 else 0
        no["rows"].append(dict(deepcopy(common), after=4, after_bits=packed(0, 2, 3, 255),
                               repaired=0, spoiled=1, masked_correct=2, ter_af=2/256,
                               changed_vs_cmi_bits=packed(0, 1, 2, 3),
                               generated=dict(psnr_raw=psnr, lpips_normalized=.25, clip_clipped=.75)))
        yes["rows"].append(dict(common, after=3, after_bits=packed(1, 2, 255),
                                repaired=1, spoiled=1, masked_correct=3, ter_af=3/256,
                                generated=dict(psnr_raw=psnr+d, lpips_normalized=.25-d/64,
                                               clip_clipped=.75)))
    return yes, no


class TestCMIPlot(unittest.TestCase):
    def setUp(self):
        self.yes, self.no = sample()

    def test_msb_order_and_unmasked_error(self):
        self.assertEqual(packed(0, 255), "8"+"0"*62+"1")
        self.assertEqual(chart.bits(packed(0)), 1 << 255)
        self.assertEqual(chart.bits(packed(255)), 1)
        means, _, _, effects, totals = chart.summarize(self.yes, self.no)
        self.assertEqual(means[6, "direct", "ter_pct"], 300/256)
        self.assertEqual(means[6, "without", "ter_pct"], 400/256)
        self.assertEqual(means[6, "with", "ter_pct"], 300/256)
        for s in (6, 8):
            self.assertEqual(effects[s, "ter_pct"], -100/256)
            self.assertEqual(totals[s], dict(changed=600, repaired=300, spoiled=150, both_wrong=150))

    def test_equal_images_and_paired_signs(self):
        result = chart.summarize(self.yes, self.no)
        means, images, paired, effects, _ = result
        self.assertEqual([len(z) for z in result], [24, 240, 80, 8, 2])
        self.assertEqual(means[6, "direct", "psnr_raw"], 23.5)
        self.assertEqual(means[8, "direct", "psnr_raw"], 24.5)
        self.assertEqual(means[6, "without", "psnr_raw"], 24.25)
        self.assertAlmostEqual(means[6, "with", "psnr_raw"], 24.55)
        self.assertEqual(images[6, 0, "with", "psnr_raw"], 20.75)
        self.assertEqual(paired[8, 8, "psnr_raw"], -1)
        self.assertEqual(paired[8, 9, "psnr_raw"], 0)
        self.assertAlmostEqual(effects[8, "psnr_raw"], .3)
        self.assertAlmostEqual(effects[8, "lpips_normalized"], -.3/64)
        self.assertEqual(effects[6, "clip_clipped"], 0)
        self.no["rows"].reverse()
        self.assertEqual(result, chart.summarize(self.yes, self.no))
        del self.no["signals"]
        self.assertEqual(result, chart.summarize(self.yes, self.no))

    def test_wrong_to_wrong_change_is_optional(self):
        self.no["rows"][0]["changed_vs_cmi_bits"] = packed(0, 1, 3)
        summary = chart.summarize(self.yes, self.no)
        self.assertEqual(summary[-1][6]["both_wrong"], 149)
        self.assertEqual(summary[-1][6]["changed"], 599)
        self.assertEqual(summary[-2][6, "ter_pct"], -100/256)

    def test_reject_invalid_masks_and_coordinate_sets(self):
        for case, key, value in [
            ("not hexadecimal", "changed_vs_cmi_bits", "g"*64),
            ("too short", "changed_vs_cmi_bits", "0"*63),
            ("missed repair", "changed_vs_cmi_bits", packed(0, 1, 2)),
            ("changed unmasked ID", "changed_vs_cmi_bits", packed(0, 1, 2, 3, 255)),
            ("both correct", "changed_vs_cmi_bits", packed(0, 1, 2, 3, 4)),
            ("incorrect count", "after", 3),
            ("missing outside error", "unmasked_errors", 0),
            ("changed outside correctness", "after_bits", packed(0, 2, 3, 254)),
            ("incorrect masked hits", "ter_af", 0),
            ("trial out of range", "trial", 5),
            ("bool trial", "trial", False),
            ("wrong seed", "seed", 20261123),
            ("unexpected SNR", "snr_db", 7),
        ]:
            with self.subTest(case=case):
                broken = deepcopy(self.no)
                broken["rows"][0][key] = value
                with self.assertRaises(ValueError):
                    chart.build_svg(self.yes, broken, {})

    def test_reject_unmatched_arms(self):
        with self.assertRaises(ValueError):
            chart.validate(self.no, self.yes)
        for case in ("duplicate", "partial", "score", "nan", "direct", "mask", "missing"):
            with self.subTest(case=case):
                broken = deepcopy(self.no)
                rows = broken["rows"]
                if case == "duplicate":
                    rows[1] = rows[0]
                elif case == "partial":
                    rows.pop()
                elif case == "score":
                    del rows[-1]["generated"]["psnr_raw"]
                elif case == "nan":
                    rows[1]["generated"]["clip_clipped"] = float("nan")
                elif case == "direct":
                    rows[-1]["direct"]["lpips_normalized"] += .1
                elif case == "mask":
                    broken["signals"]["snr4_image09_trial4"]["mask"] = packed(1, 2)
                else:
                    del rows[1]["changed_vs_cmi_bits"]
                with self.assertRaises(ValueError):
                    chart.validate(self.yes, broken)

    def test_invalid_inputs_write_nothing(self):
        self.no["rows"].pop()
        for raw in (json.dumps(self.no).encode(), b'{"rows": [], "rows": []}'):
            with patch.object(Path, "read_bytes", side_effect=[json.dumps(self.yes).encode(), raw]), \
                    patch.object(Path, "write_bytes") as write:
                with self.assertRaises(ValueError):
                    chart.render()
                write.assert_not_called()

    def test_zero_scale_and_svg_markers(self):
        self.assertGreater(chart.axis([0]*20, 5), 0)
        svg = chart.build_svg(self.yes, self.no, {})
        self.assertEqual(svg, chart.build_svg(self.yes, self.no, {}))
        root = ET.fromstring(svg)
        self.assertEqual(root.get("viewBox"), "0 0 1920 1080")
        points = root.findall(".//*[@class='paired-image']")
        self.assertEqual(len(points), 80)
        self.assertEqual(len({p[0].text for p in points}), 80)
        for offset, (good, bad, tie) in enumerate(((20, 0, 0), (12, 6, 2), (12, 6, 2), (0, 0, 20))):
            fills = [p.get("fill") for p in points[20*offset:20*(offset+1)]]
            self.assertEqual([fills.count(c) for c in (chart.GOOD, chart.BAD, "white")], [good, bad, tie])


if __name__ == "__main__":
    unittest.main()
