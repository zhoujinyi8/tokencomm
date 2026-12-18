"""In-memory tests only. No experiment, model, NumPy or fixture files required."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import plot_stage81_prefix as chart


def encode(data):
    return json.dumps(data, separators=(",", ":")).encode("utf-8")


def packed(*positions):
    return f"{sum(1 << (255-i) for i in positions):064x}"


def synthetic():
    """Two arms, one persistent unmasked error, two distinct CLIP deltas."""
    panels = []
    for stage, trials in [(80, list(range(5))), (81, [0]), (81, [1])]:
        x = dict(stage=stage, seeds=list(chart.SEEDS), trials=trials, signals={}, rows=[],
                 plan_sha256=("a" if stage == 80 else "b")*64)
        for s, i, t, (j, seed) in product((6, 8), range(10), trials, enumerate(chart.SEEDS)):
            stem = f"snr{0 if s == 6 else 4}_image{i:02d}_trial{t}"
            x["signals"][stem] = dict(mask=packed(0, 1, 2, 3), before=packed(0, 255))
            ref = dict(psnr_raw=15+i+t, lpips_normalized=.25, clip_clipped=.5)
            r = dict(key=f"{stem}_seed{seed}", snr_db=float(s), image_index=i, trial=t, seed=seed,
                     masked=4, before=2, unmasked_errors=1, direct=ref, steps=15)
            # Unselected stage 80 trials deliberately have different scores.
            delta = (.03125 if t == 0 else -.015625 if t == 1 else .25)*(1 if i < 7 else -1)
            if s == 8:
                delta *= -1
            baseline = .625+j/64
            if stage == 80:
                r.update(after_bits=packed(1, 255), after=2, repaired=1, spoiled=1,
                         masked_correct=3, ter_af=3/256,
                         generated=dict(psnr_raw=16+i+t+j, lpips_normalized=.125, clip_clipped=baseline+delta))
            else:
                r.update(after_bits=packed(0, 1, 2, 255), after=4, repaired=0, spoiled=2,
                         masked_correct=1, ter_af=1/256, changed_vs_cmi_bits=packed(0, 1, 2),
                         dummy_label=0, dropped_steps=15,
                         generated=dict(psnr_raw=15+i+t+j, lpips_normalized=.25, clip_clipped=baseline))
                if t == 1:
                    r["probe_999_exact"] = True if (i, j) == (0, 0) else None
            x["rows"].append(r)
        if stage == 81:
            x["stage80_public_sha256"] = sha256(encode(panels[0])).hexdigest()
        panels.append(x)
    return panels


class PrefixPlotTest(unittest.TestCase):
    def setUp(self):
        self.data = synthetic()
        self.hashes = {name: sha256(encode(data)).hexdigest() for name, data in zip(chart.INPUTS, self.data)}

    def summarize(self, data=None):
        return chart.summarize(*(self.data if data is None else data), self.hashes[chart.INPUTS[0]])

    def test_balanced_seed_trial_and_image_means(self):
        images, summary, means = self.summarize()
        self.assertEqual((len(images), len(summary), len(means)), (80, 8, 2))
        self.assertEqual(images[6, 0, chart.CLIP]["trials"], (.03125, -.015625))
        self.assertEqual(images[6, 0, chart.CLIP]["paired"], .0078125)
        self.assertEqual(images[8, 9, chart.CLIP]["paired"], .0078125)
        self.assertEqual(means[6], (.0125, -.00625, .003125))
        self.assertEqual(means[8], (-.0125, .00625, -.003125))
        self.assertEqual(summary[6, chart.CLIP]["improved"], 7)
        self.assertEqual(summary[8, chart.CLIP]["improved"], 3)
        self.assertEqual(summary[8, "psnr_raw"], dict(direct=20, without=21, with_class=22,
                                                       paired=1, improved=10))
        self.assertEqual(summary[6, "ter_pct"], dict(direct=200/256, without=400/256,
                                                      with_class=200/256, paired=-200/256, improved=10))
        self.assertEqual(summary[8, "lpips_normalized"]["improved"], 10)
        self.assertEqual(summary[6, "lpips_normalized"]["paired"], -.125)
        self.data[1]["rows"].reverse()
        self.assertEqual(self.summarize(), (images, summary, means))

    def test_missing_coordinate_and_mismatched_arms(self):
        for case in ("partial", "duplicate", "wrong_trial", "off_seed", "key", "masks", "direct",
                     "nan", "missing_score", "bad_pin", "bad_plan", "outside", "after", "changed", "counts"):
            with self.subTest(case=case):
                broken = deepcopy(self.data)
                p = broken[1]
                row = p["rows"][0]
                if case == "partial":
                    p["rows"].pop()
                elif case == "duplicate":
                    p["rows"][1] = row
                elif case == "wrong_trial":
                    row["trial"] = 1
                elif case == "off_seed":
                    row["seed"] = 7
                elif case == "key":
                    row["key"] = "other"
                elif case == "masks":
                    p["signals"]["snr0_image00_trial0"]["mask"] = packed(0, 1, 2, 4)
                elif case == "direct":
                    row["direct"]["psnr_raw"] += .01
                elif case == "nan":
                    row["generated"][chart.CLIP] = float("nan")
                elif case == "missing_score":
                    del row["generated"]["psnr_raw"]
                elif case == "bad_pin":
                    p["stage80_public_sha256"] = "c"*64
                elif case == "bad_plan":
                    p["plan_sha256"] = "d"*64
                elif case == "outside":
                    row["unmasked_errors"] = 0
                elif case == "after":
                    row["after_bits"] = packed(0, 1, 2, 254)
                elif case == "changed":
                    row["changed_vs_cmi_bits"] = packed(0, 1, 2, 255)
                else:
                    row["masked_correct"] = 0
                with self.assertRaises(ValueError):
                    self.summarize(broken)

    def test_probe_roles_and_dropout(self):
        # Trial zero may omit the probe field or use JSON null.
        self.data[1]["rows"][0]["probe_999_exact"] = None
        self.summarize()
        for arm, field, value in ((1, "probe_999_exact", True), (2, "probe_999_exact", None),
                                  (1, "dummy_label", 999), (2, "dropped_steps", 14)):
            with self.subTest(arm=arm, field=field):
                broken = deepcopy(self.data)
                broken[arm]["rows"][0][field] = value
                with self.assertRaises(ValueError):
                    self.summarize(broken)

    def test_svg_marks_and_ties(self):
        xml = chart.build_svg(*self.data, self.hashes)
        self.assertEqual(xml, chart.build_svg(*self.data, self.hashes))
        root = ET.fromstring(xml)
        self.assertEqual(root.get("viewBox"), "0 0 1920 1080")
        pts = root.findall(".//*[@class='paired-clip']")
        self.assertEqual(len(pts), 60)
        self.assertEqual(len({p[0].text for p in pts}), 60)
        for r in self.data[0]["rows"]:
            r["generated"][chart.CLIP] = .625+chart.SEEDS.index(r["seed"])/64
        self.hashes[chart.INPUTS[0]] = sha256(encode(self.data[0])).hexdigest()
        for p in self.data[1:]:
            p["stage80_public_sha256"] = self.hashes[chart.INPUTS[0]]
        self.assertEqual(self.summarize()[1][6, chart.CLIP]["improved"], 0)
        self.assertTrue(ET.fromstring(chart.build_svg(*self.data, self.hashes)).tag.endswith("svg"))
        self.assertIn(0, chart.axis([0, 0]))

    def test_reader_and_output_only_in_memory(self):
        raw = [encode(p) for p in self.data]
        with patch.object(Path, "read_bytes", side_effect=raw), patch.object(Path, "mkdir"), \
                patch.object(Path, "write_bytes") as write:
            chart.render("fake-evidence", "mock.svg")
            write.assert_called_once_with(chart.build_svg(*self.data, self.hashes))
        for bad in (raw[0]+b" ", b'{"stage":80,"stage":80}'):
            with patch.object(Path, "read_bytes", side_effect=[bad, *raw[1:]]), \
                    patch.object(Path, "write_bytes") as write:
                with self.assertRaises(ValueError):
                    chart.render("fake-evidence", "mock.svg")
                write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
