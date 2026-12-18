"""Exercise the 3–5 block figure in memory. No model or local data files required."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import plot_stage81_trials012 as fig


def summary(xs):
    return {fig.METRIC: {"by_image": xs, "mean": sum(xs)/len(xs),
                         "ci95": [min(xs), max(xs)], "better_images": sum(x > 0 for x in xs)}}


def fixture(n=3):
    result = dict(stage=81, images=10, trials=list(range(n)), generation_seeds=fig.SEEDS,
                  generations=60*n, physical_receptions=20*n, complete_cases=60*n,
                  parent_public_sha256="a"*64, block_sha256={}, by_snr={})
    for s in fig.SNRS:
        points = [[(t-i)/(100 if s == "6" else 1000) for i in range(10)] for t in range(n)]
        means = [sum(row)/n for row in zip(*points)]
        result["by_snr"][s] = dict(
            frames=10*n, generated_rows=30*n, supplied_minus_absent=summary(means),
            supplied_minus_direct=summary([x+.02 for x in means]),
            paired_generated_minus_direct=summary([.02]*10),
            class_sensitivity=dict(by_trial={str(t): dict(paired=summary(values))
                                             for t, values in enumerate(points)}))
    return result


class TrialFigureTests(unittest.TestCase):
    def test_all_three_panel_sizes(self):
        for n, count in ((3, "三"), (4, "四"), (5, "五")):
            with self.subTest(n=n):
                data = fixture(n)
                xml = fig.draw(data)
                self.assertEqual(xml, fig.draw(data))
                root = ET.fromstring(xml)
                self.assertIn(count+"次接收", root.find("{*}title").text)
                self.assertIn(f"{20*n} 条接收记录　·　{60*n} 对结果", "".join(root.itertext()))
                self.assertEqual(len(root.findall(".//*[@class='trial']")), 20*n)
                self.assertEqual(len(root.findall(".//*[@class='average']")), 20)
                self.assertEqual(json.loads(root.find("{*}metadata").text)["trials"], list(range(n)))

    def test_legend_and_interval_positions(self):
        root = ET.fromstring(fig.draw(fixture()))
        labels = [x.text for x in root.findall("{*}text")]
        for _, title in fig.COMPARISONS:
            self.assertIn(title, labels)
        self.assertIn("[-0.08000, +0.01000]", labels)
        self.assertIn("[+0.02000, +0.02000]", labels)
        self.assertIn("三次均提高的图像    0 / 10", labels)
        self.assertIn("1 / 10", labels)

    def test_same_scale_and_centered_average(self):
        root = ET.fromstring(fig.draw(fixture(5)))
        zeroes = [root.find(f".//*[@id='snr{s}-image0-point0']") for s in fig.SNRS]
        self.assertAlmostEqual(float(zeroes[1].get("cx"))-float(zeroes[0].get("cx")), 928)
        mean = root.find(".//*[@id='snr6-image0-point5']/{*}title")
        self.assertIn("五次均值", mean.text)
        self.assertIn("+0.0200000", mean.text)

    def test_zero_or_one_sided_ranges(self):
        for points in ((0, 0), (-.034, -.27), (.034, .28), (-.03, .18)):
            ticks = fig.scale(points)
            self.assertIn(0, ticks)
            self.assertEqual(ticks, sorted(set(ticks)))
            self.assertLessEqual(ticks[0], min(points))
            self.assertGreaterEqual(ticks[-1], max(points))

    def test_missing_trial(self):
        data = fixture()
        data["by_snr"]["8"]["class_sensitivity"]["by_trial"].pop("2")
        with self.assertRaisesRegex(ValueError, "trial coverage"):
            fig.draw(data)

    def test_bad_identity(self):
        for data in [fixture(2), dict(fixture(), trials=[0, 2, 1]), dict(fixture(5), generations=180)]:
            with self.assertRaisesRegex(ValueError, "panel"):
                fig.draw(data)

    def test_wrong_direct_orientation(self):
        data = fixture()
        data["by_snr"]["6"]["paired_generated_minus_direct"] = summary([-.02]*10)
        with self.assertRaisesRegex(ValueError, "direct comparison"):
            fig.draw(data)

    def test_trial_mean_must_match(self):
        data = fixture()
        data["by_snr"]["8"]["class_sensitivity"]["by_trial"]["2"]["paired"] = summary([.05]*10)
        with self.assertRaisesRegex(ValueError, "trial means"):
            fig.draw(data)

    def test_bad_intervals(self):
        for ci in ([.12, -.13], [0, float("nan")]):
            data = fixture()
            data["by_snr"]["6"]["supplied_minus_absent"][fig.METRIC]["ci95"] = ci
            with self.assertRaisesRegex(ValueError, "image summary"):
                fig.draw(data)

    def test_uses_requested_block_count_and_protects_inputs(self):
        with patch.object(fig.prefix, "verify", side_effect=ValueError("missing receipt")) as verify:
            with self.assertRaisesRegex(ValueError, "SVG"):
                fig.render("runs", "stage81_plan.json")
            verify.assert_not_called()
            with self.assertRaisesRegex(ValueError, "missing receipt"):
                fig.render("runs", trials=5)
            verify.assert_called_once_with(Path("runs"), 5)


if __name__ == "__main__":
    unittest.main()
