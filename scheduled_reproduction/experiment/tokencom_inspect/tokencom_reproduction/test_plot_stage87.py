"""Standalone synthetic SVG checks independent of neural model assets."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import analyze_stage87 as a
import plot_stage87 as plot
from test_stage87_analysis import trial

NS = "{http://www.w3.org/2000/svg}"


def example(n=40, through=1):
    rows = a.normalize([trial(t, n) for t in a.TRIALS[:through]])
    # Exact 20,000-draw intervals are checked separately in test_stage87_analysis.
    with patch.object(a, "DRAWS", 60):
        return rows, a.summarize(rows)


def labels(raw):
    return [x.text for x in ET.fromstring(raw).iter(NS+"text")]


class PlotTest(unittest.TestCase):
    def test_standalone_and_deterministic(self):
        rows, summary = example()
        raw = plot.render(rows, summary)
        self.assertEqual(raw, plot.render(rows, summary))
        root = ET.fromstring(raw)
        self.assertEqual(root.get("role"), "img")
        self.assertTrue(root.findtext(NS+"title"))
        self.assertTrue(root.findtext(NS+"desc"))
        self.assertNotIn(b"href=", raw)
        self.assertNotIn(b"<script", raw)
        self.assertEqual(len(root.findall(NS+"circle")), 6)

    def test_ten_images_omit_intervals(self):
        text = labels(plot.render(*example(10)))
        self.assertEqual(text.count("不估计"), 6)
        self.assertNotIn("95%", " ".join(text))
        self.assertIn("20 个接收帧，60 组配对", " ".join(text))
        self.assertIn("10/10", text)
        self.assertIn("0/10", text)

    def test_intervals_and_orientation(self):
        rows, summary = example(20)
        raw = plot.render(rows, summary)
        dots = ET.fromstring(raw).findall(NS+"circle")
        self.assertLess(float(dots[0].get("cx")), 634)
        self.assertGreater(float(dots[1].get("cx")), 634)
        text = labels(raw)
        self.assertIn("95% 区间", text)
        self.assertEqual(sum(x.startswith("[") for x in text), 6)
        self.assertIn("20/20", text)
        self.assertIn("0/20", text)

    def test_reference_is_separate(self):
        four = plot.render(*example(40, 4))
        five = plot.render(*example(40, 5))
        self.assertNotIn("+0.37500", labels(four))
        self.assertEqual(labels(five).count("LPIPS  +0.37500"), 2)
        self.assertIn("320 个接收帧，960 组配对", " ".join(labels(five)))
        for tag in ("circle", "line"):
            a4, a5 = (ET.fromstring(raw).findall(NS+tag) for raw in (four, five))
            self.assertEqual([x.attrib for x in a4 if float(x.get("y1", 0)) < 1300],
                             [x.attrib for x in a5 if float(x.get("y1", 0)) < 1300])

    def test_raw_and_residual_ter_not_demo_hit_rate(self):
        text = labels(plot.render(*example(10)))
        self.assertEqual(text.count("1.172%"), 2)
        self.assertEqual(text.count("1.562%"), 2)
        self.assertEqual(text.count("0.781%"), 2)
        self.assertIn("−0.781", text)
        self.assertNotIn("4.688%", text)

    def test_spoil_rate_counts_only_selected_intact_positions(self):
        text = labels(plot.render(*example(40, 4)))
        self.assertIn("15.37%", text)  # two errors bypassed CRC in one 6 dB frame
        self.assertIn("15.38%", text)
        self.assertEqual(text.count("20.00%"), 2)

    def test_zero_denominator(self):
        doc = trial(1, 10)
        for row in doc["rows"]:
            row.update(before=8)
            row["oracle"].update(repaired=2, spoiled=0, after=6, ter_af=2/256)
            row["crc"].update(after=9, ter_af=7/256)
        rows = a.normalize([doc])
        text = labels(plot.render(rows, a.summarize(rows)))
        self.assertEqual(text.count("无可误改位置"), 2)

    def test_axis_and_rounded_zero(self):
        for value in (0, 1e-8, 0.035, 0.66, 2.0, 95, 100):
            self.assertGreater(plot.axis_limit((-value, 0, value), 5), value)
        self.assertEqual(plot.signed(-1e-9, 5), "0.00000")
        self.assertEqual(plot.signed(-0.1, 3), "−0.100")

    def test_degenerate_zero_differences_centered(self):
        doc = trial(1, 10)
        for row in doc["rows"]:
            row["oracle"] = row["crc"].copy()
        rows = a.normalize([doc])
        root = ET.fromstring(plot.render(rows, a.summarize(rows)))
        self.assertTrue(all(float(dot.get("cx")) == 634 for dot in root.findall(NS+"circle")))

    def test_geometry(self):
        for n, count in ((10, 1), (20, 1), (30, 1), (40, 4), (40, 5)):
            root = ET.fromstring(plot.render(*example(n, count)))
            width, height = int(root.get("width")), int(root.get("height"))
            for box in root.findall(NS+"rect"):
                x, y, w, h = [float(box.get(k)) for k in ("x", "y", "width", "height")]
                self.assertGreaterEqual(min(x, y, w, h), 0)
                self.assertLessEqual(x+w, width)
                self.assertLessEqual(y+h, height)
            for line in root.findall(NS+"line"):
                self.assertIsNone(line.get("stroke-dasharray"))
                for idx in ("1", "2"):
                    self.assertTrue(0 <= float(line.get("x"+idx)) <= width)
                    self.assertTrue(0 <= float(line.get("y"+idx)) <= height)

    def test_estimated_text_boxes(self):
        for n, count in ((10, 1), (40, 5)):
            root = ET.fromstring(plot.render(*example(n, count)))
            boxes = []
            for tag in root.findall(NS+"text"):
                size = float(tag.get("font-size"))
                x, y = float(tag.get("x")), float(tag.get("y"))
                span = size*sum(1 if unicodedata.east_asian_width(c) in ("W", "F")
                                else 0.35 if c in " .,[]/" else 0.65 for c in tag.text)
                left = x - span*{"start": 0, "middle": 0.5, "end": 1}[tag.get("text-anchor")]
                right = left+span
                top, bottom = y-size, y+0.22*size
                self.assertTrue(0 <= left < right <= 1600 and 0 <= top < bottom <= int(root.get("height")), tag.text)
                for l, r, t, b, label in boxes:
                    self.assertFalse(max(t, top) < min(b, bottom) and max(l, left) < min(r, right),
                                     (tag.text, label))
                boxes.append((left, right, top, bottom, tag.text))

    def test_cli_replay_and_conflict(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            raw = b"synthetic plan"
            (root/"stage87_analysis_plan.json").write_bytes(raw)
            (root/"stage87_t1_paired.json").write_text(json.dumps(trial(1, 10)), encoding="utf-8")
            args = ["plot", "--evidence", folder, "--through", "1", "--out", folder]
            with patch.object(a, "PLAN", sha256(raw).hexdigest()), patch("sys.argv", args), redirect_stdout(StringIO()):
                plot.main()
                path = root/"TokCom_stage87_n1_results.svg"
                first = path.read_bytes()
                plot.main()
                self.assertEqual(path.read_bytes(), first)
                path.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "does not match"):
                    plot.main()
                self.assertEqual(path.read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()
