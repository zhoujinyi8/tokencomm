"""In-memory tests of the Stage 86 tables and SVG, without image assets."""
from copy import deepcopy
import csv
import io
import json
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

import analyze_stage86 as analysis
import report_stage86 as report


def panels(count):
    # Follow-ups have equal and opposite shifts at the two SNRs.
    grids = {}
    for t in range(count+1):
        grids[t] = {}
        for s in (6, 8):
            g = np.zeros((40, 10, 4))
            g[:, :, 0] = np.arange(10)/256
            g[:, :, 1] = 19+t+np.arange(10)/10
            g[:, :, 2] = .2+np.arange(40)[:, None]/1000
            g[:, :, 3] = .5+np.arange(10)/100
            g[:, 5:8, 3] = g[:, 2:5, 3] + ((.01*t if t else -.10) * (1 if s == 6 else -1))
            g[:, 0, :] = [0., 24., .1, .8]
            grids[t][s] = g
    return grids


def measurements(t):
    missed = 2 if t == 2 else 0
    return dict(fresh_cases=480, empty_crc_passthrough=0, probe_999_exact=2, decoding_calls=482,
                reported_dropped_steps=2000, reported_conditioned_steps=2000, probe_steps=64,
                transformer_calls=4064, crc_missed_input_ids=missed, retained_unmasked_errors=6*missed)


class Reports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A small deterministic resampling matrix suffices for format tests.
        # The numerical analysis module has its own full bootstrap checks.
        small = np.tile(np.arange(40), (10, 1))
        stub = patch.object(analysis, "_draws", return_value=small)
        stub.start()
        cls.addClassCleanup(stub.stop)
        cls.inputs, cls.stats, cls.docs = {}, {}, {}
        for n in (1, 4):
            g = panels(n)
            stats = analysis.aggregate(g)
            stats["execution"] = {str(t): measurements(t) for t in stats["trials"]}
            cls.inputs[n], cls.stats[n], cls.docs[n] = g, stats, report.artifacts(stats, g)

    def doc(self, n, suffix):
        return self.docs[n][f"TokCom_stage86_t{n}_{suffix}"]

    def test_reproducible_bytes(self):
        obj = json.loads(json.dumps(self.stats[1], sort_keys=True))
        rows = dict(reversed(list(self.inputs[1].items())))
        self.assertEqual(report.artifacts(obj, rows), self.docs[1])
        self.assertTrue(all(isinstance(v, bytes) and 0 < len(v) < 800_000 for v in self.docs[4].values()))
        self.assertEqual(len(self.docs[4]), 3)
        self.assertFalse(any(b"\r" in v for v in self.docs[4].values()))

    def test_csv_uses_real_coordinates(self):
        for n in (1, 4):
            data = self.doc(n, "pairs.csv")
            self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
            rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
            keys = set()
            self.assertEqual(len(rows), 240*(n+1))
            self.assertEqual(sum(int(r["is_followup"]) for r in rows), 240*n)
            for r in rows:
                t, s, i, z = map(int, (r["trial"], r["snr_db"], r["image_index"], r["seed"]))
                keys.add((t,s,i,z))
                self.assertEqual(int(r["is_followup"]), int(t>0))
                self.assertEqual(int(r["local_label"]), i % 10)
                self.assertEqual(int(r["imagenet_id"]), report.LABELS[i % 10])
                j = report.SEEDS.index(z)
                expected = self.inputs[n][t][s][i, [0,1,2+j,5+j,8,9]].ravel().tolist()
                self.assertEqual([float(r[a+"_"+m]) for a in report.ARMS for m in report.NAMES], expected)
                self.assertEqual(float(r["clip_class_effect"]), expected[15]-expected[11])
            self.assertEqual(len(keys), len(rows))

    def test_separates_initial_draw(self):
        body = self.doc(1,"results.md").decode()
        self.assertIn("中期结果", body)
        self.assertIn("240/960", body)
        self.assertIn("暂不可估", body)
        self.assertIn("| 6 dB | +0.01000 [", body)
        self.assertIn("| 8 dB | -0.01000 [", body)
        self.assertIn("| 6 dB | -0.10000 | +0.01000 | +0.11000 [", body)
        self.assertIn("| -0.04500 |", body)
        self.assertIn("**-0.02000 [", body)
        for k in self.docs[1]:
            if not k.endswith(".md"):
                self.assertIn("("+k+")",body)

    def test_complete_report(self):
        body = self.doc(4,"results.md").decode()
        self.assertIn("完整结果",body)
        self.assertIn("| 合计 | 400 | 1,200 | 2,400 | 800 |",body)
        self.assertIn("960/960",body)
        self.assertIn("1,920/1,920",body)
        self.assertIn("532,480",body)
        self.assertIn("共 2 个 ID",body)
        self.assertIn("| 6 dB | +0.02500 [",body)
        self.assertNotIn("暂不可估",body)

    def test_correct_svg(self):
        for n in (1,4):
            fig = ET.fromstring(self.doc(n, "results.svg"))
            self.assertEqual(fig.attrib["viewBox"], "0 0 1540 1020")
            txt = [node.text for node in fig.findall(".//{*}text")]
            self.assertNotIn("试次 0", txt)
            for z in report.SEEDS:
                self.assertIn(f"种子 {z}",txt)
            for trial in range(1,n+1):
                self.assertIn(f"试次 {trial}",txt)
            self.assertIn("+0.01000" if n == 1 else "+0.02500",txt)
            self.assertFalse(fig.findall(".//{*}image"))
            self.assertFalse(fig.findall(".//{*}script"))
            self.assertTrue(all(0 <= float(x.attrib["x"]) < 1540 and 0 <= float(x.attrib["y"]) < 1020
                                for x in fig.findall(".//{*}text")))

    def test_no_execution_data(self):
        obj = deepcopy(self.stats[1])
        del obj["execution"]
        output = report.artifacts(obj,self.inputs[1])
        body = output["TokCom_stage86_t1_results.md"].decode()
        self.assertNotIn("调用总数", body)
        self.assertIn("中期结果",body)

    def test_reject_inconsistent_counts(self):
        for name in ("decoding_calls", "probe_999_exact", "retained_unmasked_errors",
                     "transformer_calls", "reported_dropped_steps", "fresh_cases"):
            stats = deepcopy(self.stats[1])
            stats["execution"]["1"][name] += 1
            with self.subTest(field=name), self.assertRaises(ValueError):
                report.artifacts(stats,self.inputs[1])

    def test_reject_unverified_execution(self):
        obj = deepcopy(self.stats[1])
        obj["execution"]["2"] = measurements(2)
        with self.assertRaises(ValueError):
            report.artifacts(obj,self.inputs[1])

    def test_reject_unrelated_summary(self):
        obj = deepcopy(self.stats[1])
        obj["additional"]["by_snr"]["6"]["effects"]["class_effect"]["clip_clipped"]["mean"] += .01
        with self.assertRaises(ValueError):
            report.artifacts(obj, self.inputs[1])
        with self.assertRaises(ValueError):
            report.artifacts(self.stats[4], self.inputs[1])

    def test_reject_incomplete_grid(self):
        g = deepcopy(self.inputs[1])
        del g[1][8]
        with self.assertRaises(ValueError):
            report.artifacts(self.stats[1],g)
        g = deepcopy(self.inputs[1])
        g[1][6][0,0,1] = np.nan
        with self.assertRaises(ValueError):
            report.artifacts(self.stats[1],g)


if __name__ == "__main__":
    unittest.main()
