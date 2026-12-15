"""Checks for reference reuse, masked edits, integrity and complete trial sizes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import score_stage86 as v


class TestScore(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        remote = patch.object(v, "SCORES", Path(tmp.name))
        remote.start()
        self.addCleanup(remote.stop)
        x = np.arange(256, dtype="<i4")
        h = SimpleNamespace(rx=x, tx=x.copy(), mask=x<4)
        h.tx[7] = 4
        self.h = h
        self.sources = {0: {"source_sha256": "1"*64}}
        self.score = dict(psnr_raw=20., lpips_normalized=.2, clip_clipped=.75, pixel_sha256="8"*64)
        self.cache = {(0, v.ids_hash(x)): self.score}
        self.args = ("case", 0, h, h.rx, "generated", ["a"*64])

    def evaluator(self, readonly=False):
        return v.Evaluator({}, self.sources, self.cache, "1"*64, readonly)

    def test_direct_reuse_and_crc_miss(self):
        with patch.object(v.metric, "Models", side_effect=AssertionError("direct must use cache")):
            pin = self.evaluator().evaluate(*self.args)
            self.assertEqual(pin, self.evaluator(True).evaluate(*self.args))
            row = json.loads((v.SCORES/"case.json").read_bytes())
            self.assertEqual(row["errors"],1)
            self.assertEqual(row["score"], self.score)

    def test_disallow_unflagged_repair(self):
        with self.assertRaisesRegex(ValueError, "outside CRC"):
            self.evaluator().evaluate("leak",0,self.h,self.h.tx,"unanimous",["a"*64]*4)

    def test_reject_parent_change(self):
        self.evaluator().evaluate(*self.args)
        with self.assertRaisesRegex(ValueError, "existing receipt"):
            self.evaluator(True).evaluate(*self.args[:-1], ["2"*64])

    def test_missing_score(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.evaluator(True).evaluate(*self.args)

    def test_hash_conflict(self):
        self.evaluator().evaluate(*self.args)
        obj = self.evaluator(True)
        obj.lookup[(0,v.ids_hash(self.h.rx))] = dict(self.score, psnr_raw=0.)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            obj.evaluate(*self.args)

    def test_grid(self):
        grid = [dict(key=f"{f}-{m}-{z}",stem=str(f),trial=1,class_mode=m)
                for f in range(80) for m in [0,1] for z in v.SEEDS]
        self.assertEqual(len(v.trial_jobs(grid,1)[1]),640)
        for rows in [grid[:-1],grid[:-1]+grid[:1]]:
            with self.assertRaisesRegex(ValueError, "trial size"):
                v.trial_jobs(rows,1)


if __name__ == "__main__":
    unittest.main()
