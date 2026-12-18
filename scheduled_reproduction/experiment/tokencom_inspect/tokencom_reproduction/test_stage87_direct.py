"""Synthetic fixtures only. No model or development outputs required."""
import unittest
import report_stage87_direct as d


def samples():
    rows, records = [], {}
    for i in range(10):
        for db in (6,8):
            stem = f"im{i:02d}_db{db}_t1"
            common = dict(stem=stem, trial=1, snr_db=db, image_index=i, phy_sha256="a"*64)
            base = dict(lpips_normalized=0.4, clip_clipped=0.6, psnr_raw=15.0)
            records[stem] = dict(common, role="direct", score=base, errors=6)
            for index,z in enumerate(d.SEEDS):
                rows.append(dict(common, seed=z, before=6, crc=dict(base,after=7),
                                 oracle=dict(base, after=4, lpips_normalized=0.2+0.1*index)))
    return rows,records


class DirectTest(unittest.TestCase):
    def setUp(self):
        self.rows,self.records=samples()

    def run_comparison(self):
        return d.comparison(self.rows,self.records,(1,))

    def test_frame_average(self):
        n,vals,diff,blocks = self.run_comparison()
        self.assertEqual(n,10)
        self.assertEqual(len(blocks),6)
        self.assertEqual(vals[6,"residual_ter","direct"],[6/256]*10)
        self.assertAlmostEqual(diff[8,"lpips_normalized","oracle"][3],-0.1)
        self.assertEqual(diff[6,"residual_ter","oracle"][0],-2/256)
        self.assertAlmostEqual(blocks[6,1,d.SEEDS[0]][1],-0.2)

    def test_reject_mismatched_reception(self):
        self.rows[0]["phy_sha256"]="b"*64
        self.assertRaises(ValueError,self.run_comparison)

    def test_reject_wrong_direct(self):
        self.records[self.rows[0]["stem"]]["errors"]=3
        self.assertRaises(ValueError,self.run_comparison)

    def test_seed_missing(self):
        self.rows.pop()
        self.assertRaises(ValueError,self.run_comparison)

    def test_seed_repeated(self):
        self.rows.append(dict(self.rows[0]))
        self.assertRaises(ValueError,self.run_comparison)

    def test_small_panel(self):
        report=d.render(self.rows,self.records,(1,)).decode()
        self.assertIn("10/10",report)
        self.assertIn("未估计区间",report)
        self.assertNotIn("95%",report)

    def test_excludes_seen_draw(self):
        original=self.run_comparison()
        self.rows.append(dict(trial=0))
        self.assertEqual(original,self.run_comparison())


if __name__=="__main__":
    unittest.main()
