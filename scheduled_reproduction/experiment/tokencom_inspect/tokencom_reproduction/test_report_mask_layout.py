"""Small synthetic invariants for the layout report. No source tokens required."""
import unittest
from itertools import product

import report_mask_layout as report


def sample():
    return dict(layout="fixed_continuous", rx_sha256="c"*64, symbols=1632, bit_errors=2,
                before_bits=f"{1:064x}", crc_bits="0"*64,
                oracle_bits=f"{sum(1<<(64*i) for i in range(4)):064x}")


class LayoutCounts(unittest.TestCase):
    def test_missed(self):
        self.assertEqual(report.counts(sample()),(1,2,1,0,1))

    def test_intact_flag(self):
        row=sample()
        row.update(before_bits="0"*64,bit_errors=0,crc_bits=row["oracle_bits"],oracle_bits="0"*64)
        self.assertEqual(report.counts(row),(0,0,0,1,0))

    def test_budgets(self):
        self.assertRaises(ValueError,report.counts,dict(sample(),symbols=1664))
        self.assertRaises(ValueError,report.counts,dict(sample(),layout="fixed_padded"))

    def test_payload_bits(self):
        for x in (True,0,11):
            self.assertRaises(ValueError,report.counts,dict(sample(),bit_errors=x))

    def test_fixed_positions(self):
        for field in ("crc_bits","oracle_bits"):
            self.assertRaises(ValueError,report.counts,dict(sample(),**{field:f"{15:064x}"}))

    def test_errors_inside_damage(self):
        self.assertRaises(ValueError,report.counts,dict(sample(),before_bits=f"{2:064x}"))

    def test_exclude_seen_draw(self):
        def grid(a):
            return {(t,d,i,k): (a if not t else k,0,0,0,0)
                    for t,d,i,k in product(report.TRIALS,report.DB,range(40),range(4))}
        diff=report.columns(grid(90))
        self.assertEqual(diff,report.columns(grid(3)))
        self.assertEqual(diff[6,3,0],[300/256]*40)
        self.assertEqual(diff[8,3,2],[100/256]*40)


if __name__=="__main__":
    unittest.main()
