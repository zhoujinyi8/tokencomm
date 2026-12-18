"""Asset-free checks for token definitions and clustered inference."""
import unittest
import numpy as np

from audit_stage69_token_definitions import count
from audit_stage75_holdout import intervals


class DefinitionChecks(unittest.TestCase):
    def test_repair_and_collateral_errors_are_separate(self):
        tx = np.zeros(256,dtype=int)
        rx = tx.copy()
        rx[[0,4]] = 1
        mask = np.arange(256)<3
        out = rx.copy()
        out[0] = 0
        out[1] = 1
        self.assertEqual(count(tx,rx,mask,out),dict(tokens=256,masked=3,masked_correct=2,
                         unmasked_errors=1,before=2,after=2,repaired=1,spoiled=1))

    def test_no_edits_outside_mask(self):
        tx = np.zeros(256,dtype=int)
        with self.assertRaises(ValueError):
            count(tx,tx,np.zeros(256,dtype=bool),tx+1)

    def test_empty_mask(self):
        tx = np.zeros(256,dtype=int)
        result = count(tx,tx+1,np.zeros(256,dtype=bool),tx+1)
        self.assertEqual((result['masked_correct'],result['after']),(0,256))


class IntervalChecks(unittest.TestCase):
    def test_deterministic_paired_draws(self):
        x = np.array([[0.,0],[1.,-2],[2.,-4],[4.,-8]])
        a = intervals(x,[0,0,1,1],1000)
        b = intervals(x,[0,0,1,1],1000)
        for left,right in zip(a,b):
            np.testing.assert_array_equal(left,right)
        for bounds in a[1:3]:
            np.testing.assert_allclose(bounds[0],-bounds[1,::-1]/2)

    def test_constant_within_classes(self):
        x = np.array([[1,1],[1,1],[3,5],[3,5]])
        center,one,all_intervals,_ = intervals(x,[0,0,1,1],1000)
        np.testing.assert_array_equal(center,[2,3])
        np.testing.assert_array_equal(one,[[2,2],[3,3]])
        np.testing.assert_array_equal(all_intervals,one)

    def test_unbalanced_or_nonfinite(self):
        with self.assertRaises(ValueError):
            intervals(np.ones((5,2)),[0,0,0,1,1])
        with self.assertRaises(ValueError):
            intervals(np.full((4,2),np.nan),[0,0,1,1])


if __name__=='__main__':
    unittest.main()
