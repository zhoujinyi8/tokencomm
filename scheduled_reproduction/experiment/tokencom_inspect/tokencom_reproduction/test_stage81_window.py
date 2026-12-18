"""Planning tests only. No model launches."""
import unittest
from run_stage81_window import targets

class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.grid=[dict(key=(i,t,s,z),trial=t,seed=z) for t in [1,0,2,3,4] for i in range(10)
                   for z in range(20261124,20261127) for s in [6,8]]

    def test_next_trial(self):
        ts,groups=targets(self.grid,1,{c['key'] for c in self.grid[:60]})
        self.assertEqual(ts,[0])
        self.assertEqual([len(g) for g in groups.values()],[20]*3)

    def test_partial_trial(self):
        ts,groups=targets(self.grid,2,{c['key'] for c in self.grid[:64]})
        self.assertEqual(ts,[0,2])
        self.assertEqual([len(g) for g in groups.values()],[38,38,40])

    def test_incomplete_plan(self):
        with self.assertRaises(ValueError):targets(self.grid[1:],1,set())

    def test_all_done(self):
        ts,groups=targets(self.grid,1,{c['key'] for c in self.grid})
        self.assertEqual(ts,[])
        self.assertFalse(any(groups.values()))
