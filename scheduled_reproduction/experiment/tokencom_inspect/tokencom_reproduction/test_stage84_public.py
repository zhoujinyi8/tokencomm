"""Receiver, uncertainty and portable rendering tests without any model imports."""
import json
import tempfile
from pathlib import Path
import unittest
from xml.etree import ElementTree

import numpy as np

from verify_stage84_public import (keys, receiver_checks, counts, aggregate, ARMS, DIFFS,
                                   decode_equal, encode_equal, check, ctrl)
from report_stage84 import write_csv, render as markdown
from plot_stage84 import render as figure


class EqualityTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((10,256),np.int32)
        self.grid[1:,0] = 13
        self.grid[1:,1] = 7
        self.grid[2:5,0] = 0
        self.grid[2:5,2] = 19
        self.grid[2:4,1] = 0
        self.grid[5:8,2] = 20
        self.grid[8,0] = 0
        self.grid[8,2] = 19
        self.grid[9,2] = 20
        self.before = self.grid[0]!=self.grid[1]
        self.mask = np.arange(256)<4
        self.a = decode_equal(encode_equal(self.grid))

    def test_equality_not_ids(self):
        self.assertEqual(encode_equal(self.grid),encode_equal(self.grid+23))
        self.assertTrue(np.array_equal(self.a[:,None]==self.a[None,:],self.grid[:,None]==self.grid[None,:]))

    def test_repaired_spoiled(self):
        choices=receiver_checks(self.a,self.mask,self.before)
        rec=counts(self.a,8,self.mask,choices[0])
        self.assertEqual([rec[k] for k in ("before","after","repaired","spoiled","selected","changed")],
                         [2,2,1,1,3,2])

    def test_keep_nonunanimous(self):
        self.grid[8,1] = 0
        with self.assertRaisesRegex(ValueError,"unanimous"):
            receiver_checks(decode_equal(encode_equal(self.grid)),self.mask,self.before)

    def test_pass_through_forbidden_when_unanimous(self):
        self.grid[9,2] = 0
        with self.assertRaisesRegex(ValueError,"unanimous"):
            receiver_checks(decode_equal(encode_equal(self.grid)),self.mask,self.before)

    def test_reject_unmasked_change(self):
        self.grid[3,42] = 5
        with self.assertRaisesRegex(ValueError,"unmasked"):
            receiver_checks(decode_equal(encode_equal(self.grid)),self.mask,self.before)

    def test_missing_input_errors(self):
        with self.assertRaisesRegex(ValueError,"input error"):
            receiver_checks(self.a,self.mask,self.before&False)

    def test_unobserved_masks(self):
        a=decode_equal(encode_equal(np.zeros((10,256),np.int32)))
        choices=receiver_checks(a,self.mask&False,self.before&False)
        self.assertFalse(np.any(choices))

    def test_column_layout(self):
        k=keys(4,8)
        self.assertEqual(k[0],"im04_vq")
        self.assertEqual(k[3],"im04_db8_seed20261125_c0")
        self.assertEqual(k[-1],"im04_db8_vote_c1")
        self.assertEqual(len(set(k)),10)

    def test_reject_malformed_digits(self):
        for x in ("1","0"*2559,"9"+"0"*2559,"0"*2559+"y","０"*2560):
            with self.assertRaises(ValueError):
                decode_equal(x)

    def test_invalid_noncanonical_reference(self):
        raw=list("0"*2560)
        raw[2*256]="1"
        with self.assertRaisesRegex(ValueError,"partition"):
            decode_equal("".join(raw))

    def test_bad_grid(self):
        for x in (self.grid[:9],self.grid.astype(float),self.grid-1,self.grid+1024):
            with self.assertRaises(ValueError):
                encode_equal(x)


def sample_data():
    x=np.zeros((40,10,4))
    x[:,2:5,3]=[.1,.2,.3]
    x[:,5:8,3]=[.16,.29,.39]
    x[:,8,3]=.05
    x[:,9,3]=.1
    x[:,1,3]=.12
    x[:,1:,0]=4/256
    counts0=[dict(before=4,after=4,masked=4,masked_correct=0,unmasked_errors=0,
                  changed=0,selected=4,repaired=0,spoiled=0) for _ in range(8)]
    return x,[counts0 for _ in range(40)]


class PairedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a,b=sample_data()
        cls.out,cls.deltas=aggregate(a,b,ctrl.draws()[:25])

    def test_paired_effect(self):
        x=self.out["effects"]["class_effect"]["clip_clipped"]
        self.assertAlmostEqual(x["mean"],.08)
        np.testing.assert_allclose(x["ci95"],[.08,.08])
        self.assertEqual(len(x["by_image"]),40)
        self.assertEqual(len(x["by_class"]),10)

    def test_seed_pairing(self):
        self.assertAlmostEqual(self.out["by_seed"]["20261124"]["class_effect"]["clip_clipped"],.06)

    def test_direct_baseline(self):
        m=self.out["effects"]["supplied_direct"]["clip_clipped"]
        self.assertAlmostEqual(m["mean"],.16)

    def test_vote_denominator(self):
        t=self.out["token_counts"]
        self.assertEqual(t["vote_supplied"]["outputs"],40)
        self.assertEqual(t["supplied"]["outputs"],120)
        self.assertEqual(t["vote_no_class"]["positions"],10240)
        self.assertAlmostEqual(self.out["effects"]["vote_no_class_direct"]["clip_clipped"]["mean"],-.07)

    def test_token_ratio_and_counter_consistency(self):
        grid,counts0=sample_data()
        grid[0,8,0] += 1/256
        with self.assertRaisesRegex(ValueError,"pooled TER"):
            aggregate(grid,counts0,ctrl.draws()[:5])

    def test_reject_truncated_panel(self):
        grid,counts0=sample_data()
        with self.assertRaises(ValueError):
            aggregate(grid[:39],counts0[:39],ctrl.draws()[:5])

    def test_paired_linearity(self):
        self.assertEqual(set(DIFFS),set(self.deltas))
        np.testing.assert_allclose(self.deltas["class_effect"],
                         self.deltas["supplied_direct"]-self.deltas["no_class_direct"])

    def test_tables_reject_nonfinite_data(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                write_csv(Path(t)/"out.csv",["a"],[[float("nan")]])

    def test_reports(self):
        summary=dict(images=40,verified_scores=760,complete=True,by_snr={"6":self.out,"8":self.out},
                     eight_minus_six=self.out["effects"])
        prior=dict(by_snr={str(s):dict(effects=dict(crc_cmi=self.out["effects"]["class_effect"])) for s in (6,8)})
        data=markdown(summary,prior)
        self.assertIn("240 对",data)
        self.assertIn("全票，无类别",data)
        root=ElementTree.fromstring(figure(summary))
        self.assertTrue(root.tag.endswith("svg"))
        self.assertTrue(any("CLIP" in (v.text or "") for v in root.iter()))

    def test_portable_json(self):
        self.assertEqual(self.out,json.loads(json.dumps(self.out,allow_nan=False)))


if __name__=="__main__":
    unittest.main()
